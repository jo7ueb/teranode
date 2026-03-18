package chainintegrity

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bsv-blockchain/go-bt/v2"
	bec "github.com/bsv-blockchain/go-sdk/primitives/ec"
	"github.com/bsv-blockchain/teranode/daemon"
	tnErrors "github.com/bsv-blockchain/teranode/errors"
	"github.com/bsv-blockchain/teranode/test/utils/transactions"
	"github.com/stretchr/testify/require"
)

const (
	blasterTxFee         = uint64(500)
	blasterMinViableSats = uint64(1500)
	blasterDepthMin      = 2
	blasterDepthMax      = 25
	blasterQueueBuffer   = 1000
	blasterRiskLogMax    = 10
)

// outcomeKind classifies the result of a single TX submission.
type outcomeKind int

const (
	outcomeSuccess  outcomeKind = iota
	outcomeTxLocked             // server exhausted TX_LOCKED retries
	outcomeRejection            // invalid for any other reason
)

// BlasterConfig holds all tunable chain-blasting parameters.
type BlasterConfig struct {
	// ChainRate is the fraction of TXs that participate in a chain (0.0–1.0).
	// 0.789 matches empirical BSV mainnet distribution.
	ChainRate float64

	// InterChainDelayMs is the mean delay between parent and child TX submission (ms).
	InterChainDelayMs int64

	// Jitter is the Gaussian standard deviation as a fraction of InterChainDelayMs.
	// delay = InterChainDelayMs + rand.NormFloat64() * Jitter * InterChainDelayMs
	Jitter float64

	// FixedDepth pins every chain to this depth. 0 = use Zeta distribution.
	FixedDepth int

	// DepthAlpha is the shape parameter α of the truncated Zeta distribution.
	// α=6.5 yields P(depth=2)≈92%, matching empirical TX chain data.
	DepthAlpha float64

	// MaxRetries is the validator TxLockedMaxRetries setting (for boundary annotation).
	MaxRetries int
}

// DefaultBlasterConfig returns config calibrated to empirical BSV TX chain data.
// ChainRate=0.789 and DepthAlpha=6.5 yield P(depth=2)≈92%.
func DefaultBlasterConfig() BlasterConfig {
	return BlasterConfig{
		ChainRate:         0.789,
		InterChainDelayMs: 5,
		Jitter:            0.2,
		DepthAlpha:        6.5,
		MaxRetries:        3,
	}
}

// depthSampler samples chain target depths from a truncated Zeta (discrete Pareto) distribution.
// P(k) ∝ k^(-alpha), for k in [minDepth, maxDepth].
type depthSampler struct {
	minDepth   int
	maxDepth   int
	cumWeights []float64
}

// newDepthSampler builds a sampler with the given shape parameter alpha.
// alpha=6.5 yields P(depth=2) ≈ 92%, matching empirical TX chain distribution.
func newDepthSampler(minDepth, maxDepth int, alpha float64) *depthSampler {
	n := maxDepth - minDepth + 1
	weights := make([]float64, n)
	sum := 0.0
	for i := 0; i < n; i++ {
		k := float64(minDepth + i)
		weights[i] = math.Pow(k, -alpha)
		sum += weights[i]
	}
	cumWeights := make([]float64, n)
	acc := 0.0
	for i, w := range weights {
		acc += w / sum
		cumWeights[i] = acc
	}
	// Ensure last element is exactly 1.0 to avoid rounding issues.
	cumWeights[len(cumWeights)-1] = 1.0
	return &depthSampler{minDepth: minDepth, maxDepth: maxDepth, cumWeights: cumWeights}
}

// Sample returns a depth sampled from the Zeta distribution.
func (s *depthSampler) Sample() int {
	r := rand.Float64() //nolint:gosec
	i := sort.SearchFloat64s(s.cumWeights, r)
	if i >= len(s.cumWeights) {
		i = len(s.cumWeights) - 1
	}
	return s.minDepth + i
}

// utxoItem represents a spendable UTXO waiting in the queue.
type utxoItem struct {
	tx          *bt.Tx
	outputIndex uint32
	depth       int // chain depth at which this UTXO was created; 0 = root/genesis
}

// Blaster generates transactions continuously for chain integrity testing.
type Blaster struct {
	t               *testing.T
	td              *daemon.TestDaemon
	privateKey      *bec.PrivateKey
	numWorkers      int
	txsPerBlock     int
	stopCh          chan struct{}
	wg              sync.WaitGroup
	totalTxCount    atomic.Uint64
	utxoQueue       chan utxoItem
	initialCoinbase *bt.Tx

	// Chain-blasting configuration and per-depth metrics.
	cfg          BlasterConfig
	sampler      *depthSampler
	metrics      *BlasterMetrics
	riskLogCount atomic.Int32
}

// NewBlaster creates a new transaction blaster with a pre-mined coinbase transaction.
// Uses DefaultBlasterConfig(); call Blaster.SetConfig to override before Start.
func NewBlaster(t *testing.T, td *daemon.TestDaemon, coinbaseTx *bt.Tx, numWorkers int, txsPerBlock int) *Blaster {
	privateKey := td.GetPrivateKey(t)
	cfg := DefaultBlasterConfig()
	minD, maxD := blasterDepthMin, blasterDepthMax
	if cfg.FixedDepth > 0 {
		minD = cfg.FixedDepth
		maxD = cfg.FixedDepth
	}

	return &Blaster{
		t:               t,
		td:              td,
		privateKey:      privateKey,
		numWorkers:      numWorkers,
		txsPerBlock:     txsPerBlock,
		stopCh:          make(chan struct{}),
		utxoQueue:       make(chan utxoItem, blasterQueueBuffer),
		initialCoinbase: coinbaseTx,
		cfg:             cfg,
		sampler:         newDepthSampler(minD, maxD, cfg.DepthAlpha),
		metrics:         newBlasterMetrics(blasterDepthMax),
	}
}

// SetConfig replaces the blasting configuration. Must be called before Start.
func (b *Blaster) SetConfig(cfg BlasterConfig) {
	b.cfg = cfg
	minD, maxD := blasterDepthMin, blasterDepthMax
	if cfg.FixedDepth > 0 {
		minD = cfg.FixedDepth
		maxD = cfg.FixedDepth
	}
	b.sampler = newDepthSampler(minD, maxD, cfg.DepthAlpha)
}

// Start begins transaction generation.
func (b *Blaster) Start(ctx context.Context) {
	b.t.Logf("Blaster initialized with coinbase: %s", b.initialCoinbase.TxIDChainHash().String())

	// Print boundary analysis to stderr before starting.
	b.printBoundaryAnnotation()

	// Create initial UTXOs by splitting the coinbase.
	b.createInitialUTXOs(ctx)

	// Start worker goroutines.
	for i := 0; i < b.numWorkers; i++ {
		b.wg.Add(1)
		go b.worker(ctx, i)
	}
}

// Stop stops transaction generation and marks metrics completion.
// Call PrintMetrics to emit the report afterwards.
func (b *Blaster) Stop() {
	close(b.stopCh)
	b.wg.Wait()
	b.metrics.Finish()
}

// GetTotalTxCount returns the total number of transactions successfully submitted.
func (b *Blaster) GetTotalTxCount() uint64 {
	return b.totalTxCount.Load()
}

// Metrics returns the collected depth metrics. Call after Stop.
func (b *Blaster) Metrics() *BlasterMetrics {
	return b.metrics
}

// PrintMetrics emits the depth report.
// mode: "json" (stdout) | "table" (stderr) | "both"
func (b *Blaster) PrintMetrics(mode string) {
	b.metrics.Print(mode, b.cfg.MaxRetries)
}

// printBoundaryAnnotation logs the theoretical risk boundary to stderr.
func (b *Blaster) printBoundaryAnnotation() {
	totalRisk := 0.0
	riskDepth := b.cfg.MaxRetries + 2
	for d := riskDepth; d <= blasterDepthMax; d++ {
		idx := d - blasterDepthMin
		if idx >= 0 && idx < len(b.sampler.cumWeights) {
			var p float64
			if idx == 0 {
				p = b.sampler.cumWeights[0]
			} else {
				p = b.sampler.cumWeights[idx] - b.sampler.cumWeights[idx-1]
			}
			totalRisk += p
		}
	}
	fmt.Fprintf(os.Stderr, "[blaster] maxRetries=%d: chains with depth>=%d (theoreticalRetries>=%d) statistically risk rejection\n",
		b.cfg.MaxRetries, riskDepth, b.cfg.MaxRetries+1)
	fmt.Fprintf(os.Stderr, "[blaster] DepthSampler α=%.1f: P(depth>=%d) = %.2f%%  → expected rejection risk fraction\n",
		b.cfg.DepthAlpha, riskDepth, totalRisk*100)
}

// createInitialUTXOs splits the coinbase into multiple UTXOs for parallel spending.
func (b *Blaster) createInitialUTXOs(ctx context.Context) {
	numInitialUTXOs := b.numWorkers * 10 // 10 UTXOs per worker
	amountPerUTXO := uint64(10_000)      // 10,000 satoshis per UTXO

	b.t.Logf("Creating %d initial UTXOs with %d satoshis each...", numInitialUTXOs, amountPerUTXO)

	tx := b.td.CreateTransactionWithOptions(b.t,
		transactions.WithInput(b.initialCoinbase, 0),
		transactions.WithP2PKHOutputs(numInitialUTXOs, amountPerUTXO),
	)

	err := b.td.PropagationClient.ProcessTransaction(b.td.Ctx, tx)
	require.NoError(b.t, err)

	b.t.Logf("Split transaction submitted: %s", tx.TxIDChainHash().String())

	for i := 0; i < numInitialUTXOs; i++ {
		select {
		case b.utxoQueue <- utxoItem{tx: tx, outputIndex: uint32(i), depth: 0}: //nolint:gosec
		case <-b.stopCh:
			return
		}
	}

	_ = ctx // context available for future use
	b.t.Logf("Initial UTXOs created and queued")
}

// worker continuously picks UTXOs from the queue and submits child transactions.
func (b *Blaster) worker(ctx context.Context, workerID int) {
	defer b.wg.Done()

	for {
		select {
		case <-b.stopCh:
			return
		case <-ctx.Done():
			return
		case item := <-b.utxoQueue:
			b.processItem(ctx, item, workerID)
		case <-time.After(100 * time.Millisecond):
			// prevent blocking when queue is empty
		}
	}
}

// processItem decides whether to extend the chain or start a fresh one, then submits.
func (b *Blaster) processItem(ctx context.Context, item utxoItem, workerID int) {
	isChainTx := rand.Float64() < b.cfg.ChainRate //nolint:gosec

	if isChainTx {
		targetDepth := b.sampleTargetDepth()
		theorMin := targetDepth - 1
		if theorMin > b.cfg.MaxRetries && b.riskLogCount.Add(1) <= blasterRiskLogMax {
			fmt.Fprintf(os.Stderr, "[blaster][RISK] depth=%d retries_needed=%d > maxRetries=%d\n",
				targetDepth, theorMin, b.cfg.MaxRetries)
		}

		if item.depth < targetDepth {
			// Extend the chain: apply Gaussian jitter delay.
			delay := b.jitteredDelay()
			select {
			case <-ctx.Done():
				return
			case <-b.stopCh:
				return
			case <-time.After(delay):
			}

			b.submitAndEnqueue(ctx, item, item.depth+1, workerID)
			return
		}
		// Chain reached target depth: fall through to start a fresh independent TX.
	}

	// Independent TX (depth=0).
	b.submitAndEnqueue(ctx, item, 0, workerID)
}

// submitAndEnqueue creates a child TX spending item's output, submits it, and if
// successful enqueues the child's output for further spending.
func (b *Blaster) submitAndEnqueue(ctx context.Context, item utxoItem, depth int, workerID int) {
	if int(item.outputIndex) >= len(item.tx.Outputs) {
		return
	}
	outputAmount := item.tx.Outputs[item.outputIndex].Satoshis
	if outputAmount <= blasterMinViableSats {
		return
	}
	childAmount := outputAmount - blasterTxFee

	childTx := b.td.CreateTransactionWithOptions(b.t,
		transactions.WithInput(item.tx, item.outputIndex),
		transactions.WithP2PKHOutputs(1, childAmount),
	)

	err := b.td.PropagationClient.ProcessTransaction(ctx, childTx)
	outcome := classifyPropagationOutcome(err)
	b.metrics.Record(depth, outcome)

	if outcome != outcomeSuccess {
		if err != nil {
			b.t.Logf("Worker %d: depth=%d submission failed: %v", workerID, depth, err)
		}
		return
	}

	b.totalTxCount.Add(1)

	// Enqueue the child's output for further spending (non-blocking).
	select {
	case b.utxoQueue <- utxoItem{tx: childTx, outputIndex: 0, depth: depth}:
	case <-b.stopCh:
	default:
		// queue full — drop to prevent stalling
	}
}

// sampleTargetDepth returns the target chain depth for the next chain TX.
func (b *Blaster) sampleTargetDepth() int {
	if b.cfg.FixedDepth > 0 {
		return b.cfg.FixedDepth
	}
	return b.sampler.Sample()
}

// jitteredDelay returns InterChainDelayMs with Gaussian (normal distribution) jitter.
// delay = mean + NormFloat64() × σ,  σ = Jitter × mean
func (b *Blaster) jitteredDelay() time.Duration {
	mean := float64(b.cfg.InterChainDelayMs)
	sigma := b.cfg.Jitter * mean
	d := mean + rand.NormFloat64()*sigma //nolint:gosec
	if d < 0 {
		d = 0
	}
	return time.Duration(d) * time.Millisecond
}

// classifyPropagationOutcome maps a propagation error to an outcomeKind.
func classifyPropagationOutcome(err error) outcomeKind {
	if err == nil {
		return outcomeSuccess
	}
	if tnErrors.Is(err, tnErrors.ErrTxLocked) {
		return outcomeTxLocked
	}
	return outcomeRejection
}

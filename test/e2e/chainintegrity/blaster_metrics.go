package chainintegrity

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sync/atomic"
	"time"
)

// depthCounter holds thread-safe per-depth submission counters.
type depthCounter struct {
	submissions    atomic.Int64
	successes      atomic.Int64
	txLocked       atomic.Int64
	retryExhausted atomic.Int64
	rejections     atomic.Int64
}

// BlasterMetrics collects per-depth statistics across all blaster workers.
type BlasterMetrics struct {
	counters  []depthCounter
	maxDepth  int
	startTime time.Time
	endTime   time.Time
}

func newBlasterMetrics(maxDepth int) *BlasterMetrics {
	return &BlasterMetrics{
		counters:  make([]depthCounter, maxDepth+1),
		maxDepth:  maxDepth,
		startTime: time.Now(),
	}
}

// Record increments the appropriate counter for the given depth and outcome.
func (m *BlasterMetrics) Record(depth int, outcome outcomeKind) {
	if depth < 0 || depth > m.maxDepth {
		return
	}
	c := &m.counters[depth]
	c.submissions.Add(1)
	switch outcome {
	case outcomeSuccess:
		c.successes.Add(1)
	case outcomeTxLocked:
		c.txLocked.Add(1)
		c.retryExhausted.Add(1)
	case outcomeRejection:
		c.rejections.Add(1)
	}
}

// Finish records the end time. Call once all workers have stopped.
func (m *BlasterMetrics) Finish() {
	m.endTime = time.Now()
}

// --- JSON output types ---

type blasterDepthEntry struct {
	Depth                 int     `json:"depth"`
	TheoreticalMinRetries int     `json:"theoretical_min_retries"`
	ExceedsMaxRetries     bool    `json:"exceeds_max_retries"`
	Submissions           int64   `json:"submissions"`
	Successes             int64   `json:"successes"`
	TxLocked              int64   `json:"tx_locked"`
	RetryExhausted        int64   `json:"retry_exhausted"`
	Rejections            int64   `json:"rejections"`
	RejectionRatePct      float64 `json:"rejection_rate_pct"`
}

type blasterSummaryEntry struct {
	TotalSubmissions    int64   `json:"total_submissions"`
	TotalSuccesses      int64   `json:"total_successes"`
	TotalTxLocked       int64   `json:"total_tx_locked"`
	TotalRejections     int64   `json:"total_rejections"`
	RetryExhaustedCount int64   `json:"retry_exhausted_count"`
	DurationSec         float64 `json:"duration_sec"`
	TPS                 float64 `json:"tps"`
}

type blasterBoundaryEntry struct {
	Rejection100PctDepth  *int `json:"rejection_100pct_depth"`
	TxLockedPeakDepth     int  `json:"tx_locked_peak_depth"`
	FirstDegradationDepth *int `json:"first_degradation_depth"`
}

type blasterReport struct {
	Summary          blasterSummaryEntry  `json:"summary"`
	ByDepth          []blasterDepthEntry  `json:"by_depth"`
	BoundaryAnalysis blasterBoundaryEntry `json:"boundary_analysis"`
}

// buildReport assembles the full report from collected counters.
func (m *BlasterMetrics) buildReport(maxRetries int) blasterReport {
	dur := m.endTime.Sub(m.startTime).Seconds()
	if dur <= 0 {
		dur = 1
	}

	var (
		totalSubs    int64
		totalSuccess int64
		totalLocked  int64
		totalReject  int64
	)

	byDepth := make([]blasterDepthEntry, 0, m.maxDepth+1)
	for d := 0; d <= m.maxDepth; d++ {
		c := &m.counters[d]
		subs := c.submissions.Load()
		if subs == 0 {
			continue
		}
		succ := c.successes.Load()
		locked := c.txLocked.Load()
		exhausted := c.retryExhausted.Load()
		reject := c.rejections.Load()

		totalSubs += subs
		totalSuccess += succ
		totalLocked += locked
		totalReject += reject

		bad := locked + reject
		rate := 0.0
		if subs > 0 {
			rate = math.Round(float64(bad)/float64(subs)*1000) / 10
		}

		theorMin := d - 1
		if theorMin < 0 {
			theorMin = 0
		}

		byDepth = append(byDepth, blasterDepthEntry{
			Depth:                 d,
			TheoreticalMinRetries: theorMin,
			ExceedsMaxRetries:     theorMin > maxRetries,
			Submissions:           subs,
			Successes:             succ,
			TxLocked:              locked,
			RetryExhausted:        exhausted,
			Rejections:            reject,
			RejectionRatePct:      rate,
		})
	}

	// Boundary analysis.
	var rejection100 *int
	var firstDegradation *int
	lockedPeak := 0
	lockedPeakCount := int64(0)

	for i, e := range byDepth {
		bad := e.TxLocked + e.Rejections
		if e.Submissions > 0 {
			if bad >= e.Submissions && rejection100 == nil {
				d := e.Depth
				rejection100 = &d
			}
			if e.RejectionRatePct >= 10.0 && firstDegradation == nil {
				d := e.Depth
				firstDegradation = &d
			}
		}
		if e.TxLocked > lockedPeakCount {
			lockedPeakCount = e.TxLocked
			lockedPeak = byDepth[i].Depth
		}
	}

	tps := 0.0
	if dur > 0 {
		tps = math.Round(float64(totalSuccess)/dur*10) / 10
	}

	return blasterReport{
		Summary: blasterSummaryEntry{
			TotalSubmissions:    totalSubs,
			TotalSuccesses:      totalSuccess,
			TotalTxLocked:       totalLocked,
			TotalRejections:     totalReject,
			RetryExhaustedCount: totalLocked,
			DurationSec:         math.Round(dur*10) / 10,
			TPS:                 tps,
		},
		ByDepth: byDepth,
		BoundaryAnalysis: blasterBoundaryEntry{
			Rejection100PctDepth:  rejection100,
			TxLockedPeakDepth:     lockedPeak,
			FirstDegradationDepth: firstDegradation,
		},
	}
}

// Print outputs the depth report.
// mode: "json" (stdout) | "table" (stderr) | "both"
func (m *BlasterMetrics) Print(mode string, maxRetries int) {
	report := m.buildReport(maxRetries)

	if mode == "json" || mode == "both" {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(report)
	}

	if mode == "table" || mode == "both" {
		printBlasterTable(report, os.Stderr)
	}
}

func printBlasterTable(r blasterReport, w *os.File) {
	fmt.Fprintf(w, "\n=== TX-Blaster Results (%.1fs) ===\n\n", r.Summary.DurationSec)
	fmt.Fprintf(w, "%-6s  %-9s  %-7s  %-9s  %-14s  %-8s  %-8s  %s\n",
		"Depth", "Submitted", "Success", "TX_LOCKED", "RetryExhausted", "Rejected", "Reject%", "ExceedsMax")
	fmt.Fprintf(w, "%-6s  %-9s  %-7s  %-9s  %-14s  %-8s  %-8s  %s\n",
		"-----", "---------", "-------", "---------", "--------------", "--------", "-------", "----------")

	for _, e := range r.ByDepth {
		exceed := ""
		if e.ExceedsMaxRetries {
			exceed = "YES"
		}
		fmt.Fprintf(w, "%6d  %9d  %7d  %9d  %14d  %8d  %7.1f%%  %s\n",
			e.Depth, e.Submissions, e.Successes, e.TxLocked,
			e.RetryExhausted, e.Rejections, e.RejectionRatePct, exceed)
	}

	fmt.Fprintf(w, "\nSummary\n")
	fmt.Fprintf(w, "  Total Submitted      : %d\n", r.Summary.TotalSubmissions)
	fmt.Fprintf(w, "  Total Successes      : %d\n", r.Summary.TotalSuccesses)
	fmt.Fprintf(w, "  Total TX_LOCKED      : %d  (retry exhausted)\n", r.Summary.TotalTxLocked)
	fmt.Fprintf(w, "  Total Rejected       : %d\n", r.Summary.TotalRejections)
	fmt.Fprintf(w, "  TPS                  : %.1f\n", r.Summary.TPS)

	fmt.Fprintf(w, "\nBoundary Analysis\n")
	if r.BoundaryAnalysis.Rejection100PctDepth != nil {
		fmt.Fprintf(w, "  100%% rejection depth : %d\n", *r.BoundaryAnalysis.Rejection100PctDepth)
	} else {
		fmt.Fprintf(w, "  100%% rejection depth : (not reached)\n")
	}
	fmt.Fprintf(w, "  TX_LOCKED peak depth : %d\n", r.BoundaryAnalysis.TxLockedPeakDepth)
	if r.BoundaryAnalysis.FirstDegradationDepth != nil {
		fmt.Fprintf(w, "  First degradation    : %d  (>=10%% rejection rate)\n", *r.BoundaryAnalysis.FirstDegradationDepth)
	} else {
		fmt.Fprintf(w, "  First degradation    : (not reached)\n")
	}
	fmt.Fprintln(w)
}

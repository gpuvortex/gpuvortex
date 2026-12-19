// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package evaluation

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/store"
)

// NonAdditivePercentilesNote documents strict separation between whole-graph client percentiles and role metrics.
const NonAdditivePercentilesNote = "Latency percentiles (TTFT, TPOT, E2E P95/P99) are measured exclusively at whole-graph scope from end-to-end client observations and are never summed or averaged across Dynamo roles."

// Dynamo deployment preset identifiers returned as topology recommendations.
const (
	PresetAggregated    = "dynamo-agg"
	PresetKVRouter      = "dynamo-kv-router"
	PresetDisaggregated = "dynamo-disagg"
)

// SLOTargets specifies optional whole-graph latency SLO thresholds in milliseconds.
type SLOTargets struct {
	AvgTTFTMs *float64 `json:"avgTtftMs,omitempty"`
	P95TTFTMs *float64 `json:"p95TtftMs,omitempty"`
	P99TTFTMs *float64 `json:"p99TtftMs,omitempty"`
	AvgTPOTMs *float64 `json:"avgTpotMs,omitempty"`
	P95TPOTMs *float64 `json:"p95TpotMs,omitempty"`
	P99TPOTMs *float64 `json:"p99TpotMs,omitempty"`
	AvgE2EMs  *float64 `json:"avgE2eMs,omitempty"`
	P95E2EMs  *float64 `json:"p95E2eMs,omitempty"`
	P99E2EMs  *float64 `json:"p99E2eMs,omitempty"`
}

// SLOCheckResult captures the evaluation outcome for one configured latency target.
type SLOCheckResult struct {
	Metric      string   `json:"metric"`
	ThresholdMs float64  `json:"thresholdMs"`
	ActualMs    *float64 `json:"actualMs"`
	Met         *bool    `json:"met"`
	Utilization *float64 `json:"utilization"`
	MarginMs    *float64 `json:"marginMs"`
}

// RunSLOEvaluation aggregates all configured SLO check results for a single simulation run.
type RunSLOEvaluation struct {
	SimulationID   string           `json:"simulationId"`
	SLOConfigured  bool             `json:"sloConfigured"`
	AllMet         *bool            `json:"allMet"`
	Checks         []SLOCheckResult `json:"checks"`
	MissingMetrics []string         `json:"missingMetrics,omitempty"`
}

// SimulationSummary provides whole-graph metadata and client observations for knee analysis and comparison.
type SimulationSummary struct {
	SimulationID   string               `json:"simulationId"`
	DeploymentID   string               `json:"deploymentId"`
	DeploymentName string               `json:"deploymentName,omitempty"`
	ClusterID      string               `json:"clusterId"`
	Model          string               `json:"model,omitempty"`
	Preset         string               `json:"preset,omitempty"`
	Engine         string               `json:"engine,omitempty"`
	TraceID        string               `json:"traceId,omitempty"`
	Status         string               `json:"status"`
	Load           float64              `json:"load"`
	Concurrency    int                  `json:"concurrency"`
	InputTokens    int                  `json:"inputTokens"`
	OutputTokens   int                  `json:"outputTokens"`
	TotalGPUs      int                  `json:"totalGpus"`
	ClientMetrics  *store.ClientMetrics `json:"clientMetrics,omitempty"`
}

// ViolationPoint identifies the first load point where one or more configured SLO targets were breached.
type ViolationPoint struct {
	SimulationID    string   `json:"simulationId"`
	Load            float64  `json:"load"`
	ViolatedMetrics []string `json:"violatedMetrics"`
}

// OperatingPoints reports capacity knee boundaries, goodput at the highest passing load, and Dynamo preset guidance.
type OperatingPoints struct {
	SLOConfigured           bool            `json:"sloConfigured"`
	SLOMetLoad              *float64        `json:"sloMetLoad,omitempty"`
	SLOBoundaryLocated      bool            `json:"sloBoundaryLocated"`
	SLOUtilization          *float64        `json:"sloUtilization,omitempty"`
	SLOGoodputRps           *float64        `json:"sloGoodputRps,omitempty"`
	SLOViolationPoint       *ViolationPoint `json:"sloViolationPoint,omitempty"`
	SLONeverMet             bool            `json:"sloNeverMet"`
	RecommendedDynamoPreset string          `json:"recommendedDynamoPreset"`
	RecommendationReason    string          `json:"recommendationReason"`
}

type sloMetricSpec struct {
	name      string
	threshold *float64
	extract   func(m *store.ClientMetrics) float64
}

func (t SLOTargets) specs() []sloMetricSpec {
	return []sloMetricSpec{
		{name: "avgTtftMs", threshold: t.AvgTTFTMs, extract: func(m *store.ClientMetrics) float64 { return m.TTFTAvgMs }},
		{name: "p95TtftMs", threshold: t.P95TTFTMs, extract: func(m *store.ClientMetrics) float64 { return m.TTFTP95Ms }},
		{name: "p99TtftMs", threshold: t.P99TTFTMs, extract: func(m *store.ClientMetrics) float64 { return m.TTFTP99Ms }},
		{name: "avgTpotMs", threshold: t.AvgTPOTMs, extract: func(m *store.ClientMetrics) float64 { return m.TPOTAvgMs }},
		{name: "p95TpotMs", threshold: t.P95TPOTMs, extract: func(m *store.ClientMetrics) float64 { return m.TPOTP95Ms }},
		{name: "p99TpotMs", threshold: t.P99TPOTMs, extract: func(m *store.ClientMetrics) float64 { return m.TPOTP99Ms }},
		{name: "avgE2eMs", threshold: t.AvgE2EMs, extract: func(m *store.ClientMetrics) float64 { return m.E2EAvgMs }},
		{name: "p95E2eMs", threshold: t.P95E2EMs, extract: func(m *store.ClientMetrics) float64 { return m.E2EP95Ms }},
		{name: "p99E2eMs", threshold: t.P99E2EMs, extract: func(m *store.ClientMetrics) float64 { return m.E2EP99Ms }},
	}
}

// Validate rejects any configured SLO threshold that is non-finite, zero, or negative.
func (t SLOTargets) Validate() error {
	for _, spec := range t.specs() {
		if spec.threshold == nil {
			continue
		}
		v := *spec.threshold
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			return fmt.Errorf("sloTargets.%s must be a finite number > 0", spec.name)
		}
	}
	return nil
}

// HasValidTargets reports whether at least one target is configured with a finite positive threshold.
func (t SLOTargets) HasValidTargets() bool {
	for _, spec := range t.specs() {
		if spec.threshold != nil && isFinitePositive(*spec.threshold) {
			return true
		}
	}
	return false
}

// GoodputRps computes effective successful request throughput in requests per second.
func GoodputRps(m *store.ClientMetrics) *float64 {
	if m == nil {
		return nil
	}
	if math.IsNaN(m.RequestRateRps) || math.IsInf(m.RequestRateRps, 0) {
		return nil
	}
	errRate := m.ErrorRate
	if math.IsNaN(errRate) || math.IsInf(errRate, 0) {
		errRate = 0
	}
	if errRate < 0 {
		errRate = 0
	} else if errRate > 1 {
		errRate = 1
	}
	gp := math.Max(0, m.RequestRateRps*(1.0-errRate))
	return floatPtr(round3(gp))
}

// EvaluateRunSLO checks a single run's whole-graph client metrics against all valid configured SLO targets.
// Zero, negative, and non-finite thresholds are ignored safely without division by zero.
func EvaluateRunSLO(simulationID string, metrics *store.ClientMetrics, targets SLOTargets) RunSLOEvaluation {
	checks := make([]SLOCheckResult, 0, 9)
	missing := make([]string, 0)
	anyViolated := false

	for _, spec := range targets.specs() {
		if spec.threshold == nil || !isFinitePositive(*spec.threshold) {
			continue
		}
		threshold := round3(*spec.threshold)
		res := SLOCheckResult{
			Metric:      spec.name,
			ThresholdMs: threshold,
		}
		if metrics == nil {
			missing = append(missing, spec.name)
			checks = append(checks, res)
			continue
		}
		actualVal := spec.extract(metrics)
		if !isFinitePositive(actualVal) {
			missing = append(missing, spec.name)
			checks = append(checks, res)
			continue
		}
		actual := round3(actualVal)
		met := actualVal <= *spec.threshold
		if !met {
			anyViolated = true
		}
		res.ActualMs = floatPtr(actual)
		res.Met = boolPtr(met)
		res.Utilization = computeUtilization(actualVal, *spec.threshold)
		res.MarginMs = floatPtr(round3(*spec.threshold - actualVal))
		checks = append(checks, res)
	}

	eval := RunSLOEvaluation{
		SimulationID:  simulationID,
		SLOConfigured: len(checks) > 0,
		Checks:        checks,
	}
	if len(missing) > 0 {
		eval.MissingMetrics = missing
	}
	if eval.SLOConfigured {
		switch {
		case anyViolated:
			eval.AllMet = boolPtr(false)
		case len(missing) > 0:
			eval.AllMet = nil
		default:
			eval.AllMet = boolPtr(true)
		}
	}
	return eval
}

// DeriveOperatingPoints sorts a copy of runs by effective load ascending and computes the SLO knee,
// goodput at the highest passing load, first violation point, and a deterministic Dynamo preset hint.
func DeriveOperatingPoints(runs []SimulationSummary, targets SLOTargets) OperatingPoints {
	configured := targets.HasValidTargets()
	op := OperatingPoints{
		SLOConfigured: configured,
	}

	sorted := make([]SimulationSummary, len(runs))
	copy(sorted, runs)
	sort.Slice(sorted, func(i, j int) bool {
		li := effectiveLoad(sorted[i])
		lj := effectiveLoad(sorted[j])
		if li != lj {
			return li < lj
		}
		return sorted[i].SimulationID < sorted[j].SimulationID
	})

	type evaluatedEntry struct {
		summary SimulationSummary
		load    float64
		eval    RunSLOEvaluation
		goodput *float64
	}

	passing := make([]evaluatedEntry, 0, len(sorted))
	violating := make([]evaluatedEntry, 0, len(sorted))
	evaluatedCount := 0
	ttftViolated := false
	tpotViolated := false

	for _, run := range sorted {
		entry := evaluatedEntry{
			summary: run,
			load:    effectiveLoad(run),
			eval:    EvaluateRunSLO(run.SimulationID, run.ClientMetrics, targets),
			goodput: GoodputRps(run.ClientMetrics),
		}
		if !configured || entry.eval.AllMet == nil {
			continue
		}
		evaluatedCount++
		if *entry.eval.AllMet {
			passing = append(passing, entry)
			continue
		}
		violating = append(violating, entry)
		for _, chk := range entry.eval.Checks {
			if chk.Met != nil && !*chk.Met {
				if strings.Contains(chk.Metric, "Ttft") {
					ttftViolated = true
				}
				if strings.Contains(chk.Metric, "Tpot") {
					tpotViolated = true
				}
			}
		}
	}

	if configured && len(passing) > 0 {
		best := passing[0]
		for _, cand := range passing[1:] {
			if cand.load > best.load {
				best = cand
				continue
			}
			if cand.load == best.load {
				candGP := -1.0
				bestGP := -1.0
				if cand.goodput != nil {
					candGP = *cand.goodput
				}
				if best.goodput != nil {
					bestGP = *best.goodput
				}
				if candGP > bestGP || (candGP == bestGP && cand.summary.SimulationID < best.summary.SimulationID) {
					best = cand
				}
			}
		}
		op.SLOMetLoad = floatPtr(round3(best.load))
		op.SLOGoodputRps = best.goodput
		if peakUtil, ok := peakCheckUtilization(best.eval.Checks); ok {
			op.SLOUtilization = floatPtr(peakUtil)
		}
	}

	if configured && len(violating) > 0 {
		chosen := violating[0]
		if len(passing) > 0 && op.SLOMetLoad != nil {
			for _, cand := range violating {
				if cand.load > *op.SLOMetLoad {
					chosen = cand
					break
				}
			}
		}
		violatedMetrics := make([]string, 0, len(chosen.eval.Checks))
		for _, chk := range chosen.eval.Checks {
			if chk.Met != nil && !*chk.Met {
				violatedMetrics = append(violatedMetrics, chk.Metric)
			}
		}
		sort.Strings(violatedMetrics)
		op.SLOViolationPoint = &ViolationPoint{
			SimulationID:    chosen.summary.SimulationID,
			Load:            round3(chosen.load),
			ViolatedMetrics: violatedMetrics,
		}
	}

	op.SLOBoundaryLocated = configured && len(passing) > 0 && len(violating) > 0
	op.SLONeverMet = configured && evaluatedCount > 0 && len(passing) == 0

	op.RecommendedDynamoPreset, op.RecommendationReason = recommendDynamoPreset(sorted, ttftViolated, tpotViolated)
	return op
}

func recommendDynamoPreset(runs []SimulationSummary, ttftViolated, tpotViolated bool) (string, string) {
	if len(runs) == 0 {
		return PresetAggregated, "No simulation runs provided; default starting topology is aggregated Dynamo serving (dynamo-agg)."
	}

	var totalInput, inputCount int
	var totalOutput, outputCount int
	var maxTTFTAvg, maxTTFTShare float64
	var maxLoad float64
	var maxGPUs int
	prefixHeavyTrace := false

	for _, r := range runs {
		if r.InputTokens > 0 {
			totalInput += r.InputTokens
			inputCount++
		}
		if r.OutputTokens > 0 {
			totalOutput += r.OutputTokens
			outputCount++
		}
		if l := effectiveLoad(r); l > maxLoad {
			maxLoad = l
		}
		if r.TotalGPUs > maxGPUs {
			maxGPUs = r.TotalGPUs
		}
		traceLower := strings.ToLower(r.TraceID)
		if strings.Contains(traceLower, "rag") || strings.Contains(traceLower, "prefix") || strings.Contains(traceLower, "code") {
			prefixHeavyTrace = true
		}
		if r.ClientMetrics != nil {
			if r.ClientMetrics.TTFTAvgMs > maxTTFTAvg {
				maxTTFTAvg = r.ClientMetrics.TTFTAvgMs
			}
			if r.ClientMetrics.E2EAvgMs > 0 && r.ClientMetrics.TTFTAvgMs > 0 {
				share := r.ClientMetrics.TTFTAvgMs / r.ClientMetrics.E2EAvgMs
				if share > maxTTFTShare {
					maxTTFTShare = share
				}
			}
		}
	}

	avgInput := 0.0
	if inputCount > 0 {
		avgInput = float64(totalInput) / float64(inputCount)
	}
	avgOutput := 0.0
	if outputCount > 0 {
		avgOutput = float64(totalOutput) / float64(outputCount)
	}

	switch {
	case avgInput >= 4096:
		return PresetDisaggregated, fmt.Sprintf("Average prompt length (%.0f tokens) indicates prefill-heavy workloads; prefill/decode disaggregation isolates TTFT from token generation.", avgInput)
	case ttftViolated && tpotViolated:
		return PresetDisaggregated, "Both TTFT and TPOT SLO targets were breached, indicating prefill/decode interference best mitigated with disaggregated serving."
	case ttftViolated && maxTTFTAvg >= 150:
		return PresetDisaggregated, fmt.Sprintf("TTFT SLO breaches with peak avg TTFT %.1fms point to compute-heavy prefill contention; disaggregated serving separates prefill and decode pools.", maxTTFTAvg)
	case maxTTFTShare >= 0.35 && avgOutput >= 256:
		return PresetDisaggregated, fmt.Sprintf("TTFT accounts for %.0f%% of end-to-end latency with %.0f avg output tokens; disaggregating prefill and decode balances both phases.", maxTTFTShare*100, avgOutput)
	case prefixHeavyTrace:
		return PresetKVRouter, "Workload traces exhibit shared-prefix patterns (RAG/prefix/code); KV-aware routing improves cache locality without full disaggregation overhead."
	case avgInput >= 1536:
		return PresetKVRouter, fmt.Sprintf("Moderate prompt length (%.0f avg tokens) favors KV-aware routing to maximize prefix cache hit ratios across workers.", avgInput)
	case ttftViolated:
		return PresetKVRouter, "TTFT SLO breach observed without TPOT degradation; KV-aware routing reduces redundant prompt processing before scaling to full disaggregation."
	case maxLoad >= 8 && maxGPUs >= 2:
		return PresetKVRouter, fmt.Sprintf("Multi-GPU deployment (%d GPUs) at load %.0f benefits from KV-aware request routing to balance cache reuse and queue depth.", maxGPUs, maxLoad)
	default:
		return PresetAggregated, "Short-context or light-load profile fits cleanly on aggregated Dynamo serving (dynamo-agg) with minimal coordination overhead."
	}
}

func effectiveLoad(r SimulationSummary) float64 {
	if isFinitePositive(r.Load) {
		return r.Load
	}
	if r.Concurrency > 0 {
		return float64(r.Concurrency)
	}
	return 0
}

func peakCheckUtilization(checks []SLOCheckResult) (float64, bool) {
	found := false
	peak := 0.0
	for _, c := range checks {
		if c.Utilization == nil {
			continue
		}
		if !found || *c.Utilization > peak {
			peak = *c.Utilization
			found = true
		}
	}
	return peak, found
}

func computeUtilization(actual, threshold float64) *float64 {
	if !isFinitePositive(threshold) || math.IsNaN(actual) || math.IsInf(actual, 0) {
		return nil
	}
	return floatPtr(round4(actual / threshold))
}

func isFinitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}

func floatPtr(v float64) *float64 {
	return &v
}

func boolPtr(v bool) *bool {
	return &v
}

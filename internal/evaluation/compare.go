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

// CompareRequest defines the HTTP payload for POST /api/v1/evaluations/compare.
type CompareRequest struct {
	SimulationIDs []string    `json:"simulationIds"`
	BaselineID    string      `json:"baselineId,omitempty"`
	SLOTargets    *SLOTargets `json:"sloTargets,omitempty"`
}

// MetricDelta captures the absolute and optional percentage difference relative to the baseline run.
// Percent is nil when the baseline metric value is zero or unavailable.
type MetricDelta struct {
	Absolute float64  `json:"absolute"`
	Percent  *float64 `json:"percent"`
}

// RunDeltaVsBaseline holds whole-graph latency, throughput, and goodput deltas against the baseline run.
type RunDeltaVsBaseline struct {
	BaselineID             string       `json:"baselineId"`
	IsBaseline             bool         `json:"isBaseline"`
	TTFTAvgMs              *MetricDelta `json:"ttftAvgMs,omitempty"`
	TTFTP95Ms              *MetricDelta `json:"ttftP95Ms,omitempty"`
	TTFTP99Ms              *MetricDelta `json:"ttftP99Ms,omitempty"`
	TPOTAvgMs              *MetricDelta `json:"tpotAvgMs,omitempty"`
	TPOTP95Ms              *MetricDelta `json:"tpotP95Ms,omitempty"`
	TPOTP99Ms              *MetricDelta `json:"tpotP99Ms,omitempty"`
	E2EAvgMs               *MetricDelta `json:"e2eAvgMs,omitempty"`
	E2EP95Ms               *MetricDelta `json:"e2eP95Ms,omitempty"`
	E2EP99Ms               *MetricDelta `json:"e2eP99Ms,omitempty"`
	OutputThroughputTokSec *MetricDelta `json:"outputThroughputTokSec,omitempty"`
	RequestRateRps         *MetricDelta `json:"requestRateRps,omitempty"`
	GoodputRps             *MetricDelta `json:"goodputRps,omitempty"`
}

// GraphScopeMetadata explicitly labels comparison rows as whole-graph non-additive measurements.
type GraphScopeMetadata struct {
	Scope           string `json:"scope"`
	NonAdditiveNote string `json:"nonAdditiveNote"`
	TotalGPUs       int    `json:"totalGpus"`
}

// ComparedRun represents one simulation run enriched with graph scope metadata, SLO checks, and baseline deltas.
type ComparedRun struct {
	Summary         SimulationSummary   `json:"summary"`
	ClientMetrics   *store.ClientMetrics `json:"clientMetrics,omitempty"`
	GoodputRps      *float64            `json:"goodputRps,omitempty"`
	GraphScope      GraphScopeMetadata  `json:"graphScope"`
	SLO             RunSLOEvaluation    `json:"slo"`
	DeltaVsBaseline *RunDeltaVsBaseline `json:"deltaVsBaseline,omitempty"`
}

// CompareResponse is returned by POST /api/v1/evaluations/compare.
type CompareResponse struct {
	Scope           string          `json:"scope"`
	BaselineID      string          `json:"baselineId"`
	Runs            []ComparedRun   `json:"runs"`
	OperatingPoints OperatingPoints `json:"operatingPoints"`
	Warnings        []string        `json:"warnings,omitempty"`
}

// RunComparisonInput pairs a persisted simulation run with its optional deployment record.
type RunComparisonInput struct {
	Run        store.SimulationRun
	Deployment *store.DeploymentRecord
}

// CompareRuns builds a deterministic whole-graph comparison matrix, SLO evaluation, knee analysis, and warnings.
func CompareRuns(inputs []RunComparisonInput, baselineID string, targets SLOTargets, extraWarnings []string) CompareResponse {
	warnings := make([]string, 0, len(extraWarnings)+4)
	warnings = append(warnings, extraWarnings...)

	if len(inputs) == 0 {
		return CompareResponse{
			Scope:           "graph",
			BaselineID:      baselineID,
			Runs:            []ComparedRun{},
			OperatingPoints: DeriveOperatingPoints(nil, targets),
			Warnings:        dedupeWarnings(warnings),
		}
	}

	if baselineID == "" {
		baselineID = inputs[0].Run.ID
	}

	models := make(map[string]struct{})
	clusters := make(map[string]struct{})
	presets := make(map[string]struct{})
	engines := make(map[string]struct{})
	traces := make(map[string]struct{})

	summaries := make([]SimulationSummary, 0, len(inputs))
	compared := make([]ComparedRun, 0, len(inputs))

	var baselineMetrics *store.ClientMetrics
	var baselineGoodput *float64
	baselineFound := false

	for _, in := range inputs {
		run := in.Run
		totalGPUs := 0
		summary := SimulationSummary{
			SimulationID: run.ID,
			DeploymentID: run.DeploymentID,
			ClusterID:    run.ClusterID,
			TraceID:      run.Config.TraceID,
			Status:       run.Status,
			Load:         float64(run.Config.Concurrency),
			Concurrency:  run.Config.Concurrency,
			InputTokens:  run.Config.InputTokens,
			OutputTokens: run.Config.OutputTokens,
		}
		if run.ClientMetrics != nil {
			cp := *run.ClientMetrics
			summary.ClientMetrics = &cp
		}
		if run.ClusterID != "" {
			clusters[run.ClusterID] = struct{}{}
		}
		if run.Config.TraceID != "" {
			traces[run.Config.TraceID] = struct{}{}
		}
		if in.Deployment != nil {
			dep := in.Deployment
			totalGPUs = computeDeploymentTotalGPUs(*dep)
			summary.DeploymentName = dep.Name
			summary.Model = dep.Model
			summary.Preset = dep.Preset
			summary.Engine = dep.Engine
			summary.TotalGPUs = totalGPUs
			if dep.Model != "" {
				models[dep.Model] = struct{}{}
			}
			if dep.Preset != "" {
				presets[dep.Preset] = struct{}{}
			}
			if dep.Engine != "" {
				engines[dep.Engine] = struct{}{}
			}
			if dep.Autoscaling != nil && dep.Autoscaling.Enabled {
				warnings = append(warnings, fmt.Sprintf("deployment %q (%s) has autoscaling enabled; replica shifts can distort multi-run comparisons", dep.Name, dep.ID))
			}
		} else {
			warnings = append(warnings, fmt.Sprintf("deployment %q for simulation %q not found; model, preset, and GPU totals unavailable", run.DeploymentID, run.ID))
		}
		if run.ClientMetrics == nil {
			warnings = append(warnings, fmt.Sprintf("simulation %q has no client metrics; SLO checks and deltas may be incomplete", run.ID))
		}

		gp := GoodputRps(summary.ClientMetrics)
		if run.ID == baselineID {
			baselineMetrics = summary.ClientMetrics
			baselineGoodput = gp
			baselineFound = true
		}

		summaries = append(summaries, summary)
		compared = append(compared, ComparedRun{
			Summary:       summary,
			ClientMetrics: summary.ClientMetrics,
			GoodputRps:    gp,
			GraphScope: GraphScopeMetadata{
				Scope:           "graph",
				NonAdditiveNote: NonAdditivePercentilesNote,
				TotalGPUs:       totalGPUs,
			},
			SLO: EvaluateRunSLO(run.ID, summary.ClientMetrics, targets),
		})
	}

	if !baselineFound {
		baselineID = compared[0].Summary.SimulationID
		baselineMetrics = compared[0].ClientMetrics
		baselineGoodput = compared[0].GoodputRps
	}

	for i := range compared {
		isBaseline := compared[i].Summary.SimulationID == baselineID
		compared[i].DeltaVsBaseline = computeRunDelta(
			baselineID,
			isBaseline,
			baselineMetrics,
			baselineGoodput,
			compared[i].ClientMetrics,
			compared[i].GoodputRps,
		)
	}

	if len(models) > 1 {
		warnings = append(warnings, fmt.Sprintf("mixed models compared (%s); latency and throughput comparisons may not be apples-to-apples", joinSortedKeys(models)))
	}
	if len(clusters) > 1 {
		warnings = append(warnings, fmt.Sprintf("mixed clusters compared (%s); hardware SKUs and interconnect topology may differ", joinSortedKeys(clusters)))
	}
	if len(presets) > 1 {
		warnings = append(warnings, fmt.Sprintf("differing deployment modes compared (%s); review per-role hardware allocation alongside whole-graph metrics", joinSortedKeys(presets)))
	}
	if len(engines) > 1 {
		warnings = append(warnings, fmt.Sprintf("mixed inference engines compared (%s); engine defaults and telemetry schemas differ", joinSortedKeys(engines)))
	}
	if len(traces) > 1 {
		warnings = append(warnings, fmt.Sprintf("differing workload traces compared (%s); prompt length and prefix reuse ratios differ", joinSortedKeys(traces)))
	}

	resp := CompareResponse{
		Scope:           "graph",
		BaselineID:      baselineID,
		Runs:            compared,
		OperatingPoints: DeriveOperatingPoints(summaries, targets),
	}
	if deduped := dedupeWarnings(warnings); len(deduped) > 0 {
		resp.Warnings = deduped
	}
	return resp
}

func computeRunDelta(
	baselineID string,
	isBaseline bool,
	base *store.ClientMetrics,
	baseGoodput *float64,
	cur *store.ClientMetrics,
	curGoodput *float64,
) *RunDeltaVsBaseline {
	delta := &RunDeltaVsBaseline{
		BaselineID: baselineID,
		IsBaseline: isBaseline,
	}
	if base == nil || cur == nil {
		return delta
	}
	delta.TTFTAvgMs = computeMetricDelta(base.TTFTAvgMs, cur.TTFTAvgMs)
	delta.TTFTP95Ms = computeMetricDelta(base.TTFTP95Ms, cur.TTFTP95Ms)
	delta.TTFTP99Ms = computeMetricDelta(base.TTFTP99Ms, cur.TTFTP99Ms)
	delta.TPOTAvgMs = computeMetricDelta(base.TPOTAvgMs, cur.TPOTAvgMs)
	delta.TPOTP95Ms = computeMetricDelta(base.TPOTP95Ms, cur.TPOTP95Ms)
	delta.TPOTP99Ms = computeMetricDelta(base.TPOTP99Ms, cur.TPOTP99Ms)
	delta.E2EAvgMs = computeMetricDelta(base.E2EAvgMs, cur.E2EAvgMs)
	delta.E2EP95Ms = computeMetricDelta(base.E2EP95Ms, cur.E2EP95Ms)
	delta.E2EP99Ms = computeMetricDelta(base.E2EP99Ms, cur.E2EP99Ms)
	delta.OutputThroughputTokSec = computeMetricDelta(base.OutputThroughputTokSec, cur.OutputThroughputTokSec)
	delta.RequestRateRps = computeMetricDelta(base.RequestRateRps, cur.RequestRateRps)
	if baseGoodput != nil && curGoodput != nil {
		delta.GoodputRps = computeMetricDelta(*baseGoodput, *curGoodput)
	}
	return delta
}

func computeMetricDelta(baseVal, curVal float64) *MetricDelta {
	if math.IsNaN(baseVal) || math.IsInf(baseVal, 0) || math.IsNaN(curVal) || math.IsInf(curVal, 0) {
		return nil
	}
	abs := round3(curVal - baseVal)
	var pct *float64
	if baseVal != 0 {
		pct = floatPtr(round3(((curVal - baseVal) / baseVal) * 100.0))
	}
	return &MetricDelta{
		Absolute: abs,
		Percent:  pct,
	}
}

func computeDeploymentTotalGPUs(dep store.DeploymentRecord) int {
	roleGPUs := func(rc *store.RoleConfig) int {
		if rc == nil || rc.Replicas <= 0 {
			return 0
		}
		tp := rc.TensorParallelSize
		if tp < 1 {
			tp = 1
		}
		pp := rc.PipelineParallelSize
		if pp < 1 {
			pp = 1
		}
		dp := rc.DataParallelSize
		if dp < 1 {
			dp = 1
		}
		return rc.Replicas * tp * pp * dp
	}
	if dep.Preset == PresetDisaggregated {
		if dep.Roles != nil {
			sum := roleGPUs(dep.Roles.Prefill) + roleGPUs(dep.Roles.Decode)
			if sum > 0 {
				return sum
			}
		}
		// Mirror default 1 prefill replica + dep.Replicas decode replicas used by telemetry synthesis.
		tp := dep.TensorPar
		if tp < 1 {
			tp = 1
		}
		reps := dep.Replicas
		if reps < 1 {
			reps = 1
		}
		return (1 + reps) * tp
	}
	if dep.Roles != nil && dep.Roles.Worker != nil {
		if total := roleGPUs(dep.Roles.Worker); total > 0 {
			return total
		}
	}
	reps := dep.Replicas
	if reps < 1 {
		reps = 1
	}
	tp := dep.TensorPar
	if tp < 1 {
		tp = 1
	}
	return reps * tp
}

func joinSortedKeys(set map[string]struct{}) string {
	keys := make([]string, 0, len(set))
	for k := range set {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return strings.Join(keys, ", ")
}

func dedupeWarnings(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(in))
	out := make([]string, 0, len(in))
	for _, w := range in {
		trimmed := strings.TrimSpace(w)
		if trimmed == "" {
			continue
		}
		if _, dup := seen[trimmed]; dup {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

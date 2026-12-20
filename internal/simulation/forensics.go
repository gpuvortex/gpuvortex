// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"sort"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
)

// Forensics finding severity levels.
const (
	SeverityCritical = "critical"
	SeverityWarning  = "warning"
	SeverityInfo     = "info"
)

// Deterministic bottleneck categories produced by the pure-Go forensics engine.
const (
	BottleneckKVTransferSaturation = "kv_transfer_saturation"
	BottleneckQueueContention      = "queue_contention"
	BottleneckPrefillBound         = "prefill_bound"
	BottleneckDecodeBound          = "decode_bound"
	BottleneckPodSkew              = "pod_skew"
	BottleneckMemoryPressure       = "memory_pressure"
	BottleneckThermalThrottle      = "thermal_throttle"
	BottleneckClockSkew            = "clock_skew"
)

// LatencyBreakdown decomposes whole-graph request latency into queue, prefill, KV transfer, and decode phases.
type LatencyBreakdown struct {
	QueueMs         *float64 `json:"queueMs"`
	PrefillMs       *float64 `json:"prefillMs"`
	DecodeMs        *float64 `json:"decodeMs"`
	KVTransferMs    *float64 `json:"kvTransferMs"`
	TotalMs         *float64 `json:"totalMs"`
	QueueShare      float64  `json:"queueShare"`
	PrefillShare    float64  `json:"prefillShare"`
	DecodeShare     float64  `json:"decodeShare"`
	KVTransferShare float64  `json:"kvTransferShare"`
	Estimated       bool     `json:"estimated"`
	Note            string   `json:"note,omitempty"`
}

// BottleneckFinding captures one deterministically ranked diagnosis with observed metric citations.
type BottleneckFinding struct {
	Rank           int      `json:"rank"`
	Category       string   `json:"category"`
	Severity       string   `json:"severity"`
	Scope          string   `json:"scope"`
	Summary        string   `json:"summary"`
	Evidence       []string `json:"evidence"`
	Recommendation string   `json:"recommendation"`
}

// ForensicsReport summarizes deterministic whole-graph bottleneck analysis for a simulation run.
type ForensicsReport struct {
	SimulationID        string              `json:"simulationId"`
	DeploymentID        string              `json:"deploymentId"`
	GeneratedAt         string              `json:"generatedAt"`
	Scope               string              `json:"scope"`
	LatencyBreakdown    LatencyBreakdown    `json:"latencyBreakdown"`
	PodSkewRatio        *float64            `json:"podSkewRatio"`
	KVTransferSaturated bool                `json:"kvTransferSaturated"`
	PrimaryBottleneck   *BottleneckFinding  `json:"primaryBottleneck,omitempty"`
	Findings            []BottleneckFinding `json:"findings"`
	Warnings            []string            `json:"warnings,omitempty"`
}

// PodMetricSample stores per-pod utilization or request counts reused from Prometheus range queries.
type PodMetricSample struct {
	PodName           string   `json:"podName"`
	Role              string   `json:"role"`
	GPUUtilizationPct *float64 `json:"gpuUtilizationPct,omitempty"`
	RunningRequests   *float64 `json:"runningRequests,omitempty"`
	WaitingRequests   *float64 `json:"waitingRequests,omitempty"`
}

// ForensicsInput aggregates simulation metadata, post-run telemetry, and optional per-pod/KV-transfer signals.
type ForensicsInput struct {
	Run          SimulationRunRecord
	Deployment   store.DeploymentRecord
	Telemetry    SimulationTelemetryResponse
	PodSamples   []PodMetricSample
	KVTransferMs *float64
	GeneratedAt  time.Time
}

// Forensics handles GET /api/v1/simulations/{id}/forensics.
func (h *Handler) Forensics(w http.ResponseWriter, r *http.Request) {
	report, err := h.GetForensics(r.Context(), r.PathValue("id"))
	if err != nil {
		writeSimError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, report)
}

// GetForensics computes the deterministic whole-graph forensics report for a simulation run.
func (h *Handler) GetForensics(ctx context.Context, id string) (ForensicsReport, error) {
	run, dep, cls, initWarnings, err := h.loadTelemetryContextByID(ctx, id)
	if err != nil {
		return ForensicsReport{}, err
	}
	_, report := h.collectTelemetryAndForensics(ctx, run, dep, cls, initWarnings, 0)
	return report, nil
}

// GetPostTelemetryAndForensics collects post-run telemetry and forensics in a single telemetry pass.
func (h *Handler) GetPostTelemetryAndForensics(ctx context.Context, id string, stepSec int) (SimulationTelemetryResponse, ForensicsReport, error) {
	if err := validateOptionalPositiveInt("stepSeconds", stepSec, 5, 300); err != nil {
		return SimulationTelemetryResponse{}, ForensicsReport{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_telemetry_query",
			Message: err.Error(),
			Field:   "step_seconds",
			Hint:    "Omit step_seconds for automatic sizing or pass an integer between 5 and 300.",
		}
	}
	run, dep, cls, initWarnings, err := h.loadTelemetryContextByID(ctx, id)
	if err != nil {
		return SimulationTelemetryResponse{}, ForensicsReport{}, err
	}
	telResp, report := h.collectTelemetryAndForensics(ctx, run, dep, cls, initWarnings, stepSec)
	return telResp, report, nil
}

func (h *Handler) collectTelemetryAndForensics(
	ctx context.Context,
	run SimulationRunRecord,
	dep store.DeploymentRecord,
	cls store.ClusterRecord,
	initWarnings []string,
	stepSec int,
) (SimulationTelemetryResponse, ForensicsReport) {
	telResp, extras := collectPostRunTelemetryWithExtras(ctx, run, dep, cls, h.k8s, h.promClient, TelemetryCollectorOptions{
		Step:                      time.Duration(stepSec) * time.Second,
		SimulationMode:            h.simulationMode,
		ClockSkewThresholdSeconds: h.clockSkewThreshold,
		NowFunc:                   h.nowFn,
		InitialWarnings:           initWarnings,
	})
	report := AnalyzeForensics(ForensicsInput{
		Run:          run,
		Deployment:   dep,
		Telemetry:    telResp,
		PodSamples:   extras.podSamples,
		KVTransferMs: extras.kvTransferMs,
		GeneratedAt:  resolveNow(h.nowFn),
	})
	return telResp, report
}

// AnalyzeForensics performs deterministic, LLM-free bottleneck detection and latency decomposition.
func AnalyzeForensics(input ForensicsInput) ForensicsReport {
	genAt := input.GeneratedAt.UTC()
	if genAt.IsZero() {
		genAt = time.Now().UTC()
	}

	warnings := make([]string, 0, len(input.Telemetry.Warnings)+4)
	warnings = append(warnings, input.Telemetry.Warnings...)

	roles := input.Telemetry.Roles
	if len(roles) == 0 {
		warnings = append(warnings, "role telemetry unavailable; hardware and queue bottleneck rules evaluated in degraded mode")
	}

	isDisagg := isDisaggregatedDeployment(input.Deployment, roles)
	breakdown, breakdownWarnings := computeLatencyBreakdown(input.Run, roles, isDisagg, input.KVTransferMs)
	warnings = append(warnings, breakdownWarnings...)

	skewRatio, skewRole, skewMax, skewMean, skewMetric, skewWarn := computePodSkewRatio(input.PodSamples, input.Telemetry.HardwareAllocation)
	if skewWarn != "" {
		warnings = append(warnings, skewWarn)
	}

	findings := make([]BottleneckFinding, 0, 8)
	kvSaturated := false

	// 1. KV transfer saturation (disaggregated prefill -> decode handoff).
	if finding, sat := detectKVTransferSaturation(isDisagg, roles, breakdown, input.KVTransferMs); finding != nil {
		findings = append(findings, *finding)
		kvSaturated = sat
	}

	// 2. Queue contention.
	if finding := detectQueueContention(roles, breakdown); finding != nil {
		findings = append(findings, *finding)
	}

	// 3. Prefill bound.
	if finding := detectPrefillBound(isDisagg, input.Run.ClientMetrics, roles, breakdown); finding != nil {
		findings = append(findings, *finding)
	}

	// 4. Decode bound.
	if finding := detectDecodeBound(isDisagg, input.Run.ClientMetrics, roles, breakdown); finding != nil {
		findings = append(findings, *finding)
	}

	// 5. Pod skew.
	if skewRatio != nil {
		if finding := detectPodSkew(*skewRatio, skewRole, skewMax, skewMean, skewMetric); finding != nil {
			findings = append(findings, *finding)
		}
	}

	// 6. Memory pressure (per GPU role).
	findings = append(findings, detectMemoryPressure(roles)...)

	// 7. Thermal throttling (per GPU role).
	findings = append(findings, detectThermalThrottle(roles)...)

	// 8. Clock skew between control plane and target Prometheus.
	if finding := detectClockSkewFinding(input.Telemetry.ClockSkewSeconds, input.Telemetry.ClockSkewWarning); finding != nil {
		findings = append(findings, *finding)
	}

	// Provide a healthy baseline info finding when no bottlenecks tripped and client metrics exist.
	if len(findings) == 0 && input.Run.ClientMetrics != nil && breakdown.TotalMs != nil && *breakdown.TotalMs > 0 {
		dominantCat := BottleneckDecodeBound
		dominantName := "decode"
		dominantShare := breakdown.DecodeShare
		if breakdown.PrefillShare > breakdown.DecodeShare {
			dominantCat = BottleneckPrefillBound
			dominantName = "prefill"
			dominantShare = breakdown.PrefillShare
		}
		findings = append(findings, BottleneckFinding{
			Category: dominantCat,
			Severity: SeverityInfo,
			Scope:    "graph",
			Summary:  fmt.Sprintf("No critical bottlenecks detected; workload is balanced and primarily %s-dominated", dominantName),
			Evidence: []string{
				fmt.Sprintf("%sShare=%.2f%% of estimated %.1fms total request latency", dominantName, dominantShare*100, *breakdown.TotalMs),
				fmt.Sprintf("ttftAvgMs=%.2fms, tpotAvgMs=%.2fms", input.Run.ClientMetrics.TTFTAvgMs, input.Run.ClientMetrics.TPOTAvgMs),
			},
			Recommendation: "Maintain the current topology or run a higher-concurrency sweep to locate the next SLO knee boundary.",
		})
	}

	sort.Slice(findings, func(i, j int) bool {
		ri := severityRank(findings[i].Severity)
		rj := severityRank(findings[j].Severity)
		if ri != rj {
			return ri > rj
		}
		if findings[i].Category != findings[j].Category {
			return findings[i].Category < findings[j].Category
		}
		if findings[i].Scope != findings[j].Scope {
			return findings[i].Scope < findings[j].Scope
		}
		return findings[i].Summary < findings[j].Summary
	})
	for i := range findings {
		findings[i].Rank = i + 1
	}

	report := ForensicsReport{
		SimulationID:        input.Run.ID,
		DeploymentID:        input.Run.DeploymentID,
		GeneratedAt:         genAt.Format(time.RFC3339Nano),
		Scope:               "graph",
		LatencyBreakdown:    breakdown,
		PodSkewRatio:        skewRatio,
		KVTransferSaturated: kvSaturated,
		Findings:            findings,
	}
	if len(findings) > 0 {
		primary := findings[0]
		report.PrimaryBottleneck = &primary
	}
	if deduped := dedupeTelemetryWarnings(warnings); len(deduped) > 0 {
		report.Warnings = deduped
	}
	return report
}

func computeLatencyBreakdown(
	run SimulationRunRecord,
	roles map[string]RoleTelemetry,
	isDisagg bool,
	directKVTransferMs *float64,
) (LatencyBreakdown, []string) {
	warnings := make([]string, 0)
	cm := run.ClientMetrics
	if cm == nil {
		warnings = append(warnings, "client metrics unavailable; latency phase breakdown could not be computed")
		return LatencyBreakdown{
			Estimated: true,
			Note:      "Latency breakdown unavailable because no end-to-end client metrics are recorded for this simulation run.",
		}, warnings
	}

	totalMs := cm.E2EAvgMs
	if !isFinitePositiveFloat(totalMs) {
		est := cm.TTFTAvgMs
		if run.Config.OutputTokens > 0 && cm.TPOTAvgMs > 0 {
			est += cm.TPOTAvgMs * float64(run.Config.OutputTokens)
		}
		totalMs = est
	}
	if !isFinitePositiveFloat(totalMs) {
		warnings = append(warnings, "client E2E and TTFT latency are zero or missing; latency phase breakdown skipped")
		return LatencyBreakdown{
			Estimated: true,
			Note:      "Latency breakdown unavailable because recorded E2E and TTFT durations are zero.",
		}, warnings
	}

	ttft := math.Max(0, cm.TTFTAvgMs)
	if ttft > totalMs {
		ttft = totalMs
	}

	// Estimate queue time from backend waiting/running ratio (falling back to frontend), or tail inflation.
	_, waiting, running := peakQueueRole(roles)
	queueMs := 0.0
	if waiting > 0 {
		ratio := waiting / (waiting + math.Max(1.0, running))
		queueMs = ttft * math.Min(0.65, ratio)
	} else if cm.TTFTAvgMs > 0 && cm.TTFTP95Ms > cm.TTFTAvgMs*1.6 {
		tailRatio := (cm.TTFTP95Ms - cm.TTFTAvgMs*1.35) / cm.TTFTP95Ms
		queueMs = ttft * math.Max(0, math.Min(0.30, tailRatio*0.5))
	}
	if queueMs > ttft {
		queueMs = ttft
	}

	// KV transfer duration: use observed Prometheus duration when available, else estimate for disaggregated topologies.
	kvTransferMs := 0.0
	hasDirectKV := directKVTransferMs != nil && !math.IsNaN(*directKVTransferMs) && !math.IsInf(*directKVTransferMs, 0) && *directKVTransferMs >= 0
	if hasDirectKV {
		kvTransferMs = *directKVTransferMs
	} else if isDisagg {
		pf, hasPF := roles["prefill"]
		dc, hasDC := roles["decode"]
		kvPressure := 0.0
		if hasPF && hasDC {
			kvPressure = math.Max(pf.Serving.KVCacheUsageRatio, dc.Serving.KVCacheUsageRatio)
		} else if hasDC {
			kvPressure = dc.Serving.KVCacheUsageRatio
		}
		inputFactor := math.Max(0.25, float64(maxInt(512, run.Config.InputTokens))/4096.0)
		pressureFactor := 0.10 + math.Max(0, kvPressure-0.45)*0.45
		kvTransferMs = math.Min(ttft*0.55, math.Max(0, (ttft-queueMs)*math.Min(0.45, pressureFactor*inputFactor*0.65)))
	}

	remainingAfterQueue := math.Max(0, ttft-queueMs)
	prefillMs := math.Max(0, remainingAfterQueue-kvTransferMs)
	decodeMs := math.Max(0, totalMs-ttft)

	sumPhases := queueMs + prefillMs + kvTransferMs + decodeMs
	if sumPhases > totalMs {
		totalMs = sumPhases
	}
	denom := totalMs
	if denom <= 0 {
		denom = sumPhases
	}

	qShare, pShare, kvShare, dShare := normalizeFourShares(queueMs, prefillMs, kvTransferMs, decodeMs, denom)
	note := "Phase durations are deterministically estimated from whole-graph client TTFT/TPOT/E2E observations and role queue/cache telemetry."
	if hasDirectKV {
		note = "KV transfer duration uses observed Prometheus transfer telemetry; queue, prefill, and decode phases are deterministically estimated from whole-graph client latencies."
	}

	return LatencyBreakdown{
		QueueMs:         simFloatPtr(round3(queueMs)),
		PrefillMs:       simFloatPtr(round3(prefillMs)),
		DecodeMs:        simFloatPtr(round3(decodeMs)),
		KVTransferMs:    simFloatPtr(round3(kvTransferMs)),
		TotalMs:         simFloatPtr(round3(totalMs)),
		QueueShare:      qShare,
		PrefillShare:    pShare,
		DecodeShare:     dShare,
		KVTransferShare: kvShare,
		Estimated:       true,
		Note:            note,
	}, warnings
}

func normalizeFourShares(q, p, kv, d, total float64) (float64, float64, float64, float64) {
	if total <= 0 {
		return 0, 0, 0, 0
	}
	qs := round4(math.Max(0, q) / total)
	ps := round4(math.Max(0, p) / total)
	kvs := round4(math.Max(0, kv) / total)
	ds := round4(math.Max(0, 1.0-(qs+ps+kvs)))
	return qs, ps, kvs, ds
}

func computePodSkewRatio(samples []PodMetricSample, hwAllocs []RoleHardwareAllocation) (ratio *float64, role string, peakVal float64, meanVal float64, metricName string, warning string) {
	byRole := make(map[string][]PodMetricSample)
	for _, s := range samples {
		r := telemetry.NormalizeComponentRole(s.Role)
		if r == "frontend" {
			continue
		}
		byRole[r] = append(byRole[r], s)
	}

	orderedRoles := []string{"prefill", "decode", "worker"}
	bestRatio := 0.0
	found := false

	for _, r := range orderedRoles {
		list := byRole[r]
		if len(list) < 2 {
			continue
		}
		utilVals := make([]float64, 0, len(list))
		runVals := make([]float64, 0, len(list))
		for _, s := range list {
			if s.GPUUtilizationPct != nil && *s.GPUUtilizationPct >= 0 && !math.IsNaN(*s.GPUUtilizationPct) && !math.IsInf(*s.GPUUtilizationPct, 0) {
				utilVals = append(utilVals, *s.GPUUtilizationPct)
			}
			if s.RunningRequests != nil && *s.RunningRequests >= 0 && !math.IsNaN(*s.RunningRequests) && !math.IsInf(*s.RunningRequests, 0) {
				runVals = append(runVals, *s.RunningRequests)
			}
		}

		vals := utilVals
		mName := "gpuUtilizationPct"
		if len(vals) < 2 {
			vals = runVals
			mName = "runningRequests"
		}
		if len(vals) < 2 {
			continue
		}
		sum := 0.0
		maxV := 0.0
		for _, v := range vals {
			sum += v
			if v > maxV {
				maxV = v
			}
		}
		mean := sum / float64(len(vals))
		if mean <= 0 {
			continue
		}
		skew := round3(maxV / mean)
		if !found || skew > bestRatio {
			bestRatio = skew
			role = r
			peakVal = round3(maxV)
			meanVal = round3(mean)
			metricName = mName
			found = true
		}
	}

	if found {
		return simFloatPtr(bestRatio), role, peakVal, meanVal, metricName, ""
	}

	// Emit a degradation warning when multi-pod GPU roles exist without per-pod telemetry samples.
	for _, alloc := range hwAllocs {
		if alloc.Role != "frontend" && alloc.PodCount >= 2 {
			return nil, "", 0, 0, "", "per-pod telemetry labels unavailable; pod skew ratio could not be computed"
		}
	}
	return nil, "", 0, 0, "", ""
}

func detectKVTransferSaturation(isDisagg bool, roles map[string]RoleTelemetry, bd LatencyBreakdown, directKV *float64) (*BottleneckFinding, bool) {
	if !isDisagg && directKV == nil {
		return nil, false
	}
	kvMs := 0.0
	if bd.KVTransferMs != nil {
		kvMs = *bd.KVTransferMs
	}
	pf := roles["prefill"]
	dc := roles["decode"]

	switch {
	case (directKV != nil && kvMs >= 100) || bd.KVTransferShare >= 0.25:
		return &BottleneckFinding{
			Category: BottleneckKVTransferSaturation,
			Severity: SeverityCritical,
			Scope:    "graph",
			Summary:  "KV cache transfer latency dominates disaggregated prefill-to-decode handoff",
			Evidence: []string{
				fmt.Sprintf("kvTransferMs=%.2fms (share=%.1f%%, threshold 100ms / 25%%)", kvMs, bd.KVTransferShare*100),
				fmt.Sprintf("prefillKV=%.2f, decodeKV=%.2f", pf.Serving.KVCacheUsageRatio, dc.Serving.KVCacheUsageRatio),
			},
			Recommendation: "Verify high-bandwidth NIXL/RDMA interconnect affinity between prefill and decode pods, co-locate pairs inside the same NVLink domain, or enable FP8 KV cache compression.",
		}, true
	case dc.Serving.KVCacheUsageRatio >= 0.85 && pf.Hardware.GPUUtilizationPct < 75 && dc.Serving.WaitingRequests >= 2:
		return &BottleneckFinding{
			Category: BottleneckKVTransferSaturation,
			Severity: SeverityCritical,
			Scope:    "decode",
			Summary:  "Disaggregated decode stalls with high KV cache occupancy while prefill stays underutilized",
			Evidence: []string{
				fmt.Sprintf("decode.kvCacheUsageRatio=%.3f (>= 0.85), decode.waitingRequests=%.2f (>= 2)", dc.Serving.KVCacheUsageRatio, dc.Serving.WaitingRequests),
				fmt.Sprintf("prefill.gpuUtilizationPct=%.1f%% (< 75%%)", pf.Hardware.GPUUtilizationPct),
			},
			Recommendation: "Inspect prefill-to-decode KV transfer bandwidth, increase decode pool capacity, or tune KV block transfer concurrency in NVIDIA Dynamo.",
		}, true
	case kvMs >= 40 && bd.KVTransferShare >= 0.15:
		return &BottleneckFinding{
			Category: BottleneckKVTransferSaturation,
			Severity: SeverityWarning,
			Scope:    "graph",
			Summary:  "Elevated KV cache transfer overhead observed between prefill and decode pools",
			Evidence: []string{
				fmt.Sprintf("kvTransferMs=%.2fms (share=%.1f%%, threshold 40ms / 15%%)", kvMs, bd.KVTransferShare*100),
				fmt.Sprintf("prefillKV=%.2f, decodeKV=%.2f", pf.Serving.KVCacheUsageRatio, dc.Serving.KVCacheUsageRatio),
			},
			Recommendation: "Review pod placement topology to minimize cross-node KV handoffs and compare against dynamo-kv-router for shorter prompts.",
		}, true
	case isDisagg && dc.Serving.KVCacheUsageRatio >= 0.80 && pf.Serving.KVCacheUsageRatio >= 0.70:
		return &BottleneckFinding{
			Category: BottleneckKVTransferSaturation,
			Severity: SeverityWarning,
			Scope:    "graph",
			Summary:  "Sustained high KV cache pressure on both prefill and decode pools suggests transfer backpressure",
			Evidence: []string{
				fmt.Sprintf("prefill.kvCacheUsageRatio=%.3f (>= 0.70), decode.kvCacheUsageRatio=%.3f (>= 0.80)", pf.Serving.KVCacheUsageRatio, dc.Serving.KVCacheUsageRatio),
				fmt.Sprintf("estimated kvTransferMs=%.2fms (share=%.1f%%)", kvMs, bd.KVTransferShare*100),
			},
			Recommendation: "Increase decode replica count or lower max concurrent requests per worker to release KV blocks faster.",
		}, true
	default:
		return nil, false
	}
}

func detectQueueContention(roles map[string]RoleTelemetry, bd LatencyBreakdown) *BottleneckFinding {
	roleName, waiting, running := peakQueueRole(roles)
	if roleName == "" {
		roleName = "graph"
	}
	queueMs := 0.0
	if bd.QueueMs != nil {
		queueMs = *bd.QueueMs
	}
	switch {
	case waiting >= 16 || (waiting >= 4 && waiting >= running) || bd.QueueShare >= 0.35:
		return &BottleneckFinding{
			Category: BottleneckQueueContention,
			Severity: SeverityCritical,
			Scope:    roleName,
			Summary:  fmt.Sprintf("Severe request queue contention on %s role", roleName),
			Evidence: []string{
				fmt.Sprintf("%s.waitingRequests=%.2f, runningRequests=%.2f", roleName, waiting, running),
				fmt.Sprintf("estimated queueMs=%.2fms (share=%.1f%%)", queueMs, bd.QueueShare*100),
			},
			Recommendation: "Add replicas for the saturated role or enable KV-aware routing (dynamo-kv-router) to smooth request queuing spikes.",
		}
	case waiting >= 4 || (waiting >= 2 && running > 0 && waiting/running >= 0.35) || bd.QueueShare >= 0.20:
		return &BottleneckFinding{
			Category: BottleneckQueueContention,
			Severity: SeverityWarning,
			Scope:    roleName,
			Summary:  fmt.Sprintf("Growing request queue backlog detected on %s role", roleName),
			Evidence: []string{
				fmt.Sprintf("%s.waitingRequests=%.2f, runningRequests=%.2f", roleName, waiting, running),
				fmt.Sprintf("estimated queueMs=%.2fms (share=%.1f%%)", queueMs, bd.QueueShare*100),
			},
			Recommendation: "Evaluate reducing per-replica concurrency or tuning batch size limits before scaling out replicas.",
		}
	default:
		return nil
	}
}

func detectPrefillBound(isDisagg bool, cm *store.ClientMetrics, roles map[string]RoleTelemetry, bd LatencyBreakdown) *BottleneckFinding {
	pf := roles["prefill"]
	dc := roles["decode"]
	wk := roles["worker"]
	prefillMs := 0.0
	if bd.PrefillMs != nil {
		prefillMs = *bd.PrefillMs
	}
	ttftAvg := 0.0
	if cm != nil {
		ttftAvg = cm.TTFTAvgMs
	}

	if isDisagg {
		switch {
		case (pf.Hardware.GPUUtilizationPct >= 90 && (pf.Hardware.GPUUtilizationPct-dc.Hardware.GPUUtilizationPct >= 15 || bd.PrefillShare >= 0.35)) || bd.PrefillShare >= 0.50:
			return &BottleneckFinding{
				Category: BottleneckPrefillBound,
				Severity: SeverityCritical,
				Scope:    "prefill",
				Summary:  "Prefill pool is compute-bound and drives elevated TTFT",
				Evidence: []string{
					fmt.Sprintf("prefill.gpuUtilizationPct=%.1f%% vs decode.gpuUtilizationPct=%.1f%%", pf.Hardware.GPUUtilizationPct, dc.Hardware.GPUUtilizationPct),
					fmt.Sprintf("prefillMs=%.2fms (share=%.1f%%), ttftAvgMs=%.2fms", prefillMs, bd.PrefillShare*100, ttftAvg),
				},
				Recommendation: "Scale prefill replicas independently, increase prefill chunk size/tensor parallelism, or route shared prefixes with dynamo-kv-router.",
			}
		case (pf.Hardware.GPUUtilizationPct >= 82 && bd.PrefillShare >= 0.25) || bd.PrefillShare >= 0.35 || ttftAvg >= 500:
			return &BottleneckFinding{
				Category: BottleneckPrefillBound,
				Severity: SeverityWarning,
				Scope:    "prefill",
				Summary:  "Prefill latency contributes a large share of end-to-end response time",
				Evidence: []string{
					fmt.Sprintf("prefill.gpuUtilizationPct=%.1f%%, prefillMs=%.2fms (share=%.1f%%)", pf.Hardware.GPUUtilizationPct, prefillMs, bd.PrefillShare*100),
					fmt.Sprintf("ttftAvgMs=%.2fms", ttftAvg),
				},
				Recommendation: "Monitor prefix cache hit ratio and consider adding prefill capacity ahead of higher prompt-length sweeps.",
			}
		}
		return nil
	}

	switch {
	case bd.PrefillShare >= 0.50:
		return &BottleneckFinding{
			Category: BottleneckPrefillBound,
			Severity: SeverityCritical,
			Scope:    "worker",
			Summary:  "Prompt prefill dominates aggregated worker latency",
			Evidence: []string{
				fmt.Sprintf("prefillMs=%.2fms (share=%.1f%%, threshold 50%%)", prefillMs, bd.PrefillShare*100),
				fmt.Sprintf("worker.gpuUtilizationPct=%.1f%%, ttftAvgMs=%.2fms", wk.Hardware.GPUUtilizationPct, ttftAvg),
			},
			Recommendation: "Switch to dynamo-disagg to isolate long prompt prefills from token decode, or enable KV-aware prefix caching.",
		}
	case bd.PrefillShare >= 0.35 || ttftAvg >= 500:
		return &BottleneckFinding{
			Category: BottleneckPrefillBound,
			Severity: SeverityWarning,
			Scope:    "worker",
			Summary:  "Elevated prefill share observed on aggregated workers",
			Evidence: []string{
				fmt.Sprintf("prefillMs=%.2fms (share=%.1f%%), ttftAvgMs=%.2fms", prefillMs, bd.PrefillShare*100, ttftAvg),
				fmt.Sprintf("worker.gpuUtilizationPct=%.1f%%", wk.Hardware.GPUUtilizationPct),
			},
			Recommendation: "Test dynamo-kv-router when prompts share prefixes, or evaluate dynamo-disagg for sustained long-context traffic.",
		}
	default:
		return nil
	}
}

func detectDecodeBound(isDisagg bool, cm *store.ClientMetrics, roles map[string]RoleTelemetry, bd LatencyBreakdown) *BottleneckFinding {
	scope := "worker"
	target := roles["worker"]
	if isDisagg {
		scope = "decode"
		target = roles["decode"]
	}
	pf := roles["prefill"]
	decodeMs := 0.0
	if bd.DecodeMs != nil {
		decodeMs = *bd.DecodeMs
	}
	tpotAvg := 0.0
	if cm != nil {
		tpotAvg = cm.TPOTAvgMs
	}

	switch {
	case (bd.DecodeShare >= 0.70 && (target.Hardware.GPUUtilizationPct >= 85 || tpotAvg >= 50)) ||
		(isDisagg && target.Hardware.GPUUtilizationPct >= 90 && target.Hardware.GPUUtilizationPct-pf.Hardware.GPUUtilizationPct >= 15):
		return &BottleneckFinding{
			Category: BottleneckDecodeBound,
			Severity: SeverityCritical,
			Scope:    scope,
			Summary:  fmt.Sprintf("Token decode phase saturates %s capacity", scope),
			Evidence: []string{
				fmt.Sprintf("%s.gpuUtilizationPct=%.1f%%, tpotAvgMs=%.2fms", scope, target.Hardware.GPUUtilizationPct, tpotAvg),
				fmt.Sprintf("decodeMs=%.2fms (share=%.1f%%)", decodeMs, bd.DecodeShare*100),
			},
			Recommendation: "Add decode replicas, raise tensor parallelism for higher HBM bandwidth per token, or quantize weights/KV cache (FP8).",
		}
	case bd.DecodeShare >= 0.65 && (target.Hardware.GPUUtilizationPct >= 70 || tpotAvg >= 25):
		return &BottleneckFinding{
			Category: BottleneckDecodeBound,
			Severity: SeverityWarning,
			Scope:    scope,
			Summary:  fmt.Sprintf("Decode phase accounts for most end-to-end latency on %s role", scope),
			Evidence: []string{
				fmt.Sprintf("%s.gpuUtilizationPct=%.1f%%, tpotAvgMs=%.2fms", scope, target.Hardware.GPUUtilizationPct, tpotAvg),
				fmt.Sprintf("decodeMs=%.2fms (share=%.1f%%)", decodeMs, bd.DecodeShare*100),
			},
			Recommendation: "Increase continuous batching efficiency or add decode capacity if TPOT SLO targets tighten.",
		}
	default:
		return nil
	}
}

func detectPodSkew(ratio float64, role string, peak, mean float64, metricName string) *BottleneckFinding {
	if role == "" {
		role = "worker"
	}
	switch {
	case ratio >= 1.75:
		return &BottleneckFinding{
			Category: BottleneckPodSkew,
			Severity: SeverityCritical,
			Scope:    role,
			Summary:  fmt.Sprintf("Severe load skew across %s pods (%.2fx peak-to-average)", role, ratio),
			Evidence: []string{
				fmt.Sprintf("podSkewRatio=%.3f (>= 1.75) on %s.%s", ratio, role, metricName),
				fmt.Sprintf("peakPod=%.2f vs roleMean=%.2f", peak, mean),
			},
			Recommendation: "Enable KV-aware or least-loaded routing in NVIDIA Dynamo and verify hot prefixes are not pinning traffic to a single pod.",
		}
	case ratio >= 1.35:
		return &BottleneckFinding{
			Category: BottleneckPodSkew,
			Severity: SeverityWarning,
			Scope:    role,
			Summary:  fmt.Sprintf("Moderate load imbalance across %s pods (%.2fx peak-to-average)", role, ratio),
			Evidence: []string{
				fmt.Sprintf("podSkewRatio=%.3f (>= 1.35) on %s.%s", ratio, role, metricName),
				fmt.Sprintf("peakPod=%.2f vs roleMean=%.2f", peak, mean),
			},
			Recommendation: "Inspect Dynamo router balancing weights and check whether heterogeneous GPU nodes or uneven request lengths cause stragglers.",
		}
	default:
		return nil
	}
}

func detectMemoryPressure(roles map[string]RoleTelemetry) []BottleneckFinding {
	var out []BottleneckFinding
	for _, role := range []string{"prefill", "decode", "worker"} {
		rt, ok := roles[role]
		if !ok {
			continue
		}
		hbmRatio := 0.0
		if rt.Hardware.GPUMemoryTotalMiB > 0 {
			hbmRatio = rt.Hardware.GPUMemoryUsedMiB / rt.Hardware.GPUMemoryTotalMiB
		}
		kvRatio := rt.Serving.KVCacheUsageRatio
		switch {
		case hbmRatio >= 0.92 || kvRatio >= 0.90:
			out = append(out, BottleneckFinding{
				Category: BottleneckMemoryPressure,
				Severity: SeverityCritical,
				Scope:    role,
				Summary:  fmt.Sprintf("Critical GPU memory or KV cache pressure on %s role", role),
				Evidence: []string{
					fmt.Sprintf("%s.hbmUsage=%.1f%% (%.0f / %.0f MiB)", role, hbmRatio*100, rt.Hardware.GPUMemoryUsedMiB, rt.Hardware.GPUMemoryTotalMiB),
					fmt.Sprintf("%s.kvCacheUsageRatio=%.3f (threshold 0.90)", role, kvRatio),
				},
				Recommendation: "Lower maxModelLen or concurrency, enable FP8 KV cache quantization, or scale out tensor parallelism to expand HBM headroom.",
			})
		case hbmRatio >= 0.85 || kvRatio >= 0.80:
			out = append(out, BottleneckFinding{
				Category: BottleneckMemoryPressure,
				Severity: SeverityWarning,
				Scope:    role,
				Summary:  fmt.Sprintf("Elevated GPU memory or KV cache utilization on %s role", role),
				Evidence: []string{
					fmt.Sprintf("%s.hbmUsage=%.1f%% (%.0f / %.0f MiB)", role, hbmRatio*100, rt.Hardware.GPUMemoryUsedMiB, rt.Hardware.GPUMemoryTotalMiB),
					fmt.Sprintf("%s.kvCacheUsageRatio=%.3f (threshold 0.80)", role, kvRatio),
				},
				Recommendation: "Watch for KV cache evictions or preemption spikes at higher concurrency and consider reserving extra HBM margin.",
			})
		}
	}
	return out
}

func detectThermalThrottle(roles map[string]RoleTelemetry) []BottleneckFinding {
	var out []BottleneckFinding
	for _, role := range []string{"prefill", "decode", "worker"} {
		rt, ok := roles[role]
		if !ok {
			continue
		}
		temp := rt.Hardware.GPUTemperatureC
		switch {
		case temp >= 85:
			out = append(out, BottleneckFinding{
				Category: BottleneckThermalThrottle,
				Severity: SeverityCritical,
				Scope:    role,
				Summary:  fmt.Sprintf("Critical GPU temperature on %s role risks thermal throttling", role),
				Evidence: []string{
					fmt.Sprintf("%s.gpuTemperatureC=%.1fC (>= 85.0C)", role, temp),
					fmt.Sprintf("%s.gpuPowerWatts=%.1fW", role, rt.Hardware.GPUPowerWatts),
				},
				Recommendation: "Inspect datacenter airflow, node cooling health, and GPU clock throttling counters via DCGM before running further benchmarks.",
			})
		case temp >= 78:
			out = append(out, BottleneckFinding{
				Category: BottleneckThermalThrottle,
				Severity: SeverityWarning,
				Scope:    role,
				Summary:  fmt.Sprintf("Elevated GPU temperature on %s role approaching throttle margin", role),
				Evidence: []string{
					fmt.Sprintf("%s.gpuTemperatureC=%.1fC (>= 78.0C)", role, temp),
					fmt.Sprintf("%s.gpuPowerWatts=%.1fW", role, rt.Hardware.GPUPowerWatts),
				},
				Recommendation: "Monitor thermal stability across longer soak runs and verify sustained boost clocks stay flat.",
			})
		}
	}
	return out
}

func detectClockSkewFinding(skewSeconds float64, warning string) *BottleneckFinding {
	absSkew := math.Abs(skewSeconds)
	if warning == "" && absSkew <= telemetry.DefaultClockSkewThresholdSeconds {
		return nil
	}
	sev := SeverityWarning
	if absSkew >= 60 {
		sev = SeverityCritical
	}
	evidence := []string{
		fmt.Sprintf("clockSkewSeconds=%+.2fs (threshold %.1fs)", skewSeconds, telemetry.DefaultClockSkewThresholdSeconds),
	}
	if warning != "" {
		evidence = append(evidence, warning)
	}
	return &BottleneckFinding{
		Category:       BottleneckClockSkew,
		Severity:       sev,
		Scope:          "graph",
		Summary:        fmt.Sprintf("Clock skew (%+.2fs) detected between control plane and Prometheus", skewSeconds),
		Evidence:       evidence,
		Recommendation: "Synchronize NTP/chrony across control-plane and GPU cluster hosts to eliminate window alignment drift in correlated metrics.",
	}
}

func peakQueueRole(roles map[string]RoleTelemetry) (roleName string, waiting float64, running float64) {
	found := false
	for _, role := range []string{"prefill", "decode", "worker"} {
		rt, ok := roles[role]
		if !ok {
			continue
		}
		w := math.Max(rt.Serving.WaitingRequests, rt.Serving.QueueDepth)
		if !found || w > waiting {
			found = true
			roleName = role
			waiting = w
			running = rt.Serving.RunningRequests
		}
	}
	if found && waiting > 0 {
		return roleName, waiting, running
	}
	if fe, ok := roles["frontend"]; ok {
		w := math.Max(fe.Serving.WaitingRequests, fe.Serving.QueueDepth)
		if !found || w > waiting {
			return "frontend", w, fe.Serving.RunningRequests
		}
	}
	return roleName, waiting, running
}

func isDisaggregatedDeployment(dep store.DeploymentRecord, roles map[string]RoleTelemetry) bool {
	if dep.Preset == "dynamo-disagg" {
		return true
	}
	_, hasPF := roles["prefill"]
	_, hasDC := roles["decode"]
	return hasPF && hasDC
}

func severityRank(sev string) int {
	switch sev {
	case SeverityCritical:
		return 3
	case SeverityWarning:
		return 2
	default:
		return 1
	}
}

func isFinitePositiveFloat(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}

func simFloatPtr(v float64) *float64 {
	return &v
}

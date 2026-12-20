// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
)

// Shared hardware allocation types aliased from internal/telemetry.
type NodeGPUAllocation = telemetry.NodeGPUAllocation
type RoleHardwareAllocation = telemetry.RoleHardwareAllocation

// NonAdditivePercentilesNote documents strict scope separation between graph-level percentiles and role-level metrics.
const NonAdditivePercentilesNote = "Latency percentiles (TTFT, TPOT, E2E P95/P99) are measured exclusively at whole-graph scope from end-to-end client observations and are never summed or averaged across Dynamo roles."

const (
	defaultLiveWindow = 5 * time.Minute
	minLiveWindow     = 30 * time.Second
	maxLiveWindow     = 60 * time.Minute
	minQuerySpan      = 60 * time.Second
	defaultQueryStep  = 15 * time.Second
	minQueryStep      = 5 * time.Second
	maxQueryStep      = 5 * time.Minute
)

// MetricPoint holds one timestamped scalar observation.
type MetricPoint struct {
	Timestamp string  `json:"timestamp"`
	Value     float64 `json:"value"`
}

// ServingMetrics summarizes Dynamo frontend and inference engine serving telemetry for one role.
type ServingMetrics struct {
	QueueDepth          float64 `json:"queueDepth"`
	RunningRequests     float64 `json:"runningRequests"`
	WaitingRequests     float64 `json:"waitingRequests"`
	KVCacheUsageRatio   float64 `json:"kvCacheUsageRatio"`
	PrefixCacheHitRatio float64 `json:"prefixCacheHitRatio"`
	ThroughputTokSec    float64 `json:"throughputTokSec"`
}

// HardwareMetrics summarizes NVIDIA DCGM hardware telemetry attributed to one role.
type HardwareMetrics struct {
	GPUUtilizationPct float64 `json:"gpuUtilizationPct"`
	GPUMemoryUsedMiB  float64 `json:"gpuMemoryUsedMiB"`
	GPUMemoryTotalMiB float64 `json:"gpuMemoryTotalMiB"`
	GPUPowerWatts     float64 `json:"gpuPowerWatts"`
	GPUTemperatureC   float64 `json:"gpuTemperatureC"`
}

// RoleTelemetry holds role-scoped serving metrics, hardware metrics, and raw aligned time series.
type RoleTelemetry struct {
	Role     string                   `json:"role"`
	Serving  ServingMetrics           `json:"serving"`
	Hardware HardwareMetrics          `json:"hardware"`
	Series   map[string][]MetricPoint `json:"series"`
}

// GraphOverviewTelemetry locks end-to-end client latency percentiles and throughput to whole-graph scope.
type GraphOverviewTelemetry struct {
	Scope                     string         `json:"scope"`
	ClientMetrics             *ClientMetrics `json:"clientMetrics,omitempty"`
	TotalGPUs                 int            `json:"totalGpus"`
	AggregateThroughputTokSec float64        `json:"aggregateThroughputTokSec"`
	NonAdditiveNote           string         `json:"nonAdditiveNote"`
}

// SimulationTelemetryResponse is returned by live and post-run simulation telemetry endpoints.
type SimulationTelemetryResponse struct {
	SimulationID       string                   `json:"simulationId"`
	DeploymentID       string                   `json:"deploymentId"`
	Status             string                   `json:"status"`
	WindowStart        string                   `json:"windowStart"`
	WindowEnd          string                   `json:"windowEnd"`
	ClockSkewSeconds   float64                  `json:"clockSkewSeconds"`
	ClockSkewWarning   string                   `json:"clockSkewWarning,omitempty"`
	GraphScope         GraphOverviewTelemetry   `json:"graphScope"`
	Roles              map[string]RoleTelemetry `json:"roles"`
	HardwareAllocation []RoleHardwareAllocation `json:"hardwareAllocation"`
	Warnings           []string                 `json:"warnings,omitempty"`
}

// TelemetryCollectorOptions configures windowing, clock-skew detection, and stub fallback behavior.
type TelemetryCollectorOptions struct {
	Window                    time.Duration
	Step                      time.Duration
	SimulationMode            string
	ClockSkewThresholdSeconds float64
	NowFunc                   func() time.Time
	InitialWarnings           []string
}

type telemetryModeConfig struct {
	mode        string
	aggregation string // "latest" or "mean"
	windowStart time.Time
	windowEnd   time.Time
	step        time.Duration
}

type promQuerySpec struct {
	key      string
	promQL   string
	additive bool
	isRatio  bool
}

// CollectLiveTelemetry gathers recent Dynamo/engine/DCGM telemetry and per-role hardware/DRA allocations for a simulation run.
func CollectLiveTelemetry(
	ctx context.Context,
	run SimulationRunRecord,
	dep store.DeploymentRecord,
	cls store.ClusterRecord,
	k8sClient k8s.ClusterClient,
	promClient *telemetry.PrometheusClient,
	opts TelemetryCollectorOptions,
) SimulationTelemetryResponse {
	now := resolveNow(opts.NowFunc)
	window := opts.Window
	if window <= 0 {
		window = defaultLiveWindow
	}
	if window < minLiveWindow {
		window = minLiveWindow
	}
	if window > maxLiveWindow {
		window = maxLiveWindow
	}

	windowEnd := now
	if isTerminalStatus(run.Status) {
		if finished, ok := parseSimTime(run.FinishedAt); ok {
			windowEnd = finished
		}
	}
	windowStart := windowEnd.Add(-window)
	if started, ok := parseSimTime(run.StartedAt); ok && started.Before(windowEnd) && started.After(windowStart) {
		windowStart = started
	}
	if windowEnd.Sub(windowStart) < minQuerySpan {
		windowStart = windowEnd.Add(-minQuerySpan)
	}

	step := resolveStep(windowEnd.Sub(windowStart), opts.Step)
	return collectSimulationTelemetry(ctx, run, dep, cls, k8sClient, promClient, opts, telemetryModeConfig{
		mode:        "live",
		aggregation: "latest",
		windowStart: windowStart,
		windowEnd:   windowEnd,
		step:        step,
	})
}

type telemetryExtras struct {
	podSamples   []PodMetricSample
	kvTransferMs *float64
}

func collectSimulationTelemetry(
	ctx context.Context,
	run SimulationRunRecord,
	dep store.DeploymentRecord,
	cls store.ClusterRecord,
	k8sClient k8s.ClusterClient,
	promClient *telemetry.PrometheusClient,
	opts TelemetryCollectorOptions,
	cfg telemetryModeConfig,
) SimulationTelemetryResponse {
	resp, _ := collectSimulationTelemetryWithExtras(ctx, run, dep, cls, k8sClient, promClient, opts, cfg)
	return resp
}

func collectSimulationTelemetryWithExtras(
	ctx context.Context,
	run SimulationRunRecord,
	dep store.DeploymentRecord,
	cls store.ClusterRecord,
	k8sClient k8s.ClusterClient,
	promClient *telemetry.PrometheusClient,
	opts TelemetryCollectorOptions,
	cfg telemetryModeConfig,
) (SimulationTelemetryResponse, telemetryExtras) {
	warnings := make([]string, 0, len(opts.InitialWarnings))
	warnings = append(warnings, opts.InitialWarnings...)

	simMode := strings.ToLower(strings.TrimSpace(opts.SimulationMode))
	if simMode == "" {
		simMode = config.SimulationModeStub
	}
	threshold := opts.ClockSkewThresholdSeconds
	if threshold <= 0 {
		threshold = telemetry.DefaultClockSkewThresholdSeconds
	}
	localNow := resolveNow(opts.NowFunc)

	pods, hwAllocs, hwWarnings := collectRoleHardwareAllocations(ctx, dep, cls, k8sClient, promClient == nil || simMode == config.SimulationModeStub)
	warnings = append(warnings, hwWarnings...)

	rolesList := expectedRolesForDeployment(dep, hwAllocs)
	alignedStart := cfg.windowStart.UTC()
	alignedEnd := cfg.windowEnd.UTC()
	var skewSeconds float64
	var skewWarning string
	var rolesMap map[string]RoleTelemetry
	var extras telemetryExtras

	if promClient != nil {
		remoteNow, timeErr := promClient.ServerTime(ctx)
		if timeErr != nil {
			warnings = append(warnings, "Prometheus unreachable: "+redact.Sanitize(timeErr.Error()))
			if simMode == config.SimulationModeStub {
				rolesMap = buildDeterministicRoleTelemetry(run, dep, rolesList, alignedStart, alignedEnd, cfg.step, cfg.aggregation)
			} else {
				rolesMap = buildEmptyRoleTelemetry(rolesList)
			}
		} else {
			alignedStart, alignedEnd, skewSeconds, skewWarning = telemetry.AlignWindowForClockSkew(
				cfg.windowStart,
				cfg.windowEnd,
				localNow,
				remoteNow,
				threshold,
			)
			var promWarnings []string
			rolesMap, extras, promWarnings = queryPrometheusRoleTelemetryWithExtras(
				ctx,
				promClient,
				dep,
				pods,
				hwAllocs,
				rolesList,
				alignedStart,
				alignedEnd,
				cfg.step,
				cfg.aggregation,
			)
			warnings = append(warnings, promWarnings...)
		}
	} else {
		rolesMap = buildDeterministicRoleTelemetry(run, dep, rolesList, alignedStart, alignedEnd, cfg.step, cfg.aggregation)
	}

	graphScope := buildGraphOverview(run, dep, hwAllocs, rolesMap)
	resp := SimulationTelemetryResponse{
		SimulationID:       run.ID,
		DeploymentID:       run.DeploymentID,
		Status:             run.Status,
		WindowStart:        alignedStart.Format(time.RFC3339Nano),
		WindowEnd:          alignedEnd.Format(time.RFC3339Nano),
		ClockSkewSeconds:   skewSeconds,
		ClockSkewWarning:   skewWarning,
		GraphScope:         graphScope,
		Roles:              rolesMap,
		HardwareAllocation: hwAllocs,
	}
	deduped := dedupeTelemetryWarnings(warnings)
	if len(deduped) > 0 {
		resp.Warnings = deduped
	}
	return resp, extras
}

func collectRoleHardwareAllocations(
	ctx context.Context,
	dep store.DeploymentRecord,
	cls store.ClusterRecord,
	k8sClient k8s.ClusterClient,
	allowStubFallback bool,
) ([]k8s.PodDiagnostic, []RoleHardwareAllocation, []string) {
	warnings := make([]string, 0)
	var pods []k8s.PodDiagnostic
	var nodes []k8s.NodeInfo
	var draClaims []k8s.DRAClaimAllocation
	var draErr error

	if k8sClient != nil && strings.TrimSpace(dep.Namespace) != "" {
		listedPods, err := k8sClient.ListPods(ctx, cls.Kubeconfig, dep.Namespace)
		if err != nil {
			if k8s.IsForbiddenError(err) {
				warnings = append(warnings, "pod listing restricted by Kubernetes RBAC (403 Forbidden)")
			} else {
				warnings = append(warnings, "pod listing unavailable: "+redact.Sanitize(err.Error()))
			}
		} else {
			pods = listedPods
		}

		listedNodes, _, nodeErr := k8sClient.InspectNodes(ctx, cls.Kubeconfig)
		if nodeErr != nil {
			if k8s.IsForbiddenError(nodeErr) {
				warnings = append(warnings, "node inspection restricted by Kubernetes RBAC (403 Forbidden); GPU SKU labels unavailable")
			} else {
				warnings = append(warnings, "node inspection unavailable: "+redact.Sanitize(nodeErr.Error()))
			}
		} else {
			nodes = listedNodes
		}

		claims, _, listDRAErr := k8sClient.ListDRAAllocations(ctx, cls.Kubeconfig, dep.Namespace)
		if listDRAErr != nil {
			draErr = listDRAErr
		} else {
			draClaims = claims
		}
	}

	allocs, draWarnings := telemetry.BuildRoleHardwareAllocations(pods, nodes, draClaims, draErr)
	warnings = append(warnings, draWarnings...)
	if len(allocs) == 0 && allowStubFallback {
		allocs = synthesizeStubHardwareAllocations(dep)
	}
	if allocs == nil {
		allocs = []RoleHardwareAllocation{}
	}
	return pods, allocs, warnings
}

func queryPrometheusRoleTelemetryWithExtras(
	ctx context.Context,
	promClient *telemetry.PrometheusClient,
	dep store.DeploymentRecord,
	pods []k8s.PodDiagnostic,
	hwAllocs []RoleHardwareAllocation,
	rolesList []string,
	start, end time.Time,
	step time.Duration,
	aggregation string,
) (map[string]RoleTelemetry, telemetryExtras, []string) {
	warnings := make([]string, 0)
	var extras telemetryExtras
	ns := escapePromLabelValue(strings.TrimSpace(dep.Namespace))
	engine := strings.ToLower(strings.TrimSpace(dep.Engine))

	servingSpecs := buildServingQuerySpecs(engine, ns)
	dcgmSpecs := []promQuerySpec{
		{key: "gpuUtilizationPct", promQL: "avg by (Hostname, node, instance, exported_pod, pod) (DCGM_FI_DEV_GPU_UTIL)", additive: false},
		{key: "gpuMemoryUsedMiB", promQL: "sum by (Hostname, node, instance, exported_pod, pod) (DCGM_FI_DEV_FB_USED)", additive: true},
		{key: "gpuMemoryFreeMiB", promQL: "sum by (Hostname, node, instance, exported_pod, pod) (DCGM_FI_DEV_FB_FREE)", additive: true},
		{key: "gpuPowerWatts", promQL: "sum by (Hostname, node, instance, exported_pod, pod) (DCGM_FI_DEV_POWER_USAGE)", additive: true},
		{key: "gpuTemperatureC", promQL: "avg by (Hostname, node, instance, exported_pod, pod) (DCGM_FI_DEV_GPU_TEMP)", additive: false},
	}

	podRole := make(map[string]string, len(pods))
	for _, p := range pods {
		if strings.EqualFold(p.Role, "simulation-runner") || strings.HasPrefix(strings.ToLower(p.Name), "gv-sim-") {
			continue
		}
		podRole[p.Name] = telemetry.NormalizeComponentRole(p.Role)
		podRole[strings.ToLower(p.Name)] = telemetry.NormalizeComponentRole(p.Role)
	}

	type nodeRoleShare struct {
		role   string
		weight float64
	}
	gpuRolesByNode := make(map[string][]nodeRoleShare)
	nodeTotals := make(map[string]float64)
	for _, alloc := range hwAllocs {
		if alloc.Role == "frontend" && (alloc.ExactAccelerators == nil || *alloc.ExactAccelerators == 0) {
			continue
		}
		for _, n := range alloc.Nodes {
			if n.NodeName == "" || n.NodeName == "unscheduled" {
				continue
			}
			w := 1.0
			if n.ExactAccelerators != nil && *n.ExactAccelerators > 0 {
				w = float64(*n.ExactAccelerators)
			} else if strings.HasPrefix(n.AcceleratorDisplay, ">=") {
				if parsed, err := strconv.Atoi(strings.TrimPrefix(n.AcceleratorDisplay, ">=")); err == nil && parsed > 0 {
					w = float64(parsed)
				}
			}
			gpuRolesByNode[n.NodeName] = append(gpuRolesByNode[n.NodeName], nodeRoleShare{role: alloc.Role, weight: w})
			nodeTotals[n.NodeName] += w
		}
	}

	// Accumulate samples per role -> metricKey -> timestamp -> (sum, count).
	type bucket struct {
		sum   float64
		count int
	}
	type podAgg struct {
		role      string
		podName   string
		gpuUtil   bucket
		running   bucket
		waiting   bucket
	}
	podSamplesAcc := make(map[string]*podAgg)
	recordPodMetric := func(labels map[string]string, role, metricKey string, pts []telemetry.PromRangePoint) {
		if metricKey != "gpuUtilizationPct" && metricKey != "runningRequests" && metricKey != "waitingRequests" {
			return
		}
		podName := extractSeriesPodName(labels)
		if podName == "" || strings.HasPrefix(strings.ToLower(podName), "gv-sim-") {
			return
		}
		if len(pts) == 0 {
			return
		}
		k := role + "\x00" + podName
		pa, ok := podSamplesAcc[k]
		if !ok {
			pa = &podAgg{role: role, podName: podName}
			podSamplesAcc[k] = pa
		}
		target := &pa.gpuUtil
		switch metricKey {
		case "runningRequests":
			target = &pa.running
		case "waitingRequests":
			target = &pa.waiting
		}
		if aggregation == "latest" {
			target.sum += pts[len(pts)-1].Value
			target.count++
			return
		}
		for _, pt := range pts {
			target.sum += pt.Value
			target.count++
		}
	}

	acc := make(map[string]map[string]map[int64]*bucket)
	for _, r := range rolesList {
		acc[r] = make(map[string]map[int64]*bucket)
	}
	ensureRole := func(role string) {
		if _, ok := acc[role]; !ok {
			acc[role] = make(map[string]map[int64]*bucket)
		}
	}
	addPoint := func(role, metricKey string, ts time.Time, val float64, weight float64, additive, isRatio bool) {
		ensureRole(role)
		v := val
		if isRatio && v > 1.0 && v <= 100.0 {
			v = v / 100.0
		}
		if additive {
			v *= weight
		}
		m, ok := acc[role][metricKey]
		if !ok {
			m = make(map[int64]*bucket)
			acc[role][metricKey] = m
		}
		key := ts.UTC().UnixNano()
		b, ok := m[key]
		if !ok {
			b = &bucket{}
			m[key] = b
		}
		b.sum += v
		b.count++
	}

	for _, spec := range servingSpecs {
		seriesList, err := promClient.QueryRange(ctx, spec.promQL, start, end, step)
		if err != nil {
			warnings = append(warnings, fmt.Sprintf("Prometheus serving query %q failed: %s", spec.key, redact.Sanitize(err.Error())))
			continue
		}
		for _, s := range seriesList {
			role := resolveServingSeriesRole(s.Metric, podRole, rolesList)
			recordPodMetric(s.Metric, role, spec.key, s.Points)
			for _, pt := range s.Points {
				addPoint(role, spec.key, pt.Timestamp, pt.Value, 1.0, spec.additive, spec.isRatio)
			}
		}
	}

	for _, spec := range dcgmSpecs {
		seriesList, err := promClient.QueryRange(ctx, spec.promQL, start, end, step)
		if err != nil {
			warnings = append(warnings, fmt.Sprintf("Prometheus DCGM query %q failed: %s", spec.key, redact.Sanitize(err.Error())))
			continue
		}
		for _, s := range seriesList {
			if role, ok := resolveSeriesPodRole(s.Metric, podRole); ok {
				recordPodMetric(s.Metric, role, spec.key, s.Points)
				for _, pt := range s.Points {
					addPoint(role, spec.key, pt.Timestamp, pt.Value, 1.0, spec.additive, false)
				}
				continue
			}
			for nodeName, shares := range gpuRolesByNode {
				if _, matched := telemetry.MatchPrometheusSampleToNode(nodeName, s.Metric); !matched {
					continue
				}
				totalW := nodeTotals[nodeName]
				if totalW <= 0 {
					totalW = float64(len(shares))
				}
				for _, sh := range shares {
					weight := 1.0
					if spec.additive {
						weight = sh.weight / totalW
					}
					for _, pt := range s.Points {
						addPoint(sh.role, spec.key, pt.Timestamp, pt.Value, weight, spec.additive, false)
					}
				}
			}
		}
	}

	if isDisaggregatedRoles(dep, rolesList) {
		kvSeries, kvErr := promClient.QueryRange(ctx, "avg(dynamo_kv_transfer_duration_milliseconds) or (avg(dynamo_nixl_transfer_duration_seconds) * 1000)", start, end, step)
		if kvErr == nil {
			var sum float64
			var count int
			var lastVal float64
			for _, s := range kvSeries {
				for _, pt := range s.Points {
					sum += pt.Value
					count++
					lastVal = pt.Value
				}
			}
			if count > 0 {
				v := round3(sum / float64(count))
				if aggregation == "latest" {
					v = round3(lastVal)
				}
				extras.kvTransferMs = &v
			}
		}
	}

	if len(podSamplesAcc) > 0 {
		samples := make([]PodMetricSample, 0, len(podSamplesAcc))
		for _, pa := range podSamplesAcc {
			sample := PodMetricSample{
				PodName: pa.podName,
				Role:    pa.role,
			}
			if pa.gpuUtil.count > 0 {
				v := round3(pa.gpuUtil.sum / float64(pa.gpuUtil.count))
				sample.GPUUtilizationPct = &v
			}
			if pa.running.count > 0 {
				v := round3(pa.running.sum / float64(pa.running.count))
				sample.RunningRequests = &v
			}
			if pa.waiting.count > 0 {
				v := round3(pa.waiting.sum / float64(pa.waiting.count))
				sample.WaitingRequests = &v
			}
			samples = append(samples, sample)
		}
		sort.Slice(samples, func(i, j int) bool {
			if samples[i].Role != samples[j].Role {
				return samples[i].Role < samples[j].Role
			}
			return samples[i].PodName < samples[j].PodName
		})
		extras.podSamples = samples
	}

	out := make(map[string]RoleTelemetry, len(acc))
	for role, metricsByKey := range acc {
		seriesMap := make(map[string][]MetricPoint)
		buildSeries := func(metricKey string, additive bool) []MetricPoint {
			byTS, ok := metricsByKey[metricKey]
			if !ok || len(byTS) == 0 {
				return nil
			}
			keys := make([]int64, 0, len(byTS))
			for k := range byTS {
				keys = append(keys, k)
			}
			sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
			pts := make([]MetricPoint, 0, len(keys))
			for _, k := range keys {
				b := byTS[k]
				v := b.sum
				if !additive && b.count > 1 {
					v = b.sum / float64(b.count)
				}
				pts = append(pts, MetricPoint{
					Timestamp: time.Unix(0, k).UTC().Format(time.RFC3339),
					Value:     round3(v),
				})
			}
			return pts
		}

		for _, spec := range servingSpecs {
			if pts := buildSeries(spec.key, spec.additive); len(pts) > 0 {
				seriesMap[spec.key] = pts
			}
		}
		if _, hasQueue := seriesMap["queueDepth"]; !hasQueue {
			if waiting, hasWait := seriesMap["waitingRequests"]; hasWait {
				seriesMap["queueDepth"] = cloneMetricPoints(waiting)
			}
		}
		for _, spec := range dcgmSpecs {
			if spec.key == "gpuMemoryFreeMiB" {
				continue
			}
			if pts := buildSeries(spec.key, spec.additive); len(pts) > 0 {
				seriesMap[spec.key] = pts
			}
		}

		usedPts := buildSeries("gpuMemoryUsedMiB", true)
		freePts := buildSeries("gpuMemoryFreeMiB", true)
		if len(usedPts) > 0 && len(freePts) > 0 {
			freeByTS := make(map[string]float64, len(freePts))
			for _, p := range freePts {
				freeByTS[p.Timestamp] = p.Value
			}
			totalPts := make([]MetricPoint, 0, len(usedPts))
			for _, u := range usedPts {
				if f, ok := freeByTS[u.Timestamp]; ok {
					totalPts = append(totalPts, MetricPoint{
						Timestamp: u.Timestamp,
						Value:     round3(u.Value + f),
					})
				}
			}
			if len(totalPts) > 0 {
				seriesMap["gpuMemoryTotalMiB"] = totalPts
			}
		}

		out[role] = RoleTelemetry{
			Role:     role,
			Serving:  summarizeServingMetrics(seriesMap, aggregation),
			Hardware: summarizeHardwareMetrics(seriesMap, aggregation),
			Series:   seriesMap,
		}
	}
	return out, extras, warnings
}

func extractSeriesPodName(labels map[string]string) string {
	for _, k := range []string{"exported_pod", "pod", "pod_name"} {
		if v := strings.TrimSpace(labels[k]); v != "" {
			return v
		}
	}
	return ""
}

func isDisaggregatedRoles(dep store.DeploymentRecord, rolesList []string) bool {
	if dep.Preset == "dynamo-disagg" {
		return true
	}
	hasPrefill := false
	hasDecode := false
	for _, r := range rolesList {
		if r == "prefill" {
			hasPrefill = true
		} else if r == "decode" {
			hasDecode = true
		}
	}
	return hasPrefill && hasDecode
}

func buildServingQuerySpecs(engine, ns string) []promQuerySpec {
	nsFilter := ""
	if ns != "" {
		nsFilter = fmt.Sprintf(`namespace="%s"`, ns)
	}
	sel := func(metric string) string {
		if nsFilter == "" {
			return metric
		}
		return fmt.Sprintf("%s{%s}", metric, nsFilter)
	}

	switch engine {
	case "sglang":
		return []promQuerySpec{
			{key: "runningRequests", promQL: fmt.Sprintf("%s or %s", sel("sglang:num_running_reqs"), sel("dynamo_frontend_inflight_requests")), additive: true},
			{key: "waitingRequests", promQL: fmt.Sprintf("%s or %s", sel("sglang:num_queue_reqs"), sel("dynamo_frontend_queued_requests")), additive: true},
			{key: "kvCacheUsageRatio", promQL: sel("sglang:token_usage"), additive: false, isRatio: true},
			{key: "prefixCacheHitRatio", promQL: fmt.Sprintf("%s or %s", sel("sglang:cache_hit_rate"), sel("dynamo_frontend_kv_cache_hit_ratio")), additive: false, isRatio: true},
			{key: "throughputTokSec", promQL: fmt.Sprintf("rate(%s[1m]) or %s", sel("sglang:generation_tokens_total"), sel("dynamo_frontend_output_tokens_per_second")), additive: true},
		}
	case "trtllm":
		return []promQuerySpec{
			{key: "runningRequests", promQL: fmt.Sprintf("%s or %s", sel("trtllm_num_requests_running"), sel("dynamo_frontend_inflight_requests")), additive: true},
			{key: "waitingRequests", promQL: fmt.Sprintf("%s or %s", sel("trtllm_num_requests_waiting"), sel("dynamo_frontend_queued_requests")), additive: true},
			{key: "kvCacheUsageRatio", promQL: sel("trtllm_kv_cache_utilization"), additive: false, isRatio: true},
			{key: "prefixCacheHitRatio", promQL: fmt.Sprintf("%s or %s", sel("trtllm_kv_cache_hit_rate"), sel("dynamo_frontend_kv_cache_hit_ratio")), additive: false, isRatio: true},
			{key: "throughputTokSec", promQL: fmt.Sprintf("rate(%s[1m]) or %s", sel("trtllm_generation_tokens_total"), sel("dynamo_frontend_output_tokens_per_second")), additive: true},
		}
	default:
		return []promQuerySpec{
			{key: "runningRequests", promQL: fmt.Sprintf("%s or %s", sel("vllm:num_requests_running"), sel("dynamo_frontend_inflight_requests")), additive: true},
			{key: "waitingRequests", promQL: fmt.Sprintf("%s or %s", sel("vllm:num_requests_waiting"), sel("dynamo_frontend_queued_requests")), additive: true},
			{key: "kvCacheUsageRatio", promQL: fmt.Sprintf("%s or %s", sel("vllm:kv_cache_usage_perc"), sel("vllm:gpu_cache_usage_perc")), additive: false, isRatio: true},
			{key: "prefixCacheHitRatio", promQL: fmt.Sprintf("%s or %s", sel("vllm:prefix_cache_hit_rate"), sel("dynamo_frontend_kv_cache_hit_ratio")), additive: false, isRatio: true},
			{key: "throughputTokSec", promQL: fmt.Sprintf("rate(%s[1m]) or rate(%s[1m]) or %s", sel("vllm:generation_tokens_total"), sel("vllm:prompt_tokens_total"), sel("dynamo_frontend_output_tokens_per_second")), additive: true},
		}
	}
}

func resolveSeriesPodRole(labels map[string]string, podRole map[string]string) (string, bool) {
	for _, k := range []string{"exported_pod", "pod", "pod_name"} {
		podName := strings.TrimSpace(labels[k])
		if podName == "" {
			continue
		}
		if r, ok := podRole[podName]; ok {
			return r, true
		}
		if r, ok := podRole[strings.ToLower(podName)]; ok {
			return r, true
		}
	}
	return "", false
}

func resolveServingSeriesRole(labels map[string]string, podRole map[string]string, knownRoles []string) string {
	if r, ok := resolveSeriesPodRole(labels, podRole); ok {
		return r
	}
	for _, k := range []string{"role", "component", "dynamo_component", "nvidia_com_dynamo_component_type"} {
		val := strings.ToLower(strings.TrimSpace(labels[k]))
		if val != "" {
			return telemetry.NormalizeComponentRole(val)
		}
	}
	for _, k := range []string{"exported_pod", "pod", "pod_name", "service", "exported_service", "job"} {
		val := strings.ToLower(strings.TrimSpace(labels[k]))
		if val == "" {
			continue
		}
		for _, candidate := range []string{"prefill", "decode", "frontend", "worker"} {
			if strings.Contains(val, candidate) {
				return candidate
			}
		}
	}
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(labels["__name__"])), "dynamo_frontend_") {
		return "frontend"
	}
	for _, r := range knownRoles {
		if r == "decode" || r == "worker" {
			return r
		}
	}
	if len(knownRoles) > 0 {
		return knownRoles[0]
	}
	return "worker"
}

func buildDeterministicRoleTelemetry(
	run SimulationRunRecord,
	dep store.DeploymentRecord,
	rolesList []string,
	start, end time.Time,
	step time.Duration,
	aggregation string,
) map[string]RoleTelemetry {
	timestamps := generateWindowTimestamps(start, end, step)
	baseThroughput := 640.0
	if run.ClientMetrics != nil && run.ClientMetrics.OutputThroughputTokSec > 0 {
		baseThroughput = run.ClientMetrics.OutputThroughputTokSec
	} else if run.Config.Concurrency > 0 {
		baseThroughput = math.Max(180.0, float64(run.Config.Concurrency)*42.0)
	}
	baseConcurrency := float64(maxInt(1, run.Config.Concurrency))
	isKVRouter := dep.Preset == "dynamo-kv-router"

	out := make(map[string]RoleTelemetry, len(rolesList))
	for _, role := range rolesList {
		series := make(map[string][]MetricPoint)
		makeCurve := func(base, amp, phase float64, minV, maxV float64, decimals int) []MetricPoint {
			pts := make([]MetricPoint, len(timestamps))
			n := float64(maxInt(1, len(timestamps)-1))
			for i, ts := range timestamps {
				t := float64(i) / n
				wave := math.Sin(t*math.Pi*2.0 + phase)
				val := base + amp*wave
				if val < minV {
					val = minV
				}
				if maxV > 0 && val > maxV {
					val = maxV
				}
				scale := math.Pow(10, float64(decimals))
				pts[i] = MetricPoint{
					Timestamp: ts.Format(time.RFC3339),
					Value:     math.Round(val*scale) / scale,
				}
			}
			return pts
		}

		switch role {
		case "frontend":
			queueBase := math.Max(1.0, baseConcurrency*0.25)
			prefixBase := 0.36
			if isKVRouter {
				queueBase = math.Max(0.5, baseConcurrency*0.14)
				prefixBase = 0.72
			}
			series["runningRequests"] = makeCurve(baseConcurrency, math.Max(1.0, baseConcurrency*0.15), 0.1, 0, 0, 2)
			series["waitingRequests"] = makeCurve(queueBase, math.Max(0.5, queueBase*0.35), 0.7, 0, 0, 2)
			series["queueDepth"] = cloneMetricPoints(series["waitingRequests"])
			series["kvCacheUsageRatio"] = makeCurve(0.0, 0.0, 0, 0, 1, 3)
			series["prefixCacheHitRatio"] = makeCurve(prefixBase, 0.05, 0.4, 0, 1, 3)
			series["throughputTokSec"] = makeCurve(baseThroughput, baseThroughput*0.06, 0.0, 0, 0, 2)
		case "prefill":
			series["runningRequests"] = makeCurve(math.Max(1.0, baseConcurrency*0.45), math.Max(0.5, baseConcurrency*0.12), 0.3, 0, 0, 2)
			series["waitingRequests"] = makeCurve(math.Max(0.5, baseConcurrency*0.15), 0.6, 0.9, 0, 0, 2)
			series["queueDepth"] = cloneMetricPoints(series["waitingRequests"])
			series["kvCacheUsageRatio"] = makeCurve(0.42, 0.06, 0.2, 0, 1, 3)
			series["prefixCacheHitRatio"] = makeCurve(0.54, 0.05, 0.6, 0, 1, 3)
			series["throughputTokSec"] = makeCurve(baseThroughput*1.35, baseThroughput*0.09, 0.2, 0, 0, 2)
			series["gpuUtilizationPct"] = makeCurve(84.0, 6.5, 0.3, 0, 100, 2)
			series["gpuMemoryUsedMiB"] = makeCurve(52428, 2048, 0.2, 0, 81920, 1)
			series["gpuMemoryTotalMiB"] = makeCurve(81920, 0, 0, 0, 81920, 1)
			series["gpuPowerWatts"] = makeCurve(520.0, 32.0, 0.3, 0, 700, 1)
			series["gpuTemperatureC"] = makeCurve(69.0, 2.5, 0.5, 0, 95, 1)
		case "decode":
			series["runningRequests"] = makeCurve(math.Max(1.0, baseConcurrency*0.75), math.Max(0.5, baseConcurrency*0.14), 0.8, 0, 0, 2)
			series["waitingRequests"] = makeCurve(math.Max(0.25, baseConcurrency*0.08), 0.4, 1.1, 0, 0, 2)
			series["queueDepth"] = cloneMetricPoints(series["waitingRequests"])
			series["kvCacheUsageRatio"] = makeCurve(0.72, 0.07, 0.5, 0, 1, 3)
			series["prefixCacheHitRatio"] = makeCurve(0.61, 0.04, 0.9, 0, 1, 3)
			series["throughputTokSec"] = makeCurve(baseThroughput, baseThroughput*0.05, 0.4, 0, 0, 2)
			series["gpuUtilizationPct"] = makeCurve(68.0, 5.0, 0.7, 0, 100, 2)
			series["gpuMemoryUsedMiB"] = makeCurve(64512, 1536, 0.6, 0, 81920, 1)
			series["gpuMemoryTotalMiB"] = makeCurve(81920, 0, 0, 0, 81920, 1)
			series["gpuPowerWatts"] = makeCurve(410.0, 24.0, 0.8, 0, 700, 1)
			series["gpuTemperatureC"] = makeCurve(62.0, 2.0, 1.0, 0, 95, 1)
		default: // "worker"
			queueBase := math.Max(0.8, baseConcurrency*0.22)
			kvBase := 0.64
			prefixBase := 0.34
			if isKVRouter {
				queueBase = math.Max(0.3, baseConcurrency*0.10)
				kvBase = 0.56
				prefixBase = 0.74
			}
			series["runningRequests"] = makeCurve(baseConcurrency, math.Max(0.8, baseConcurrency*0.15), 0.2, 0, 0, 2)
			series["waitingRequests"] = makeCurve(queueBase, math.Max(0.3, queueBase*0.3), 0.8, 0, 0, 2)
			series["queueDepth"] = cloneMetricPoints(series["waitingRequests"])
			series["kvCacheUsageRatio"] = makeCurve(kvBase, 0.06, 0.3, 0, 1, 3)
			series["prefixCacheHitRatio"] = makeCurve(prefixBase, 0.04, 0.5, 0, 1, 3)
			series["throughputTokSec"] = makeCurve(baseThroughput, baseThroughput*0.06, 0.2, 0, 0, 2)
			series["gpuUtilizationPct"] = makeCurve(76.0, 6.0, 0.4, 0, 100, 2)
			series["gpuMemoryUsedMiB"] = makeCurve(58368, 2048, 0.3, 0, 81920, 1)
			series["gpuMemoryTotalMiB"] = makeCurve(81920, 0, 0, 0, 81920, 1)
			series["gpuPowerWatts"] = makeCurve(465.0, 28.0, 0.4, 0, 700, 1)
			series["gpuTemperatureC"] = makeCurve(65.0, 2.2, 0.7, 0, 95, 1)
		}

		out[role] = RoleTelemetry{
			Role:     role,
			Serving:  summarizeServingMetrics(series, aggregation),
			Hardware: summarizeHardwareMetrics(series, aggregation),
			Series:   series,
		}
	}
	return out
}

func buildEmptyRoleTelemetry(rolesList []string) map[string]RoleTelemetry {
	out := make(map[string]RoleTelemetry, len(rolesList))
	for _, r := range rolesList {
		out[r] = RoleTelemetry{
			Role:   r,
			Series: map[string][]MetricPoint{},
		}
	}
	return out
}

func synthesizeStubHardwareAllocations(dep store.DeploymentRecord) []RoleHardwareAllocation {
	zero := 0
	makeRole := func(role string, podCount, gpusPerPod int, nodeName string) RoleHardwareAllocation {
		total := podCount * gpusPerPod
		nodeExact := total
		podNames := make([]string, podCount)
		for i := 0; i < podCount; i++ {
			podNames[i] = fmt.Sprintf("dynamo-%s-%d", role, i)
		}
		return RoleHardwareAllocation{
			Role:               role,
			PodCount:           podCount,
			ExactAccelerators:  &total,
			AcceleratorDisplay: strconv.Itoa(total),
			DRAStatus:          telemetry.DRAStatusNone,
			Nodes: []NodeGPUAllocation{
				{
					NodeName:           nodeName,
					GPUSku:             "NVIDIA-H100-80GB-HBM3",
					ExactAccelerators:  &nodeExact,
					AcceleratorDisplay: strconv.Itoa(nodeExact),
					PodNames:           podNames,
				},
			},
		}
	}

	frontend := RoleHardwareAllocation{
		Role:               "frontend",
		PodCount:           1,
		ExactAccelerators:  &zero,
		AcceleratorDisplay: "0",
		DRAStatus:          telemetry.DRAStatusNone,
		Nodes: []NodeGPUAllocation{
			{
				NodeName:           "stub-gpu-node-0",
				GPUSku:             "NVIDIA-H100-80GB-HBM3",
				ExactAccelerators:  &zero,
				AcceleratorDisplay: "0",
				PodNames:           []string{"dynamo-frontend-0"},
			},
		},
	}

	if dep.Preset == "dynamo-disagg" {
		pReps, pGPUs := 1, maxInt(1, dep.TensorPar)
		dReps, dGPUs := maxInt(1, dep.Replicas), maxInt(1, dep.TensorPar)
		if dep.Roles != nil {
			if dep.Roles.Prefill != nil {
				pReps = maxInt(1, dep.Roles.Prefill.Replicas)
				pGPUs = maxInt(1, dep.Roles.Prefill.TensorParallelSize)
			}
			if dep.Roles.Decode != nil {
				dReps = maxInt(1, dep.Roles.Decode.Replicas)
				dGPUs = maxInt(1, dep.Roles.Decode.TensorParallelSize)
			}
		}
		return []RoleHardwareAllocation{
			frontend,
			makeRole("prefill", pReps, pGPUs, "stub-gpu-node-0"),
			makeRole("decode", dReps, dGPUs, "stub-gpu-node-1"),
		}
	}

	wReps, wGPUs := maxInt(1, dep.Replicas), maxInt(1, dep.TensorPar)
	if dep.Roles != nil && dep.Roles.Worker != nil {
		wReps = maxInt(1, dep.Roles.Worker.Replicas)
		wGPUs = maxInt(1, dep.Roles.Worker.TensorParallelSize)
	}
	return []RoleHardwareAllocation{
		frontend,
		makeRole("worker", wReps, wGPUs, "stub-gpu-node-1"),
	}
}

func expectedRolesForDeployment(dep store.DeploymentRecord, hwAllocs []RoleHardwareAllocation) []string {
	roleSet := make(map[string]struct{})
	for _, alloc := range hwAllocs {
		roleSet[alloc.Role] = struct{}{}
	}
	roleSet["frontend"] = struct{}{}
	if dep.Preset == "dynamo-disagg" {
		roleSet["prefill"] = struct{}{}
		roleSet["decode"] = struct{}{}
	} else {
		if _, hasPrefill := roleSet["prefill"]; !hasPrefill {
			if _, hasDecode := roleSet["decode"]; !hasDecode {
				roleSet["worker"] = struct{}{}
			}
		}
	}
	ordered := []string{"frontend", "prefill", "decode", "worker"}
	out := make([]string, 0, len(roleSet))
	for _, r := range ordered {
		if _, ok := roleSet[r]; ok {
			out = append(out, r)
		}
	}
	return out
}

func buildGraphOverview(
	run SimulationRunRecord,
	dep store.DeploymentRecord,
	hwAllocs []RoleHardwareAllocation,
	rolesMap map[string]RoleTelemetry,
) GraphOverviewTelemetry {
	totalGPUs := 0
	if len(hwAllocs) > 0 {
		for _, alloc := range hwAllocs {
			if alloc.ExactAccelerators != nil {
				totalGPUs += *alloc.ExactAccelerators
			} else if strings.HasPrefix(alloc.AcceleratorDisplay, ">=") {
				if parsed, err := strconv.Atoi(strings.TrimPrefix(alloc.AcceleratorDisplay, ">=")); err == nil && parsed > 0 {
					totalGPUs += parsed
				}
			}
		}
	} else {
		totalGPUs = maxInt(1, dep.Replicas) * maxInt(1, dep.TensorPar)
	}

	var clientCopy *ClientMetrics
	aggThroughput := 0.0
	if run.ClientMetrics != nil {
		cp := *run.ClientMetrics
		clientCopy = &cp
		if cp.OutputThroughputTokSec > 0 {
			aggThroughput = cp.OutputThroughputTokSec
		}
	}
	// Never sum throughput across prefill+decode or frontend+worker.
	if aggThroughput == 0 {
		for _, candidate := range []string{"decode", "worker", "frontend"} {
			if rt, ok := rolesMap[candidate]; ok && rt.Serving.ThroughputTokSec > 0 {
				aggThroughput = rt.Serving.ThroughputTokSec
				break
			}
		}
	}

	return GraphOverviewTelemetry{
		Scope:                     "graph",
		ClientMetrics:             clientCopy,
		TotalGPUs:                 totalGPUs,
		AggregateThroughputTokSec: round2(aggThroughput),
		NonAdditiveNote:           NonAdditivePercentilesNote,
	}
}

func summarizeServingMetrics(series map[string][]MetricPoint, mode string) ServingMetrics {
	return ServingMetrics{
		QueueDepth:          aggregateSeries(series["queueDepth"], mode),
		RunningRequests:     aggregateSeries(series["runningRequests"], mode),
		WaitingRequests:     aggregateSeries(series["waitingRequests"], mode),
		KVCacheUsageRatio:   aggregateSeries(series["kvCacheUsageRatio"], mode),
		PrefixCacheHitRatio: aggregateSeries(series["prefixCacheHitRatio"], mode),
		ThroughputTokSec:    aggregateSeries(series["throughputTokSec"], mode),
	}
}

func summarizeHardwareMetrics(series map[string][]MetricPoint, mode string) HardwareMetrics {
	return HardwareMetrics{
		GPUUtilizationPct: aggregateSeries(series["gpuUtilizationPct"], mode),
		GPUMemoryUsedMiB:  aggregateSeries(series["gpuMemoryUsedMiB"], mode),
		GPUMemoryTotalMiB: aggregateSeries(series["gpuMemoryTotalMiB"], mode),
		GPUPowerWatts:     aggregateSeries(series["gpuPowerWatts"], mode),
		GPUTemperatureC:   aggregateSeries(series["gpuTemperatureC"], mode),
	}
}

func aggregateSeries(pts []MetricPoint, mode string) float64 {
	if len(pts) == 0 {
		return 0
	}
	if mode == "mean" {
		sum := 0.0
		for _, p := range pts {
			sum += p.Value
		}
		return round3(sum / float64(len(pts)))
	}
	return pts[len(pts)-1].Value
}

func generateWindowTimestamps(start, end time.Time, step time.Duration) []time.Time {
	s := start.UTC()
	e := end.UTC()
	if e.Before(s) {
		e = s
	}
	if step <= 0 {
		step = defaultQueryStep
	}
	span := e.Sub(s)
	if span < step {
		return []time.Time{s, e}
	}
	maxPoints := 60
	if int(span/step)+1 > maxPoints {
		step = span / time.Duration(maxPoints-1)
	}
	out := make([]time.Time, 0, int(span/step)+2)
	for cur := s; !cur.After(e); cur = cur.Add(step) {
		out = append(out, cur)
	}
	if len(out) == 0 || out[len(out)-1].Before(e) {
		out = append(out, e)
	}
	return out
}

func resolveStep(span, requested time.Duration) time.Duration {
	if requested > 0 {
		if requested < minQueryStep {
			return minQueryStep
		}
		if requested > maxQueryStep {
			return maxQueryStep
		}
		return requested
	}
	computed := span / 20
	if computed < defaultQueryStep {
		if span <= 2*time.Minute {
			return defaultQueryStep
		}
		computed = minQueryStep
	}
	if computed > maxQueryStep {
		computed = maxQueryStep
	}
	return computed.Truncate(time.Second)
}

func resolveNow(fn func() time.Time) time.Time {
	if fn != nil {
		return fn().UTC()
	}
	return time.Now().UTC()
}

func parseSimTime(raw string) (time.Time, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return time.Time{}, false
	}
	if t, err := time.Parse(time.RFC3339Nano, trimmed); err == nil {
		return t.UTC(), true
	}
	if t, err := time.Parse(time.RFC3339, trimmed); err == nil {
		return t.UTC(), true
	}
	return time.Time{}, false
}

func escapePromLabelValue(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)
	return r.Replace(s)
}

func cloneMetricPoints(in []MetricPoint) []MetricPoint {
	if len(in) == 0 {
		return nil
	}
	out := make([]MetricPoint, len(in))
	copy(out, in)
	return out
}

func dedupeTelemetryWarnings(in []string) []string {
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
	return out
}

func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}

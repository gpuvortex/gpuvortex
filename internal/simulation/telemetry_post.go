// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
)

// CollectPostRunTelemetry aggregates full-run Dynamo/engine/DCGM telemetry and per-role hardware/DRA allocations
// using window means across the simulation execution interval.
func CollectPostRunTelemetry(
	ctx context.Context,
	run SimulationRunRecord,
	dep store.DeploymentRecord,
	cls store.ClusterRecord,
	k8sClient k8s.ClusterClient,
	promClient *telemetry.PrometheusClient,
	opts TelemetryCollectorOptions,
) SimulationTelemetryResponse {
	resp, _ := collectPostRunTelemetryWithExtras(ctx, run, dep, cls, k8sClient, promClient, opts)
	return resp
}

func collectPostRunTelemetryWithExtras(
	ctx context.Context,
	run SimulationRunRecord,
	dep store.DeploymentRecord,
	cls store.ClusterRecord,
	k8sClient k8s.ClusterClient,
	promClient *telemetry.PrometheusClient,
	opts TelemetryCollectorOptions,
) (SimulationTelemetryResponse, telemetryExtras) {
	now := resolveNow(opts.NowFunc)
	warnings := make([]string, 0, len(opts.InitialWarnings)+1)
	warnings = append(warnings, opts.InitialWarnings...)

	windowEnd := now
	if finished, ok := parseSimTime(run.FinishedAt); ok {
		windowEnd = finished
	} else {
		warnings = append(warnings, "simulation has not reached a terminal state; post-run telemetry covers elapsed runtime up to now")
	}

	windowStart := run.CreatedAt.UTC()
	if started, ok := parseSimTime(run.StartedAt); ok {
		windowStart = started
	}
	if windowStart.IsZero() || windowStart.After(windowEnd) {
		windowStart = windowEnd.Add(-minQuerySpan)
	}
	if windowEnd.Sub(windowStart) < 30*time.Second {
		windowStart = windowEnd.Add(-minQuerySpan)
	}

	step := resolvePostRunStep(windowEnd.Sub(windowStart), opts.Step)
	nextOpts := opts
	nextOpts.InitialWarnings = warnings

	return collectSimulationTelemetryWithExtras(ctx, run, dep, cls, k8sClient, promClient, nextOpts, telemetryModeConfig{
		mode:        "post",
		aggregation: "mean",
		windowStart: windowStart,
		windowEnd:   windowEnd,
		step:        step,
	})
}

func resolvePostRunStep(span, requested time.Duration) time.Duration {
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
	if computed < minQueryStep {
		computed = minQueryStep
	}
	if computed > maxQueryStep {
		computed = maxQueryStep
	}
	return computed.Truncate(time.Second)
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// ErrRunnerUnavailable signals that the configured simulation runner cannot execute or stop runs.
var ErrRunnerUnavailable = errors.New("simulation runner unavailable")

// UnavailableRunner reports that simulation execution is unavailable without fabricating run results.
type UnavailableRunner struct {
	detail string
}

// NewUnavailableRunner constructs a Runner that returns ErrRunnerUnavailable with a sanitized detail.
func NewUnavailableRunner(detail string) *UnavailableRunner {
	clean := redact.Sanitize(strings.TrimSpace(detail))
	if clean == "" {
		clean = "simulation runner is unavailable"
	}
	return &UnavailableRunner{detail: clean}
}

func (r *UnavailableRunner) Start(ctx context.Context, _ RunRequest) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	return fmt.Errorf("%w: %s", ErrRunnerUnavailable, r.detail)
}

func (r *UnavailableRunner) Stop(ctx context.Context, _ string) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	return fmt.Errorf("%w: %s", ErrRunnerUnavailable, r.detail)
}

// RunRequest carries everything a Runner needs to execute a single simulation run.
type RunRequest struct {
	Run            SimulationRunRecord
	Cluster        store.ClusterRecord
	Deployment     store.DeploymentRecord
	Trace          TraceDataset
	StartupTimeout time.Duration
	DataDir        string
}

// Runner orchestrates execution and cancellation of simulation runs.
type Runner interface {
	Start(ctx context.Context, req RunRequest) error
	Stop(ctx context.Context, runID string) error
}

// ValidateEvaluationAutoscalingGate rejects simulations against deployments with autoscaling enabled.
func ValidateEvaluationAutoscalingGate(dep store.DeploymentRecord) error {
	if dep.Autoscaling != nil && dep.Autoscaling.Enabled {
		return &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "autoscaling_disabled_for_evaluation",
			Message: "simulations require fixed replica counts; disable autoscaling on the target deployment before running an evaluation",
			Field:   "autoscaling",
			Hint:    "Disable autoscaling on the target deployment or deploy a fixed-replica evaluation deployment before running a simulation.",
		}
	}
	return nil
}

// ResolveTargetURL returns the validated override URL or the default Dynamo frontend Service URL.
func ResolveTargetURL(dep store.DeploymentRecord, override string) (string, error) {
	trimmed := strings.TrimSpace(override)
	if trimmed != "" {
		if strings.ContainsAny(trimmed, " \t\r\n") || strings.ContainsRune(trimmed, '\x00') {
			return "", errors.New("targetUrl must not contain whitespace or control characters")
		}
		u, err := url.Parse(trimmed)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return "", errors.New("targetUrl must be an absolute http:// or https:// URL with host")
		}
		return strings.TrimRight(u.String(), "/"), nil
	}
	ns := strings.TrimSpace(dep.Namespace)
	if ns == "" {
		return "", errors.New("deployment namespace is required to derive Dynamo frontend URL")
	}
	return fmt.Sprintf("http://dynamo-frontend.%s.svc.cluster.local:8000", ns), nil
}

// ParseAIPerfMetrics parses client-side metrics from either AIPerf 0.14.0 nested metric-block JSON
// or flat ClientMetrics JSON.
func ParseAIPerfMetrics(data []byte) (ClientMetrics, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return ClientMetrics{}, fmt.Errorf("parse metrics json: %w", err)
	}
	if len(raw) == 0 {
		return ClientMetrics{}, errors.New("empty metrics json")
	}

	// Check for flat ClientMetrics representation first.
	if _, hasFlat := raw["ttftAvgMs"]; hasFlat {
		var flat ClientMetrics
		if err := json.Unmarshal(data, &flat); err != nil {
			return ClientMetrics{}, fmt.Errorf("parse flat client metrics: %w", err)
		}
		return flat, nil
	}
	if _, hasFlat := raw["outputThroughputTokSec"]; hasFlat {
		var flat ClientMetrics
		if err := json.Unmarshal(data, &flat); err != nil {
			return ClientMetrics{}, fmt.Errorf("parse flat client metrics: %w", err)
		}
		return flat, nil
	}

	type aiperfMetricBlock struct {
		Unit string  `json:"unit"`
		Avg  float64 `json:"avg"`
		P95  float64 `json:"p95"`
		P99  float64 `json:"p99"`
	}
	parseBlock := func(keys ...string) (aiperfMetricBlock, bool) {
		for _, k := range keys {
			rawVal, ok := raw[k]
			if !ok || len(rawVal) == 0 {
				continue
			}
			var blk aiperfMetricBlock
			if err := json.Unmarshal(rawVal, &blk); err == nil {
				return blk, true
			}
			var scalar float64
			if err := json.Unmarshal(rawVal, &scalar); err == nil {
				return aiperfMetricBlock{Avg: scalar}, true
			}
		}
		return aiperfMetricBlock{}, false
	}

	var out ClientMetrics
	matched := false
	if blk, ok := parseBlock("time_to_first_token"); ok {
		matched = true
		out.TTFTAvgMs = normalizeMillis(blk.Avg, blk.Unit)
		out.TTFTP95Ms = normalizeMillis(blk.P95, blk.Unit)
		out.TTFTP99Ms = normalizeMillis(blk.P99, blk.Unit)
	}
	if blk, ok := parseBlock("time_per_output_token", "inter_token_latency"); ok {
		matched = true
		out.TPOTAvgMs = normalizeMillis(blk.Avg, blk.Unit)
		out.TPOTP95Ms = normalizeMillis(blk.P95, blk.Unit)
		out.TPOTP99Ms = normalizeMillis(blk.P99, blk.Unit)
	}
	if blk, ok := parseBlock("request_latency", "e2e_latency"); ok {
		matched = true
		out.E2EAvgMs = normalizeMillis(blk.Avg, blk.Unit)
		out.E2EP95Ms = normalizeMillis(blk.P95, blk.Unit)
		out.E2EP99Ms = normalizeMillis(blk.P99, blk.Unit)
	}
	if blk, ok := parseBlock("output_token_throughput"); ok {
		matched = true
		out.OutputThroughputTokSec = blk.Avg
	}
	if blk, ok := parseBlock("request_throughput"); ok {
		matched = true
		out.RequestRateRps = blk.Avg
	}
	if blk, ok := parseBlock("request_count", "completed_requests"); ok {
		matched = true
		out.CompletedRequests = int(blk.Avg + 0.5)
	}
	if blk, ok := parseBlock("error_request_count", "failed_requests"); ok {
		matched = true
		out.FailedRequests = int(blk.Avg + 0.5)
	}
	total := out.CompletedRequests + out.FailedRequests
	if total > 0 {
		out.ErrorRate = float64(out.FailedRequests) / float64(total)
	}
	if !matched {
		return ClientMetrics{}, errors.New("no recognized AIPerf metric fields in artifact")
	}
	return out, nil
}

func normalizeMillis(val float64, unit string) float64 {
	switch strings.ToLower(strings.TrimSpace(unit)) {
	case "s", "sec", "second", "seconds":
		return val * 1000.0
	case "us", "µs", "microsecond", "microseconds":
		return val / 1000.0
	case "ns", "nanosecond", "nanoseconds":
		return val / 1_000_000.0
	default:
		return val
	}
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/evaluation"
	"github.com/gpuvortex/gpuvortex/internal/simulation"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

const simulationUnavailableHint = "Configure GPUVORTEX_SIMULATION_MODE=stub or incluster with store and a reachable Kubernetes cluster."

func (s *Server) registerSimulationTools() {
	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileSimulation,
		Spec: ToolSpec{
			Name:        "trace_list",
			Description: "List built-in deterministic workload trace datasets supported by simulation_start.",
			InputSchema: map[string]any{
				"type":                 "object",
				"properties":           map[string]any{},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "List Simulation Traces",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleTraceList,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileSimulation,
		Spec: ToolSpec{
			Name:        "simulation_start",
			Description: "Start an evaluation simulation run against a fixed-replica Dynamo deployment. Rejects autoscaling-enabled deployments with autoscaling_disabled_for_evaluation.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"deployment_id":           map[string]any{"type": "string"},
					"deploymentId":            map[string]any{"type": "string"},
					"trace_id":                map[string]any{"type": "string"},
					"traceId":                 map[string]any{"type": "string"},
					"concurrency":             map[string]any{"type": "integer", "minimum": 1, "maximum": 1024},
					"request_count":           map[string]any{"type": "integer", "minimum": 1, "maximum": 100000},
					"requestCount":            map[string]any{"type": "integer", "minimum": 1, "maximum": 100000},
					"input_tokens":            map[string]any{"type": "integer", "minimum": 1},
					"inputTokens":             map[string]any{"type": "integer", "minimum": 1},
					"output_tokens":           map[string]any{"type": "integer", "minimum": 1},
					"outputTokens":            map[string]any{"type": "integer", "minimum": 1},
					"streaming":               map[string]any{"type": "boolean"},
					"target_url":              map[string]any{"type": "string"},
					"targetUrl":               map[string]any{"type": "string"},
					"startup_timeout_seconds": map[string]any{"type": "integer", "minimum": 5},
					"startupTimeoutSeconds":   map[string]any{"type": "integer", "minimum": 5},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Start Simulation",
				ReadOnlyHint:    false,
				DestructiveHint: false,
				IdempotentHint:  false,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleSimulationStart,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileSimulation,
		Spec: ToolSpec{
			Name:        "simulation_get",
			Description: "Get a compact simulation summary (run metadata, status, and whole-graph client metrics). Pass include with any of telemetry_live, telemetry_post, forensics to opt into expanded data.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"simulation_id":  map[string]any{"type": "string"},
					"simulationId":   map[string]any{"type": "string"},
					"id":             map[string]any{"type": "string"},
					"include":        map[string]any{"type": "array", "items": map[string]any{"type": "string", "enum": []string{"telemetry_live", "telemetry_post", "forensics"}}},
					"window_seconds": map[string]any{"type": "integer", "minimum": 30, "maximum": 3600},
					"windowSeconds":  map[string]any{"type": "integer", "minimum": 30, "maximum": 3600},
					"step_seconds":   map[string]any{"type": "integer", "minimum": 5, "maximum": 300},
					"stepSeconds":    map[string]any{"type": "integer", "minimum": 5, "maximum": 300},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Get Simulation",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleSimulationGet,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileSimulation,
		Spec: ToolSpec{
			Name:        "simulation_stop",
			Description: "Stop an active simulation run (idempotent if the run has already reached a terminal state).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"simulation_id": map[string]any{"type": "string"},
					"simulationId":  map[string]any{"type": "string"},
					"id":            map[string]any{"type": "string"},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Stop Simulation",
				ReadOnlyHint:    false,
				DestructiveHint: true,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleSimulationStop,
	})

	sloTargetsSchema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"avg_ttft_ms": map[string]any{"type": "number"},
			"avgTtftMs":   map[string]any{"type": "number"},
			"p95_ttft_ms": map[string]any{"type": "number"},
			"p95TtftMs":   map[string]any{"type": "number"},
			"p99_ttft_ms": map[string]any{"type": "number"},
			"p99TtftMs":   map[string]any{"type": "number"},
			"avg_tpot_ms": map[string]any{"type": "number"},
			"avgTpotMs":   map[string]any{"type": "number"},
			"p95_tpot_ms": map[string]any{"type": "number"},
			"p95TpotMs":   map[string]any{"type": "number"},
			"p99_tpot_ms": map[string]any{"type": "number"},
			"p99TpotMs":   map[string]any{"type": "number"},
			"avg_e2e_ms":  map[string]any{"type": "number"},
			"avgE2eMs":    map[string]any{"type": "number"},
			"p95_e2e_ms":  map[string]any{"type": "number"},
			"p95E2eMs":    map[string]any{"type": "number"},
			"p99_e2e_ms":  map[string]any{"type": "number"},
			"p99E2eMs":    map[string]any{"type": "number"},
		},
		"additionalProperties": false,
	}

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileSimulation,
		Spec: ToolSpec{
			Name:        "evaluation_compare",
			Description: "Compare 1 to 20 simulation runs at whole-graph scope with optional baseline selection and latency SLO knee evaluation.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"simulation_ids": map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "minItems": 1, "maxItems": 20},
					"simulationIds":  map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "minItems": 1, "maxItems": 20},
					"baseline_id":    map[string]any{"type": "string"},
					"baselineId":     map[string]any{"type": "string"},
					"slo_targets":    sloTargetsSchema,
					"sloTargets":     sloTargetsSchema,
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Compare Evaluation Runs",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleEvaluationCompare,
	})
}

func (s *Server) handleTraceList(_ context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct{}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	items := simulation.ListTraces()
	return ToolResultJSON(map[string]any{
		"items": items,
		"count": len(items),
	}), nil
}

func (s *Server) handleSimulationStart(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		DeploymentIDSnake   string `json:"deployment_id"`
		DeploymentIDCamel   string `json:"deploymentId"`
		TraceIDSnake        string `json:"trace_id"`
		TraceIDCamel        string `json:"traceId"`
		Concurrency         int    `json:"concurrency"`
		RequestCountSnake   int    `json:"request_count"`
		RequestCountCamel   int    `json:"requestCount"`
		InputTokensSnake    int    `json:"input_tokens"`
		InputTokensCamel    int    `json:"inputTokens"`
		OutputTokensSnake   int    `json:"output_tokens"`
		OutputTokensCamel   int    `json:"outputTokens"`
		Streaming           *bool  `json:"streaming"`
		TargetURLSnake      string `json:"target_url"`
		TargetURLCamel      string `json:"targetUrl"`
		StartupTimeoutSnake int    `json:"startup_timeout_seconds"`
		StartupTimeoutCamel int    `json:"startupTimeoutSeconds"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.simulation == nil {
		return ToolErrorResultWithField("unavailable", "simulation service is not configured", "runner", simulationUnavailableHint), nil
	}
	reqCount := args.RequestCountSnake
	if reqCount == 0 {
		reqCount = args.RequestCountCamel
	}
	inTok := args.InputTokensSnake
	if inTok == 0 {
		inTok = args.InputTokensCamel
	}
	outTok := args.OutputTokensSnake
	if outTok == 0 {
		outTok = args.OutputTokensCamel
	}
	startupSec := args.StartupTimeoutSnake
	if startupSec == 0 {
		startupSec = args.StartupTimeoutCamel
	}

	run, err := s.simulation.StartSimulation(ctx, simulation.CreateSimulationRequest{
		DeploymentID:          firstNonEmpty(args.DeploymentIDSnake, args.DeploymentIDCamel),
		TraceID:               firstNonEmpty(args.TraceIDSnake, args.TraceIDCamel),
		Concurrency:           args.Concurrency,
		RequestCount:          reqCount,
		InputTokens:           inTok,
		OutputTokens:          outTok,
		Streaming:             args.Streaming,
		TargetURL:             firstNonEmpty(args.TargetURLSnake, args.TargetURLCamel),
		StartupTimeoutSeconds: startupSec,
	})
	if err != nil {
		return mapSimulationError(err), nil
	}
	return ToolResultJSON(compactSimulationView(run)), nil
}

func (s *Server) handleSimulationGet(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		SimulationIDSnake string   `json:"simulation_id"`
		SimulationIDCamel string   `json:"simulationId"`
		ID                string   `json:"id"`
		Include           []string `json:"include"`
		WindowSnake       int      `json:"window_seconds"`
		WindowCamel       int      `json:"windowSeconds"`
		StepSnake         int      `json:"step_seconds"`
		StepCamel         int      `json:"stepSeconds"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.simulation == nil {
		return ToolErrorResultWithField("unavailable", "simulation service is not configured", "runner", simulationUnavailableHint), nil
	}

	wantLive := false
	wantPost := false
	wantForensics := false
	for _, rawInc := range args.Include {
		inc := strings.ToLower(strings.TrimSpace(rawInc))
		switch inc {
		case "telemetry_live":
			wantLive = true
		case "telemetry_post":
			wantPost = true
		case "forensics":
			wantForensics = true
		default:
			return ToolErrorResultWithField("invalid_argument", fmt.Sprintf("unsupported include value %q", rawInc), "include", "Allowed include values are: telemetry_live, telemetry_post, forensics."), nil
		}
	}

	simID := firstNonEmpty(args.SimulationIDSnake, args.SimulationIDCamel, args.ID)
	run, err := s.simulation.GetSimulation(ctx, simID)
	if err != nil {
		return mapSimulationError(err), nil
	}

	out := compactSimulationView(run)

	windowSec := args.WindowSnake
	if windowSec == 0 {
		windowSec = args.WindowCamel
	}
	stepSec := args.StepSnake
	if stepSec == 0 {
		stepSec = args.StepCamel
	}

	if wantLive {
		live, err := s.simulation.GetLiveTelemetry(ctx, run.ID, windowSec, stepSec)
		if err != nil {
			return mapSimulationError(err), nil
		}
		out["telemetry_live"] = sanitizeTelemetryView(live)
	}

	if wantPost && wantForensics {
		post, forensics, err := s.simulation.GetPostTelemetryAndForensics(ctx, run.ID, stepSec)
		if err != nil {
			return mapSimulationError(err), nil
		}
		out["telemetry_post"] = sanitizeTelemetryView(post)
		out["forensics"] = sanitizeForensicsView(forensics)
	} else if wantPost {
		post, err := s.simulation.GetPostTelemetry(ctx, run.ID, stepSec)
		if err != nil {
			return mapSimulationError(err), nil
		}
		out["telemetry_post"] = sanitizeTelemetryView(post)
	} else if wantForensics {
		forensics, err := s.simulation.GetForensics(ctx, run.ID)
		if err != nil {
			return mapSimulationError(err), nil
		}
		out["forensics"] = sanitizeForensicsView(forensics)
	}

	return ToolResultJSON(out), nil
}

func (s *Server) handleSimulationStop(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		SimulationIDSnake string `json:"simulation_id"`
		SimulationIDCamel string `json:"simulationId"`
		ID                string `json:"id"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.simulation == nil {
		return ToolErrorResultWithField("unavailable", "simulation service is not configured", "runner", simulationUnavailableHint), nil
	}
	simID := firstNonEmpty(args.SimulationIDSnake, args.SimulationIDCamel, args.ID)
	run, err := s.simulation.StopSimulation(ctx, simID)
	if err != nil {
		return mapSimulationError(err), nil
	}
	return ToolResultJSON(compactSimulationView(run)), nil
}

type sloTargetsArg struct {
	AvgTTFTSnake *float64 `json:"avg_ttft_ms"`
	AvgTTFTCamel *float64 `json:"avgTtftMs"`
	P95TTFTSnake *float64 `json:"p95_ttft_ms"`
	P95TTFTCamel *float64 `json:"p95TtftMs"`
	P99TTFTSnake *float64 `json:"p99_ttft_ms"`
	P99TTFTCamel *float64 `json:"p99TtftMs"`
	AvgTPOTSnake *float64 `json:"avg_tpot_ms"`
	AvgTPOTCamel *float64 `json:"avgTpotMs"`
	P95TPOTSnake *float64 `json:"p95_tpot_ms"`
	P95TPOTCamel *float64 `json:"p95TpotMs"`
	P99TPOTSnake *float64 `json:"p99_tpot_ms"`
	P99TPOTCamel *float64 `json:"p99TpotMs"`
	AvgE2ESnake  *float64 `json:"avg_e2e_ms"`
	AvgE2ECamel  *float64 `json:"avgE2eMs"`
	P95E2ESnake  *float64 `json:"p95_e2e_ms"`
	P95E2ECamel  *float64 `json:"p95E2eMs"`
	P99E2ESnake  *float64 `json:"p99_e2e_ms"`
	P99E2ECamel  *float64 `json:"p99E2eMs"`
}

func (a *sloTargetsArg) toSLOTargets() *evaluation.SLOTargets {
	if a == nil {
		return nil
	}
	pick := func(snake, camel *float64) *float64 {
		if snake != nil {
			return snake
		}
		return camel
	}
	return &evaluation.SLOTargets{
		AvgTTFTMs: pick(a.AvgTTFTSnake, a.AvgTTFTCamel),
		P95TTFTMs: pick(a.P95TTFTSnake, a.P95TTFTCamel),
		P99TTFTMs: pick(a.P99TTFTSnake, a.P99TTFTCamel),
		AvgTPOTMs: pick(a.AvgTPOTSnake, a.AvgTPOTCamel),
		P95TPOTMs: pick(a.P95TPOTSnake, a.P95TPOTCamel),
		P99TPOTMs: pick(a.P99TPOTSnake, a.P99TPOTCamel),
		AvgE2EMs:  pick(a.AvgE2ESnake, a.AvgE2ECamel),
		P95E2EMs:  pick(a.P95E2ESnake, a.P95E2ECamel),
		P99E2EMs:  pick(a.P99E2ESnake, a.P99E2ECamel),
	}
}

func (s *Server) handleEvaluationCompare(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		SimulationIDsSnake []string       `json:"simulation_ids"`
		SimulationIDsCamel []string       `json:"simulationIds"`
		BaselineIDSnake    string         `json:"baseline_id"`
		BaselineIDCamel    string         `json:"baselineId"`
		SLOTargetsSnake    *sloTargetsArg `json:"slo_targets"`
		SLOTargetsCamel    *sloTargetsArg `json:"sloTargets"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.evaluation == nil {
		return ToolErrorResultWithField("unavailable", "evaluation service is not configured", "evaluation", "Start GPUVortex with store configured."), nil
	}
	ids := args.SimulationIDsSnake
	if len(ids) == 0 {
		ids = args.SimulationIDsCamel
	}
	targets := args.SLOTargetsSnake
	if targets == nil {
		targets = args.SLOTargetsCamel
	}
	resp, err := s.evaluation.CompareSimulations(ctx, evaluation.CompareRequest{
		SimulationIDs: ids,
		BaselineID:    firstNonEmpty(args.BaselineIDSnake, args.BaselineIDCamel),
		SLOTargets:    targets.toSLOTargets(),
	})
	if err != nil {
		return mapEvaluationError(err), nil
	}
	return ToolResultJSON(resp), nil
}

func compactSimulationView(run store.SimulationRun) map[string]any {
	artifacts := run.Artifacts
	if artifacts == nil {
		artifacts = []string{}
	}
	out := map[string]any{
		"id":              run.ID,
		"deploymentId":    run.DeploymentID,
		"clusterId":       run.ClusterID,
		"namespace":       run.Namespace,
		"status":          run.Status,
		"config":          run.Config,
		"artifacts":       artifacts,
		"createdAt":       run.CreatedAt.UTC().Format(time.RFC3339Nano),
		"scope":           "graph",
		"nonAdditiveNote": simulation.NonAdditivePercentilesNote,
	}
	if run.ClientMetrics != nil {
		out["clientMetrics"] = run.ClientMetrics
	}
	if run.RunnerPodName != "" {
		out["runnerPodName"] = run.RunnerPodName
	}
	if run.FailureDetail != "" {
		out["failureDetail"] = WrapUntrustedText("simulation:failure-detail", run.FailureDetail)
	}
	if run.StartedAt != "" {
		out["startedAt"] = run.StartedAt
	}
	if run.FinishedAt != "" {
		out["finishedAt"] = run.FinishedAt
	}
	return out
}

func sanitizeTelemetryView(resp simulation.SimulationTelemetryResponse) map[string]any {
	out := map[string]any{
		"simulationId":       resp.SimulationID,
		"deploymentId":       resp.DeploymentID,
		"status":             resp.Status,
		"windowStart":        resp.WindowStart,
		"windowEnd":          resp.WindowEnd,
		"clockSkewSeconds":   resp.ClockSkewSeconds,
		"graphScope":         resp.GraphScope,
		"roles":              resp.Roles,
		"hardwareAllocation": resp.HardwareAllocation,
	}
	if resp.ClockSkewWarning != "" {
		out["clockSkewWarning"] = WrapUntrustedText("simulation:telemetry-warning", resp.ClockSkewWarning)
	}
	if len(resp.Warnings) > 0 {
		wrapped := make([]map[string]any, 0, len(resp.Warnings))
		for _, w := range resp.Warnings {
			wrapped = append(wrapped, WrapUntrustedText("simulation:telemetry-warning", w))
		}
		out["warnings"] = wrapped
	}
	return out
}

func sanitizeForensicsView(report simulation.ForensicsReport) map[string]any {
	out := map[string]any{
		"simulationId":        report.SimulationID,
		"deploymentId":        report.DeploymentID,
		"generatedAt":         report.GeneratedAt,
		"scope":               report.Scope,
		"latencyBreakdown":    report.LatencyBreakdown,
		"podSkewRatio":        report.PodSkewRatio,
		"kvTransferSaturated": report.KVTransferSaturated,
		"findings":            report.Findings,
	}
	if report.PrimaryBottleneck != nil {
		out["primaryBottleneck"] = report.PrimaryBottleneck
	}
	if len(report.Warnings) > 0 {
		wrapped := make([]map[string]any, 0, len(report.Warnings))
		for _, w := range report.Warnings {
			wrapped = append(wrapped, WrapUntrustedText("simulation:forensics-warning", w))
		}
		out["warnings"] = wrapped
	}
	return out
}

func mapSimulationError(err error) CallToolResult {
	if errors.Is(err, simulation.ErrRunnerUnavailable) {
		return ToolErrorResultWithField("unavailable", err.Error(), "runner", simulationUnavailableHint)
	}
	var simErr *simulation.APIError
	if errors.As(err, &simErr) {
		return ToolErrorResultPayload(ToolErrorPayload{
			Code:    simErr.Code,
			Message: simErr.Message,
			Field:   simErr.Field,
			Hint:    simErr.Hint,
		})
	}
	return ToolErrorResult("invalid_simulation", err.Error(), "Review simulation arguments and retry.")
}

func mapEvaluationError(err error) CallToolResult {
	var evalErr *evaluation.APIError
	if errors.As(err, &evalErr) {
		return ToolErrorResultPayload(ToolErrorPayload{
			Code:    evalErr.Code,
			Message: evalErr.Message,
			Field:   evalErr.Field,
			Hint:    evalErr.Hint,
		})
	}
	return ToolErrorResult("invalid_compare_request", err.Error(), "Review comparison arguments and retry.")
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
)

// HandlerOptions configures simulation HTTP handler defaults.
type HandlerOptions struct {
	DefaultStartupTimeoutSeconds int
	DataDir                      string
	PrometheusURL                string
	SimulationMode               string
	ClockSkewThresholdSeconds    float64
	NowFunc                      func() time.Time
}

// Handler serves trace registry and simulation orchestration endpoints.
type Handler struct {
	store                 store.Store
	k8s                   k8s.ClusterClient
	runner                Runner
	promClient            *telemetry.PrometheusClient
	simulationMode        string
	clockSkewThreshold    float64
	nowFn                 func() time.Time
	defaultStartupTimeout int
	dataDir               string
}

// NewHandler creates a simulation Handler.
func NewHandler(st store.Store, client k8s.ClusterClient, runner Runner, opts HandlerOptions) *Handler {
	timeoutSec := opts.DefaultStartupTimeoutSeconds
	if timeoutSec < config.MinSimulationStartupTimeoutSeconds {
		timeoutSec = config.DefaultSimulationStartupTimeoutSeconds
	}
	dataDir := strings.TrimSpace(opts.DataDir)
	if dataDir == "" {
		dataDir = config.DefaultSimulationDataDir
	}
	if runner == nil {
		runner = NewStubRunner(st)
	}
	var promClient *telemetry.PrometheusClient
	if promURL := strings.TrimSpace(opts.PrometheusURL); promURL != "" {
		promClient = telemetry.NewPrometheusClient(promURL, 5*time.Second)
	}
	simMode := strings.ToLower(strings.TrimSpace(opts.SimulationMode))
	if simMode == "" {
		simMode = config.SimulationModeStub
	}
	threshold := opts.ClockSkewThresholdSeconds
	if threshold <= 0 {
		threshold = telemetry.DefaultClockSkewThresholdSeconds
	}
	nowFn := opts.NowFunc
	if nowFn == nil {
		nowFn = time.Now
	}
	return &Handler{
		store:                 st,
		k8s:                   client,
		runner:                runner,
		promClient:            promClient,
		simulationMode:        simMode,
		clockSkewThreshold:    threshold,
		nowFn:                 nowFn,
		defaultStartupTimeout: timeoutSec,
		dataDir:               dataDir,
	}
}

// ListTraces handles GET /api/v1/traces.
func (h *Handler) ListTraces(w http.ResponseWriter, _ *http.Request) {
	httpx.WriteJSON(w, http.StatusOK, map[string]any{
		"items": ListTraces(),
	})
}

// Create handles POST /api/v1/simulations.
func (h *Handler) Create(w http.ResponseWriter, r *http.Request) {
	var req CreateSimulationRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	run, err := h.StartSimulation(r.Context(), req)
	if err != nil {
		writeSimError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, run)
}

// StartSimulation validates inputs, enforces the evaluation autoscaling gate, persists the run, and starts the runner.
func (h *Handler) StartSimulation(ctx context.Context, req CreateSimulationRequest) (SimulationRunRecord, error) {
	if h.store == nil {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusServiceUnavailable,
			Code:    "unavailable",
			Message: "simulation store is not configured",
			Field:   "runner",
			Hint:    "Start GPUVortex with store configured.",
		}
	}
	depID := strings.TrimSpace(req.DeploymentID)
	if depID == "" {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_simulation",
			Message: "deploymentId is required",
			Field:   "deployment_id",
			Hint:    "Pass a deployment ID returned by deployment_list or deployment_create.",
		}
	}
	traceID := strings.TrimSpace(req.TraceID)
	if traceID == "" {
		traceID = builtinTraces[0].ID
	}
	trace, ok := GetTrace(traceID)
	if !ok {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "unknown_trace",
			Message: "unknown traceId " + traceID,
			Field:   "trace_id",
			Hint:    "Call trace_list to inspect valid built-in trace IDs.",
		}
	}

	dep, exists, err := h.store.GetDeployment(ctx, depID)
	if err != nil {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: redact.Sanitize(err.Error()),
		}
	}
	if !exists {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "deployment_not_found",
			Message: "target deployment not found",
			Field:   "deployment_id",
			Hint:    "Call deployment_list to verify the deployment ID.",
		}
	}

	if err := ValidateEvaluationAutoscalingGate(dep); err != nil {
		return SimulationRunRecord{}, err
	}

	cls, clsExists, err := h.store.GetCluster(ctx, dep.ClusterID)
	if err != nil {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: redact.Sanitize(err.Error()),
		}
	}
	if !clsExists {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "cluster_not_found",
			Message: "deployment target cluster not found",
			Field:   "deployment_id",
			Hint:    "Verify the deployment references an existing registered cluster.",
		}
	}

	targetURL, err := ResolveTargetURL(dep, req.TargetURL)
	if err != nil {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_target_url",
			Message: err.Error(),
			Field:   "target_url",
			Hint:    "Omit target_url for the default Dynamo frontend URL or pass an absolute http:// or https:// URL.",
		}
	}

	concurrency := req.Concurrency
	if concurrency == 0 {
		concurrency = trace.DefaultConcurrency
	}
	if concurrency < 1 || concurrency > 1024 {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_simulation",
			Message: "concurrency must be between 1 and 1024",
			Field:   "concurrency",
			Hint:    "Omit concurrency for the trace default or pass an integer between 1 and 1024.",
		}
	}

	requestCount := req.RequestCount
	if requestCount == 0 {
		requestCount = trace.DefaultRequestCount
	}
	if requestCount < 1 || requestCount > 100000 {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_simulation",
			Message: "requestCount must be between 1 and 100000",
			Field:   "request_count",
			Hint:    "Omit request_count for the trace default or pass an integer between 1 and 100000.",
		}
	}

	inputTokens := req.InputTokens
	if inputTokens == 0 {
		inputTokens = trace.InputTokensMean
	}
	if inputTokens < 1 {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_simulation",
			Message: "inputTokens must be >= 1",
			Field:   "input_tokens",
			Hint:    "Omit input_tokens for the trace mean or pass a positive integer.",
		}
	}

	outputTokens := req.OutputTokens
	if outputTokens == 0 {
		outputTokens = trace.OutputTokensMean
	}
	if outputTokens < 1 {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_simulation",
			Message: "outputTokens must be >= 1",
			Field:   "output_tokens",
			Hint:    "Omit output_tokens for the trace mean or pass a positive integer.",
		}
	}

	streaming := trace.StreamingRecommended
	if req.Streaming != nil {
		streaming = *req.Streaming
	}

	startupTimeoutSec := req.StartupTimeoutSeconds
	if startupTimeoutSec == 0 {
		startupTimeoutSec = h.defaultStartupTimeout
	}
	if startupTimeoutSec < config.MinSimulationStartupTimeoutSeconds {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_simulation",
			Message: "startupTimeoutSeconds must be >= 5",
			Field:   "startup_timeout_seconds",
			Hint:    "Omit startup_timeout_seconds for the default or pass an integer >= 5.",
		}
	}

	now := time.Now().UTC()
	run := SimulationRunRecord{
		ID:           newID("sim"),
		DeploymentID: dep.ID,
		ClusterID:    dep.ClusterID,
		Namespace:    dep.Namespace,
		Status:       StatusPending,
		Config: SimulationConfig{
			DeploymentID:          dep.ID,
			TraceID:               trace.ID,
			Concurrency:           concurrency,
			RequestCount:          requestCount,
			InputTokens:           inputTokens,
			OutputTokens:          outputTokens,
			Streaming:             streaming,
			TargetURL:             targetURL,
			StartupTimeoutSeconds: startupTimeoutSec,
		},
		Artifacts: []string{},
		CreatedAt: now,
	}

	if err := h.store.CreateSimulationRun(ctx, run); err != nil {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: redact.Sanitize(err.Error()),
		}
	}

	err = h.runner.Start(ctx, RunRequest{
		Run:            run,
		Cluster:        cls,
		Deployment:     dep,
		Trace:          trace,
		StartupTimeout: time.Duration(startupTimeoutSec) * time.Second,
		DataDir:        h.dataDir,
	})
	if err != nil {
		sanitized := redact.Sanitize(err.Error())
		run.Status = StatusFailed
		run.FailureDetail = sanitized
		run.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
		_, _ = h.store.UpdateSimulationRun(ctx, run)
		if errors.Is(err, ErrRunnerUnavailable) {
			return SimulationRunRecord{}, &APIError{
				Status:  http.StatusServiceUnavailable,
				Code:    "unavailable",
				Message: sanitized,
				Field:   "runner",
				Hint:    "Configure GPUVORTEX_SIMULATION_MODE=stub or incluster with a reachable Kubernetes cluster.",
			}
		}
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "simulation_start_failed",
			Message: sanitized,
			Field:   "runner",
			Hint:    "Inspect cluster connectivity and runner configuration, then retry.",
		}
	}

	return run, nil
}

// List handles GET /api/v1/simulations.
func (h *Handler) List(w http.ResponseWriter, r *http.Request) {
	items, err := h.store.ListSimulationRuns(r.Context())
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	depFilter := strings.TrimSpace(r.URL.Query().Get("deploymentId"))
	if depFilter != "" {
		filtered := make([]SimulationRunRecord, 0, len(items))
		for _, item := range items {
			if item.DeploymentID == depFilter {
				filtered = append(filtered, item)
			}
		}
		items = filtered
	}
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

// Get handles GET /api/v1/simulations/{id}.
func (h *Handler) Get(w http.ResponseWriter, r *http.Request) {
	run, err := h.GetSimulation(r.Context(), r.PathValue("id"))
	if err != nil {
		writeSimError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, run)
}

// GetSimulation fetches a simulation run by ID.
func (h *Handler) GetSimulation(ctx context.Context, id string) (SimulationRunRecord, error) {
	cleanID := strings.TrimSpace(id)
	if cleanID == "" {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_simulation",
			Message: "simulation_id is required",
			Field:   "simulation_id",
			Hint:    "Pass a simulation run ID returned by simulation_start.",
		}
	}
	if h.store == nil {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusServiceUnavailable,
			Code:    "unavailable",
			Message: "simulation store is not configured",
			Field:   "runner",
			Hint:    "Start GPUVortex with store configured.",
		}
	}
	run, ok, err := h.store.GetSimulationRun(ctx, cleanID)
	if err != nil {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: redact.Sanitize(err.Error()),
		}
	}
	if !ok {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "simulation_not_found",
			Message: "simulation run not found",
			Field:   "simulation_id",
			Hint:    "Verify the simulation ID and retry.",
		}
	}
	return run, nil
}

// Stop handles POST /api/v1/simulations/{id}/stop.
func (h *Handler) Stop(w http.ResponseWriter, r *http.Request) {
	updated, err := h.StopSimulation(r.Context(), r.PathValue("id"))
	if err != nil {
		writeSimError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, updated)
}

// StopSimulation cancels an active simulation run and returns the updated record.
// Stopping an already-terminal run is idempotent and returns the existing record.
func (h *Handler) StopSimulation(ctx context.Context, id string) (SimulationRunRecord, error) {
	run, err := h.GetSimulation(ctx, id)
	if err != nil {
		return SimulationRunRecord{}, err
	}
	if isTerminalStatus(run.Status) {
		return run, nil
	}

	stopCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	if stopErr := h.runner.Stop(stopCtx, run.ID); stopErr != nil && errors.Is(stopErr, ErrRunnerUnavailable) {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusServiceUnavailable,
			Code:    "unavailable",
			Message: redact.Sanitize(stopErr.Error()),
			Field:   "runner",
			Hint:    "Configure GPUVORTEX_SIMULATION_MODE=stub or incluster with a reachable Kubernetes cluster.",
		}
	}

	updated, ok, err := h.store.GetSimulationRun(ctx, run.ID)
	if err != nil {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: redact.Sanitize(err.Error()),
		}
	}
	if !ok {
		return SimulationRunRecord{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "simulation_not_found",
			Message: "simulation run not found",
			Field:   "simulation_id",
			Hint:    "Verify the simulation ID and retry.",
		}
	}
	if !isTerminalStatus(updated.Status) {
		// Handle orphaned in-cluster Pod left behind across a control-plane restart.
		if updated.RunnerPodName != "" && updated.Namespace != "" && h.k8s != nil {
			if cls, found, _ := h.store.GetCluster(ctx, updated.ClusterID); found {
				cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 15*time.Second)
				_ = h.k8s.DeletePod(cleanupCtx, cls.Kubeconfig, updated.Namespace, updated.RunnerPodName)
				cleanupCancel()
			}
		}
		updated.Status = StatusStopped
		updated.FailureDetail = "simulation stopped by operator"
		updated.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
		_, _ = h.store.UpdateSimulationRun(ctx, updated)
	}
	return updated, nil
}

// Delete handles DELETE /api/v1/simulations/{id}.
func (h *Handler) Delete(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	run, ok, err := h.store.GetSimulationRun(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "simulation_not_found", "simulation run not found")
		return
	}
	if !isTerminalStatus(run.Status) {
		stopCtx, cancel := context.WithTimeout(r.Context(), 15*time.Second)
		_ = h.runner.Stop(stopCtx, id)
		cancel()
		if run.RunnerPodName != "" && run.Namespace != "" && h.k8s != nil {
			if cls, found, _ := h.store.GetCluster(r.Context(), run.ClusterID); found {
				cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 15*time.Second)
				_ = h.k8s.DeletePod(cleanupCtx, cls.Kubeconfig, run.Namespace, run.RunnerPodName)
				cleanupCancel()
			}
		}
	}
	deleted, err := h.store.DeleteSimulationRun(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !deleted {
		httpx.WriteError(w, http.StatusNotFound, "simulation_not_found", "simulation run not found")
		return
	}
	if dir, err := safeRunArtifactDir(h.dataDir, id); err == nil {
		_ = os.RemoveAll(dir)
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

// TelemetryLive handles GET /api/v1/simulations/{id}/telemetry/live.
func (h *Handler) TelemetryLive(w http.ResponseWriter, r *http.Request) {
	windowSec, err := parseOptionalPositiveIntQuery(r, "windowSeconds", 30, 3600)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_telemetry_query", err.Error())
		return
	}
	stepSec, err := parseOptionalPositiveIntQuery(r, "stepSeconds", 5, 300)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_telemetry_query", err.Error())
		return
	}

	resp, err := h.GetLiveTelemetry(r.Context(), r.PathValue("id"), windowSec, stepSec)
	if err != nil {
		writeSimError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

// GetLiveTelemetry collects recent Dynamo, engine, and DCGM telemetry for a simulation run.
func (h *Handler) GetLiveTelemetry(ctx context.Context, id string, windowSec, stepSec int) (SimulationTelemetryResponse, error) {
	if err := validateOptionalPositiveInt("windowSeconds", windowSec, 30, 3600); err != nil {
		return SimulationTelemetryResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_telemetry_query",
			Message: err.Error(),
			Field:   "window_seconds",
			Hint:    "Omit window_seconds for the default (300) or pass an integer between 30 and 3600.",
		}
	}
	if err := validateOptionalPositiveInt("stepSeconds", stepSec, 5, 300); err != nil {
		return SimulationTelemetryResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_telemetry_query",
			Message: err.Error(),
			Field:   "step_seconds",
			Hint:    "Omit step_seconds for automatic sizing or pass an integer between 5 and 300.",
		}
	}
	run, dep, cls, initWarnings, err := h.loadTelemetryContextByID(ctx, id)
	if err != nil {
		return SimulationTelemetryResponse{}, err
	}
	return CollectLiveTelemetry(ctx, run, dep, cls, h.k8s, h.promClient, TelemetryCollectorOptions{
		Window:                    time.Duration(windowSec) * time.Second,
		Step:                      time.Duration(stepSec) * time.Second,
		SimulationMode:            h.simulationMode,
		ClockSkewThresholdSeconds: h.clockSkewThreshold,
		NowFunc:                   h.nowFn,
		InitialWarnings:           initWarnings,
	}), nil
}

// TelemetryPost handles GET /api/v1/simulations/{id}/telemetry/post.
func (h *Handler) TelemetryPost(w http.ResponseWriter, r *http.Request) {
	stepSec, err := parseOptionalPositiveIntQuery(r, "stepSeconds", 5, 300)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_telemetry_query", err.Error())
		return
	}

	resp, err := h.GetPostTelemetry(r.Context(), r.PathValue("id"), stepSec)
	if err != nil {
		writeSimError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

// GetPostTelemetry aggregates full-run telemetry across the simulation execution interval.
func (h *Handler) GetPostTelemetry(ctx context.Context, id string, stepSec int) (SimulationTelemetryResponse, error) {
	if err := validateOptionalPositiveInt("stepSeconds", stepSec, 5, 300); err != nil {
		return SimulationTelemetryResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_telemetry_query",
			Message: err.Error(),
			Field:   "step_seconds",
			Hint:    "Omit step_seconds for automatic sizing or pass an integer between 5 and 300.",
		}
	}
	run, dep, cls, initWarnings, err := h.loadTelemetryContextByID(ctx, id)
	if err != nil {
		return SimulationTelemetryResponse{}, err
	}
	return CollectPostRunTelemetry(ctx, run, dep, cls, h.k8s, h.promClient, TelemetryCollectorOptions{
		Step:                      time.Duration(stepSec) * time.Second,
		SimulationMode:            h.simulationMode,
		ClockSkewThresholdSeconds: h.clockSkewThreshold,
		NowFunc:                   h.nowFn,
		InitialWarnings:           initWarnings,
	}), nil
}

func (h *Handler) loadTelemetryContext(w http.ResponseWriter, r *http.Request) (SimulationRunRecord, store.DeploymentRecord, store.ClusterRecord, []string, bool) {
	run, dep, cls, warnings, err := h.loadTelemetryContextByID(r.Context(), r.PathValue("id"))
	if err != nil {
		writeSimError(w, err)
		return SimulationRunRecord{}, store.DeploymentRecord{}, store.ClusterRecord{}, nil, false
	}
	return run, dep, cls, warnings, true
}

func (h *Handler) loadTelemetryContextByID(ctx context.Context, id string) (SimulationRunRecord, store.DeploymentRecord, store.ClusterRecord, []string, error) {
	run, err := h.GetSimulation(ctx, id)
	if err != nil {
		return SimulationRunRecord{}, store.DeploymentRecord{}, store.ClusterRecord{}, nil, err
	}

	warnings := make([]string, 0)
	dep, depFound, err := h.store.GetDeployment(ctx, run.DeploymentID)
	if err != nil {
		return SimulationRunRecord{}, store.DeploymentRecord{}, store.ClusterRecord{}, nil, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: redact.Sanitize(err.Error()),
		}
	}
	if !depFound {
		dep = store.DeploymentRecord{
			ID:        run.DeploymentID,
			ClusterID: run.ClusterID,
			Namespace: run.Namespace,
		}
		warnings = append(warnings, "target deployment record not found; telemetry scoped by simulation metadata")
	}

	cls, clsFound, err := h.store.GetCluster(ctx, run.ClusterID)
	if err != nil {
		return SimulationRunRecord{}, store.DeploymentRecord{}, store.ClusterRecord{}, nil, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: redact.Sanitize(err.Error()),
		}
	}
	if !clsFound {
		cls = store.ClusterRecord{ID: run.ClusterID}
		warnings = append(warnings, "target cluster record not found; Kubernetes hardware discovery skipped")
	}
	return run, dep, cls, warnings, nil
}

func parseOptionalPositiveIntQuery(r *http.Request, name string, minVal, maxVal int) (int, error) {
	raw := strings.TrimSpace(r.URL.Query().Get(name))
	if raw == "" {
		return 0, nil
	}
	v, err := strconv.Atoi(raw)
	if err != nil || v < minVal || v > maxVal {
		return 0, errors.New(name + " must be an integer between " + strconv.Itoa(minVal) + " and " + strconv.Itoa(maxVal))
	}
	return v, nil
}

func validateOptionalPositiveInt(name string, v, minVal, maxVal int) error {
	if v == 0 {
		return nil
	}
	if v < minVal || v > maxVal {
		return errors.New(name + " must be an integer between " + strconv.Itoa(minVal) + " and " + strconv.Itoa(maxVal))
	}
	return nil
}

func writeSimError(w http.ResponseWriter, err error) {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		httpx.WriteError(w, apiErr.Status, apiErr.Code, redact.Sanitize(apiErr.Message))
		return
	}
	httpx.WriteError(w, http.StatusBadRequest, "invalid_simulation", redact.Sanitize(err.Error()))
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

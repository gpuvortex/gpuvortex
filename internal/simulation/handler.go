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
	depID := strings.TrimSpace(req.DeploymentID)
	if depID == "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_simulation", "deploymentId is required")
		return
	}
	traceID := strings.TrimSpace(req.TraceID)
	if traceID == "" {
		traceID = builtinTraces[0].ID
	}
	trace, ok := GetTrace(traceID)
	if !ok {
		httpx.WriteError(w, http.StatusBadRequest, "unknown_trace", "unknown traceId "+traceID)
		return
	}

	dep, exists, err := h.store.GetDeployment(r.Context(), depID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !exists {
		httpx.WriteError(w, http.StatusNotFound, "deployment_not_found", "target deployment not found")
		return
	}

	if err := ValidateEvaluationAutoscalingGate(dep); err != nil {
		writeSimError(w, err)
		return
	}

	cls, clsExists, err := h.store.GetCluster(r.Context(), dep.ClusterID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !clsExists {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "deployment target cluster not found")
		return
	}

	targetURL, err := ResolveTargetURL(dep, req.TargetURL)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_target_url", err.Error())
		return
	}

	concurrency := req.Concurrency
	if concurrency == 0 {
		concurrency = trace.DefaultConcurrency
	}
	if concurrency < 1 || concurrency > 1024 {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_simulation", "concurrency must be between 1 and 1024")
		return
	}

	requestCount := req.RequestCount
	if requestCount == 0 {
		requestCount = trace.DefaultRequestCount
	}
	if requestCount < 1 || requestCount > 100000 {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_simulation", "requestCount must be between 1 and 100000")
		return
	}

	inputTokens := req.InputTokens
	if inputTokens == 0 {
		inputTokens = trace.InputTokensMean
	}
	if inputTokens < 1 {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_simulation", "inputTokens must be >= 1")
		return
	}

	outputTokens := req.OutputTokens
	if outputTokens == 0 {
		outputTokens = trace.OutputTokensMean
	}
	if outputTokens < 1 {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_simulation", "outputTokens must be >= 1")
		return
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
		httpx.WriteError(w, http.StatusBadRequest, "invalid_simulation", "startupTimeoutSeconds must be >= 5")
		return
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

	if err := h.store.CreateSimulationRun(r.Context(), run); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}

	err = h.runner.Start(r.Context(), RunRequest{
		Run:            run,
		Cluster:        cls,
		Deployment:     dep,
		Trace:          trace,
		StartupTimeout: time.Duration(startupTimeoutSec) * time.Second,
		DataDir:        h.dataDir,
	})
	if err != nil {
		run.Status = StatusFailed
		run.FailureDetail = err.Error()
		run.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
		_, _ = h.store.UpdateSimulationRun(r.Context(), run)
		httpx.WriteError(w, http.StatusBadGateway, "simulation_start_failed", err.Error())
		return
	}

	httpx.WriteJSON(w, http.StatusCreated, run)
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
	httpx.WriteJSON(w, http.StatusOK, run)
}

// Stop handles POST /api/v1/simulations/{id}/stop.
func (h *Handler) Stop(w http.ResponseWriter, r *http.Request) {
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
	if isTerminalStatus(run.Status) {
		httpx.WriteJSON(w, http.StatusOK, run)
		return
	}

	stopCtx, cancel := context.WithTimeout(r.Context(), 15*time.Second)
	defer cancel()
	_ = h.runner.Stop(stopCtx, id)

	updated, ok, err := h.store.GetSimulationRun(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "simulation_not_found", "simulation run not found")
		return
	}
	if !isTerminalStatus(updated.Status) {
		// Handle orphaned in-cluster Pod left behind across a control-plane restart.
		if updated.RunnerPodName != "" && updated.Namespace != "" && h.k8s != nil {
			if cls, found, _ := h.store.GetCluster(r.Context(), updated.ClusterID); found {
				cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 15*time.Second)
				_ = h.k8s.DeletePod(cleanupCtx, cls.Kubeconfig, updated.Namespace, updated.RunnerPodName)
				cleanupCancel()
			}
		}
		updated.Status = StatusStopped
		updated.FailureDetail = "simulation stopped by operator"
		updated.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
		_, _ = h.store.UpdateSimulationRun(r.Context(), updated)
	}
	httpx.WriteJSON(w, http.StatusOK, updated)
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

	run, dep, cls, initWarnings, ok := h.loadTelemetryContext(w, r)
	if !ok {
		return
	}
	resp := CollectLiveTelemetry(r.Context(), run, dep, cls, h.k8s, h.promClient, TelemetryCollectorOptions{
		Window:                    time.Duration(windowSec) * time.Second,
		Step:                      time.Duration(stepSec) * time.Second,
		SimulationMode:            h.simulationMode,
		ClockSkewThresholdSeconds: h.clockSkewThreshold,
		NowFunc:                   h.nowFn,
		InitialWarnings:           initWarnings,
	})
	httpx.WriteJSON(w, http.StatusOK, resp)
}

// TelemetryPost handles GET /api/v1/simulations/{id}/telemetry/post.
func (h *Handler) TelemetryPost(w http.ResponseWriter, r *http.Request) {
	stepSec, err := parseOptionalPositiveIntQuery(r, "stepSeconds", 5, 300)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_telemetry_query", err.Error())
		return
	}

	run, dep, cls, initWarnings, ok := h.loadTelemetryContext(w, r)
	if !ok {
		return
	}
	resp := CollectPostRunTelemetry(r.Context(), run, dep, cls, h.k8s, h.promClient, TelemetryCollectorOptions{
		Step:                      time.Duration(stepSec) * time.Second,
		SimulationMode:            h.simulationMode,
		ClockSkewThresholdSeconds: h.clockSkewThreshold,
		NowFunc:                   h.nowFn,
		InitialWarnings:           initWarnings,
	})
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func (h *Handler) loadTelemetryContext(w http.ResponseWriter, r *http.Request) (SimulationRunRecord, store.DeploymentRecord, store.ClusterRecord, []string, bool) {
	id := r.PathValue("id")
	run, ok, err := h.store.GetSimulationRun(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return SimulationRunRecord{}, store.DeploymentRecord{}, store.ClusterRecord{}, nil, false
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "simulation_not_found", "simulation run not found")
		return SimulationRunRecord{}, store.DeploymentRecord{}, store.ClusterRecord{}, nil, false
	}

	warnings := make([]string, 0)
	dep, depFound, err := h.store.GetDeployment(r.Context(), run.DeploymentID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return SimulationRunRecord{}, store.DeploymentRecord{}, store.ClusterRecord{}, nil, false
	}
	if !depFound {
		dep = store.DeploymentRecord{
			ID:        run.DeploymentID,
			ClusterID: run.ClusterID,
			Namespace: run.Namespace,
		}
		warnings = append(warnings, "target deployment record not found; telemetry scoped by simulation metadata")
	}

	cls, clsFound, err := h.store.GetCluster(r.Context(), run.ClusterID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return SimulationRunRecord{}, store.DeploymentRecord{}, store.ClusterRecord{}, nil, false
	}
	if !clsFound {
		cls = store.ClusterRecord{ID: run.ClusterID}
		warnings = append(warnings, "target cluster record not found; Kubernetes hardware discovery skipped")
	}
	return run, dep, cls, warnings, true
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

func writeSimError(w http.ResponseWriter, err error) {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		httpx.WriteError(w, apiErr.Status, apiErr.Code, apiErr.Message)
		return
	}
	httpx.WriteError(w, http.StatusBadRequest, "invalid_simulation", err.Error())
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package evaluation

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
)

const maxCompareSimulations = 20

// APIError carries an explicit HTTP status code, machine-readable error code, optional field, and hint.
type APIError struct {
	Status  int
	Code    string
	Message string
	Field   string
	Hint    string
}

func (e *APIError) Error() string {
	return e.Message
}

// HandlerOptions configures optional Prometheus clock-skew detection for comparison requests.
type HandlerOptions struct {
	PrometheusURL             string
	ClockSkewThresholdSeconds float64
	NowFunc                   func() time.Time
}

// Handler serves multi-run evaluation comparison and SLO knee endpoints.
type Handler struct {
	store              store.Store
	promClient         *telemetry.PrometheusClient
	clockSkewThreshold float64
	nowFn              func() time.Time
}

// NewHandler creates an evaluation Handler.
func NewHandler(st store.Store, opts HandlerOptions) *Handler {
	var promClient *telemetry.PrometheusClient
	if promURL := strings.TrimSpace(opts.PrometheusURL); promURL != "" {
		promClient = telemetry.NewPrometheusClient(promURL, 2*time.Second)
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
		store:              st,
		promClient:         promClient,
		clockSkewThreshold: threshold,
		nowFn:              nowFn,
	}
}

// Compare handles POST /api/v1/evaluations/compare.
func (h *Handler) Compare(w http.ResponseWriter, r *http.Request) {
	var req CompareRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	resp, err := h.CompareSimulations(r.Context(), req)
	if err != nil {
		var apiErr *APIError
		if errors.As(err, &apiErr) {
			httpx.WriteError(w, apiErr.Status, apiErr.Code, redact.Sanitize(apiErr.Message))
			return
		}
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", redact.Sanitize(err.Error()))
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

// CompareSimulations validates inputs and runs whole-graph SLO evaluation and knee comparison across 1..20 runs.
func (h *Handler) CompareSimulations(ctx context.Context, req CompareRequest) (CompareResponse, error) {
	if h.store == nil {
		return CompareResponse{}, &APIError{
			Status:  http.StatusServiceUnavailable,
			Code:    "unavailable",
			Message: "evaluation store is not configured",
			Field:   "evaluation",
			Hint:    "Start GPUVortex with store configured.",
		}
	}
	if len(req.SimulationIDs) < 1 || len(req.SimulationIDs) > maxCompareSimulations {
		return CompareResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_compare_request",
			Message: "simulationIds must contain between 1 and 20 items",
			Field:   "simulation_ids",
			Hint:    "Provide between 1 and 20 unique simulation run IDs.",
		}
	}

	ids := make([]string, 0, len(req.SimulationIDs))
	seen := make(map[string]struct{}, len(req.SimulationIDs))
	for _, rawID := range req.SimulationIDs {
		id := strings.TrimSpace(rawID)
		if id == "" {
			return CompareResponse{}, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_compare_request",
				Message: "simulationIds must not contain empty IDs",
				Field:   "simulation_ids",
				Hint:    "Remove empty entries from simulation_ids.",
			}
		}
		if _, dup := seen[id]; dup {
			return CompareResponse{}, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_compare_request",
				Message: "simulationIds must not contain duplicate IDs: " + id,
				Field:   "simulation_ids",
				Hint:    "Deduplicate simulation_ids and retry.",
			}
		}
		seen[id] = struct{}{}
		ids = append(ids, id)
	}

	baselineID := strings.TrimSpace(req.BaselineID)
	if baselineID == "" {
		baselineID = ids[0]
	} else if _, ok := seen[baselineID]; !ok {
		return CompareResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_baseline",
			Message: "baselineId must belong to simulationIds",
			Field:   "baseline_id",
			Hint:    "Set baseline_id to one of the IDs included in simulation_ids, or omit it to default to the first run.",
		}
	}

	var targets SLOTargets
	if req.SLOTargets != nil {
		if err := req.SLOTargets.Validate(); err != nil {
			return CompareResponse{}, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_slo_targets",
				Message: err.Error(),
				Field:   "slo_targets",
				Hint:    "Provide positive finite millisecond thresholds for any configured SLO target.",
			}
		}
		targets = *req.SLOTargets
	}

	depCache := make(map[string]*store.DeploymentRecord)
	inputs := make([]RunComparisonInput, 0, len(ids))
	for _, id := range ids {
		run, found, err := h.store.GetSimulationRun(ctx, id)
		if err != nil {
			return CompareResponse{}, &APIError{
				Status:  http.StatusInternalServerError,
				Code:    "store_error",
				Message: redact.Sanitize(err.Error()),
			}
		}
		if !found {
			return CompareResponse{}, &APIError{
				Status:  http.StatusNotFound,
				Code:    "simulation_not_found",
				Message: "simulation run not found: " + id,
				Field:   "simulation_ids",
				Hint:    "Verify every simulation ID exists before comparing runs.",
			}
		}

		var depPtr *store.DeploymentRecord
		if cached, ok := depCache[run.DeploymentID]; ok {
			depPtr = cached
		} else {
			dep, depFound, err := h.store.GetDeployment(ctx, run.DeploymentID)
			if err != nil {
				return CompareResponse{}, &APIError{
					Status:  http.StatusInternalServerError,
					Code:    "store_error",
					Message: redact.Sanitize(err.Error()),
				}
			}
			if depFound {
				cp := dep
				depPtr = &cp
			}
			depCache[run.DeploymentID] = depPtr
		}

		inputs = append(inputs, RunComparisonInput{
			Run:        run,
			Deployment: depPtr,
		})
	}

	var extraWarnings []string
	if h.promClient != nil {
		probeCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
		remoteNow, err := h.promClient.ServerTime(probeCtx)
		cancel()
		if err == nil {
			localNow := h.nowFn().UTC()
			if _, warn := telemetry.DetectClockSkew(localNow, remoteNow, h.clockSkewThreshold); warn != "" {
				extraWarnings = append(extraWarnings, warn)
			}
		}
	}

	return CompareRuns(inputs, baselineID, targets, extraWarnings), nil
}

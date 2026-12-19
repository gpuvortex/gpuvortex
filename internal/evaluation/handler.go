// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package evaluation

import (
	"context"
	"net/http"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
)

const maxCompareSimulations = 20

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

	if len(req.SimulationIDs) < 1 || len(req.SimulationIDs) > maxCompareSimulations {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_compare_request", "simulationIds must contain between 1 and 20 items")
		return
	}

	ids := make([]string, 0, len(req.SimulationIDs))
	seen := make(map[string]struct{}, len(req.SimulationIDs))
	for _, rawID := range req.SimulationIDs {
		id := strings.TrimSpace(rawID)
		if id == "" {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_compare_request", "simulationIds must not contain empty IDs")
			return
		}
		if _, dup := seen[id]; dup {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_compare_request", "simulationIds must not contain duplicate IDs: "+id)
			return
		}
		seen[id] = struct{}{}
		ids = append(ids, id)
	}

	baselineID := strings.TrimSpace(req.BaselineID)
	if baselineID == "" {
		baselineID = ids[0]
	} else if _, ok := seen[baselineID]; !ok {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_baseline", "baselineId must belong to simulationIds")
		return
	}

	var targets SLOTargets
	if req.SLOTargets != nil {
		if err := req.SLOTargets.Validate(); err != nil {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_slo_targets", err.Error())
			return
		}
		targets = *req.SLOTargets
	}

	depCache := make(map[string]*store.DeploymentRecord)
	inputs := make([]RunComparisonInput, 0, len(ids))
	for _, id := range ids {
		run, found, err := h.store.GetSimulationRun(r.Context(), id)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
		if !found {
			httpx.WriteError(w, http.StatusNotFound, "simulation_not_found", "simulation run not found: "+id)
			return
		}

		var depPtr *store.DeploymentRecord
		if cached, ok := depCache[run.DeploymentID]; ok {
			depPtr = cached
		} else {
			dep, depFound, err := h.store.GetDeployment(r.Context(), run.DeploymentID)
			if err != nil {
				httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
				return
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
		probeCtx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
		remoteNow, err := h.promClient.ServerTime(probeCtx)
		cancel()
		if err == nil {
			localNow := h.nowFn().UTC()
			if _, warn := telemetry.DetectClockSkew(localNow, remoteNow, h.clockSkewThreshold); warn != "" {
				extraWarnings = append(extraWarnings, warn)
			}
		}
	}

	resp := CompareRuns(inputs, baselineID, targets, extraWarnings)
	httpx.WriteJSON(w, http.StatusOK, resp)
}

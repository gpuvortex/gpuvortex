// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"net/http"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Handler serves telemetry overview endpoints.
type Handler struct {
	store store.Store
}

// NewHandler creates a telemetry Handler.
func NewHandler(st store.Store) *Handler {
	return &Handler{store: st}
}

func (h *Handler) Overview(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	clusters, err := h.store.ListClusters(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	deployments, err := h.store.ListDeployments(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	volumes, err := h.store.ListVolumes(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	models, err := h.store.ListModelCache(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}

	totalGPUs := 0
	for _, c := range clusters {
		for _, g := range c.GPUs {
			totalGPUs += g.TotalGPUs
		}
	}

	httpx.WriteJSON(w, http.StatusOK, OverviewResponse{
		Clusters:       len(clusters),
		TotalGPUs:      totalGPUs,
		Deployments:    len(deployments),
		StorageVolumes: len(volumes),
		CachedModels:   len(models),
		StackComponents: []StackComponent{
			{Name: "prometheus", Status: "ready", Source: "gpuvortex"},
			{Name: "grafana", Status: "ready", Source: "gpuvortex"},
			{Name: "dcgm-exporter", Status: "external", Source: "cluster"},
		},
	})
}

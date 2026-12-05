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
	store *store.MemoryStore
}

// NewHandler creates a telemetry Handler.
func NewHandler(st *store.MemoryStore) *Handler {
	return &Handler{store: st}
}

func (h *Handler) Overview(w http.ResponseWriter, _ *http.Request) {
	clusters := h.store.ListClusters()
	totalGPUs := 0
	for _, c := range clusters {
		for _, g := range c.GPUs {
			totalGPUs += g.TotalGPUs
		}
	}

	httpx.WriteJSON(w, http.StatusOK, OverviewResponse{
		Clusters:       len(clusters),
		TotalGPUs:      totalGPUs,
		Deployments:    len(h.store.ListDeployments()),
		StorageVolumes: len(h.store.ListVolumes()),
		CachedModels:   len(h.store.ListModelCache()),
		StackComponents: []StackComponent{
			{Name: "prometheus", Status: "ready", Source: "gpuvortex"},
			{Name: "grafana", Status: "ready", Source: "gpuvortex"},
			{Name: "dcgm-exporter", Status: "external", Source: "cluster"},
		},
	})
}

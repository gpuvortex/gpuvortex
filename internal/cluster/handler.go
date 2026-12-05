// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package cluster

import (
	"crypto/rand"
	"encoding/hex"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Handler serves cluster management endpoints.
type Handler struct {
	store *store.MemoryStore
	k8s   k8s.ClusterClient
}

// NewHandler creates a cluster Handler.
func NewHandler(st *store.MemoryStore, client k8s.ClusterClient) *Handler {
	return &Handler{store: st, k8s: client}
}

func (h *Handler) List(w http.ResponseWriter, _ *http.Request) {
	items := h.store.ListClusters()
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

func (h *Handler) Create(w http.ResponseWriter, r *http.Request) {
	var req CreateClusterRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_name", "cluster name is required")
		return
	}
	if err := h.k8s.CheckConnectivity(r.Context(), req.Kubeconfig); err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "cluster_unreachable", err.Error())
		return
	}
	id := newID("cls")
	gpus, err := h.k8s.DiscoverGPUs(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "gpu_discovery_failed", err.Error())
		return
	}
	record := store.ClusterRecord{
		ID:            id,
		Name:          name,
		Description:   strings.TrimSpace(req.Description),
		KubeconfigSet: strings.TrimSpace(req.Kubeconfig) != "",
		Ready:         true,
		GPUs:          gpus,
		CreatedAt:     time.Now().UTC(),
	}
	h.store.SaveCluster(record)
	httpx.WriteJSON(w, http.StatusCreated, record)
}

func (h *Handler) Get(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	c, ok := h.store.GetCluster(id)
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "cluster not found")
		return
	}
	httpx.WriteJSON(w, http.StatusOK, c)
}

func (h *Handler) Delete(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if !h.store.DeleteCluster(id) {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "cluster not found")
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func (h *Handler) DynamoStatus(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if _, ok := h.store.GetCluster(id); !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "cluster not found")
		return
	}
	status, err := h.k8s.GetDynamoPlatformStatus(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "dynamo_status_failed", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusOK, status)
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

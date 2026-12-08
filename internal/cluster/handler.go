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
	store store.Store
	k8s   k8s.ClusterClient
}

// NewHandler creates a cluster Handler.
func NewHandler(st store.Store, client k8s.ClusterClient) *Handler {
	return &Handler{store: st, k8s: client}
}

func (h *Handler) List(w http.ResponseWriter, r *http.Request) {
	items, err := h.store.ListClusters(r.Context())
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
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
	health, err := h.k8s.CheckConnectivity(r.Context(), req.Kubeconfig)
	if err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "cluster_unreachable", err.Error())
		return
	}
	id := newID("cls")
	target := k8s.ClusterTarget{ID: id, Kubeconfig: req.Kubeconfig}
	gpus, err := h.k8s.DiscoverGPUs(r.Context(), target)
	if err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "gpu_discovery_failed", err.Error())
		return
	}
	record := store.ClusterRecord{
		ID:            id,
		Name:          name,
		Description:   strings.TrimSpace(req.Description),
		KubeconfigSet: strings.TrimSpace(req.Kubeconfig) != "",
		Kubeconfig:    req.Kubeconfig,
		Ready:         health.Healthy,
		K8sVersion:    health.Version,
		GPUs:          gpus,
		CreatedAt:     time.Now().UTC(),
	}
	if err := h.store.SaveCluster(r.Context(), record); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, record)
}

func (h *Handler) Get(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	c, ok, err := h.store.GetCluster(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "cluster not found")
		return
	}
	httpx.WriteJSON(w, http.StatusOK, c)
}

func (h *Handler) Delete(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	deleted, err := h.store.DeleteCluster(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !deleted {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "cluster not found")
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func (h *Handler) DynamoStatus(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	cls, ok, err := h.store.GetCluster(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "cluster not found")
		return
	}
	status, err := h.k8s.GetDynamoPlatformStatus(r.Context(), k8s.ClusterTarget{
		ID:         cls.ID,
		Kubeconfig: cls.Kubeconfig,
	})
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

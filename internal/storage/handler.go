// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package storage

import (
	"crypto/rand"
	"encoding/hex"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Handler serves storage volume and model cache endpoints.
type Handler struct {
	store            *store.MemoryStore
	defaultNamespace string
}

// NewHandler creates a storage Handler.
func NewHandler(st *store.MemoryStore, defaultNamespace string) *Handler {
	if defaultNamespace == "" {
		defaultNamespace = "gpuvortex-storage"
	}
	return &Handler{store: st, defaultNamespace: defaultNamespace}
}

func (h *Handler) ListVolumes(w http.ResponseWriter, _ *http.Request) {
	items := h.store.ListVolumes()
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

func (h *Handler) CreateVolume(w http.ResponseWriter, r *http.Request) {
	var req CreateVolumeRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_volume", "volume name is required")
		return
	}
	if _, ok := h.store.GetCluster(req.ClusterID); !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "cluster not found")
		return
	}
	kind := req.Kind
	if kind == "" {
		kind = "local-disk"
	}
	if kind != "local-disk" && kind != "nfs" && kind != "pvc" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_kind", "kind must be local-disk, nfs, or pvc")
		return
	}
	ns := strings.TrimSpace(req.Namespace)
	if ns == "" {
		ns = h.defaultNamespace
	}
	capacity := strings.TrimSpace(req.Capacity)
	if capacity == "" {
		capacity = "100Gi"
	}

	record := store.VolumeRecord{
		ID:        newID("vol"),
		ClusterID: req.ClusterID,
		Name:      name,
		Kind:      kind,
		Namespace: ns,
		Capacity:  capacity,
		Path:      strings.TrimSpace(req.Path),
		CreatedAt: time.Now().UTC(),
	}
	h.store.SaveVolume(record)
	httpx.WriteJSON(w, http.StatusCreated, record)
}

func (h *Handler) DeleteVolume(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if !h.store.DeleteVolume(id) {
		httpx.WriteError(w, http.StatusNotFound, "volume_not_found", "storage volume not found")
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func (h *Handler) ListModels(w http.ResponseWriter, _ *http.Request) {
	items := h.store.ListModelCache()
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

func (h *Handler) CreateModel(w http.ResponseWriter, r *http.Request) {
	var req CreateModelCacheRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	repoID := strings.TrimSpace(req.RepoID)
	if repoID == "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_repo", "repoId is required")
		return
	}
	if _, ok := h.store.GetCluster(req.ClusterID); !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "cluster not found")
		return
	}
	rev := strings.TrimSpace(req.Revision)
	if rev == "" {
		rev = "main"
	}

	record := store.ModelCacheRecord{
		ID:        newID("mdl"),
		ClusterID: req.ClusterID,
		VolumeID:  strings.TrimSpace(req.VolumeID),
		RepoID:    repoID,
		Revision:  rev,
		Status:    "ready",
		CreatedAt: time.Now().UTC(),
	}
	h.store.SaveModelCache(record)
	httpx.WriteJSON(w, http.StatusCreated, record)
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

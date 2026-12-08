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
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Handler serves storage volume and model cache endpoints.
type Handler struct {
	store            store.Store
	k8s              k8s.ClusterClient
	defaultNamespace string
}

// NewHandler creates a storage Handler.
func NewHandler(st store.Store, client k8s.ClusterClient, defaultNamespace string) *Handler {
	if defaultNamespace == "" {
		defaultNamespace = "gpuvortex-storage"
	}
	return &Handler{store: st, k8s: client, defaultNamespace: defaultNamespace}
}

func (h *Handler) ListVolumes(w http.ResponseWriter, r *http.Request) {
	items, err := h.store.ListVolumes(r.Context())
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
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
	cls, ok, err := h.store.GetCluster(r.Context(), req.ClusterID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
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

	target := k8s.ClusterTarget{ID: cls.ID, Kubeconfig: cls.Kubeconfig}
	if err := h.k8s.EnsureNamespace(r.Context(), target, ns, map[string]string{
		"gpuvortex.ai/domain": "storage",
	}); err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "storage_namespace_failed", err.Error())
		return
	}
	if kind == "pvc" || kind == "nfs" {
		if err := h.k8s.EnsurePVC(r.Context(), target, k8s.PVCRequest{
			Name:      name,
			Namespace: ns,
			Capacity:  capacity,
			Kind:      kind,
		}); err != nil {
			httpx.WriteError(w, http.StatusBadGateway, "pvc_provision_failed", err.Error())
			return
		}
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
	if err := h.store.SaveVolume(r.Context(), record); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, record)
}

func (h *Handler) DeleteVolume(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	vol, ok, err := h.store.GetVolume(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "volume_not_found", "storage volume not found")
		return
	}
	if vol.Kind == "pvc" || vol.Kind == "nfs" {
		cls, _, err := h.store.GetCluster(r.Context(), vol.ClusterID)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
		target := k8s.ClusterTarget{ID: vol.ClusterID, Kubeconfig: cls.Kubeconfig}
		if err := h.k8s.DeletePVC(r.Context(), target, vol.Namespace, vol.Name); err != nil {
			httpx.WriteError(w, http.StatusBadGateway, "pvc_cleanup_failed", err.Error())
			return
		}
	}
	if _, err := h.store.DeleteVolume(r.Context(), id); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func (h *Handler) ListModels(w http.ResponseWriter, r *http.Request) {
	items, err := h.store.ListModelCache(r.Context())
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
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
	if _, ok, err := h.store.GetCluster(r.Context(), req.ClusterID); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	} else if !ok {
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
	if err := h.store.SaveModelCache(r.Context(), record); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, record)
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

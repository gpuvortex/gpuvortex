// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package storage

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Handler serves storage volume and model cache endpoints.
type Handler struct {
	mu               sync.Mutex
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

func writeStorageError(w http.ResponseWriter, err error) {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		httpx.WriteError(w, apiErr.Status, apiErr.Code, apiErr.Message)
		return
	}
	httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
}

// Volumes returns all registered storage volumes sorted newest-first.
func (h *Handler) Volumes(ctx context.Context) ([]store.VolumeRecord, error) {
	items, err := h.store.ListVolumes(ctx)
	if err != nil {
		return nil, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if items == nil {
		items = []store.VolumeRecord{}
	}
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	return items, nil
}

// CreateVolumeRecord validates, provisions PVC/NFS when needed, and persists a storage volume record.
func (h *Handler) CreateVolumeRecord(ctx context.Context, req CreateVolumeRequest) (store.VolumeRecord, error) {
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return store.VolumeRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_volume",
			Field:   "name",
			Message: "volume name is required",
			Hint:    "Provide a non-empty volume name.",
		}
	}
	cleanPath, err := ValidateVolumePath(req.Path)
	if err != nil {
		return store.VolumeRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_path",
			Field:   "path",
			Message: err.Error(),
			Hint:    "Provide a clean absolute path without traversal segments or shell characters.",
		}
	}
	cls, ok, err := h.store.GetCluster(ctx, strings.TrimSpace(req.ClusterID))
	if err != nil {
		return store.VolumeRecord{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if !ok {
		return store.VolumeRecord{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "cluster_not_found",
			Field:   "cluster_id",
			Message: "cluster not found",
			Hint:    "Call cluster_list to verify registered cluster IDs.",
		}
	}
	kind := strings.TrimSpace(req.Kind)
	if kind == "" {
		kind = "local-disk"
	}
	if kind != "local-disk" && kind != "nfs" && kind != "pvc" {
		return store.VolumeRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_kind",
			Field:   "kind",
			Message: "kind must be local-disk, nfs, or pvc",
			Hint:    "Set kind to one of: local-disk, nfs, pvc.",
		}
	}
	ns := strings.TrimSpace(req.Namespace)
	if ns == "" {
		ns = h.defaultNamespace
	}
	if ns != h.defaultNamespace {
		return store.VolumeRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_namespace",
			Field:   "namespace",
			Message: "storage volumes must use " + h.defaultNamespace,
			Hint:    "Omit namespace or set it to " + h.defaultNamespace + ".",
		}
	}
	capacity := strings.TrimSpace(req.Capacity)
	if capacity == "" {
		capacity = "100Gi"
	}

	target := k8s.ClusterTarget{ID: cls.ID, Kubeconfig: cls.Kubeconfig}
	if err := h.k8s.EnsureNamespace(ctx, target, ns, map[string]string{
		"gpuvortex.ai/domain": "storage",
	}); err != nil {
		return store.VolumeRecord{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "storage_namespace_failed",
			Message: redact.Sanitize(err.Error()),
		}
	}
	if kind == "pvc" || kind == "nfs" {
		if err := h.k8s.EnsurePVC(ctx, target, k8s.PVCRequest{
			Name:      name,
			Namespace: ns,
			Capacity:  capacity,
			Kind:      kind,
		}); err != nil {
			return store.VolumeRecord{}, &APIError{
				Status:  http.StatusBadGateway,
				Code:    "pvc_provision_failed",
				Message: redact.Sanitize(err.Error()),
			}
		}
	}

	record := store.VolumeRecord{
		ID:        newID("vol"),
		ClusterID: cls.ID,
		Name:      name,
		Kind:      kind,
		Namespace: ns,
		Capacity:  capacity,
		Path:      cleanPath,
		Status:    StatusReady,
		CreatedAt: time.Now().UTC(),
	}
	h.mu.Lock()
	err = h.store.SaveVolume(ctx, record)
	h.mu.Unlock()
	if err != nil {
		return store.VolumeRecord{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	return record, nil
}

// ValidateAdoptVolumeRequest validates and normalizes an existing storage volume adoption request.
func (h *Handler) ValidateAdoptVolumeRequest(req AdoptVolumeRequest) (AdoptVolumeRequest, error) {
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return AdoptVolumeRequest{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_volume",
			Field:   "name",
			Message: "volume name is required",
			Hint:    "Provide a non-empty volume name.",
		}
	}
	kind := strings.TrimSpace(req.Kind)
	if kind == "" {
		kind = "pvc"
	}
	if kind != "local-disk" && kind != "nfs" && kind != "pvc" {
		return AdoptVolumeRequest{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_kind",
			Field:   "kind",
			Message: "kind must be local-disk, nfs, or pvc",
			Hint:    "Set kind to one of: local-disk, nfs, pvc.",
		}
	}
	cleanPath, err := ValidateVolumePath(req.Path)
	if err != nil {
		return AdoptVolumeRequest{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_path",
			Field:   "path",
			Message: err.Error(),
			Hint:    "Provide a clean absolute path without traversal segments or shell characters.",
		}
	}
	ns := strings.TrimSpace(req.Namespace)
	if ns == "" {
		ns = h.defaultNamespace
	}
	if ns != h.defaultNamespace {
		return AdoptVolumeRequest{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_namespace",
			Field:   "namespace",
			Message: "storage volumes must use " + h.defaultNamespace,
			Hint:    "Omit namespace or set it to " + h.defaultNamespace + ".",
		}
	}
	capacity := strings.TrimSpace(req.Capacity)
	if capacity == "" {
		capacity = "100Gi"
	}
	return AdoptVolumeRequest{
		ClusterID:    strings.TrimSpace(req.ClusterID),
		Name:         name,
		Kind:         kind,
		Namespace:    ns,
		Capacity:     capacity,
		StorageClass: strings.TrimSpace(req.StorageClass),
		Path:         cleanPath,
	}, nil
}

// AdoptVolumeRecord registers an existing storage volume in the store without creating a namespace or PVC in Kubernetes.
// It returns created=false and the existing record when the same (clusterId, name) is already registered.
func (h *Handler) AdoptVolumeRecord(ctx context.Context, req AdoptVolumeRequest) (store.VolumeRecord, bool, error) {
	normalized, err := h.ValidateAdoptVolumeRequest(req)
	if err != nil {
		return store.VolumeRecord{}, false, err
	}
	cls, ok, err := h.store.GetCluster(ctx, normalized.ClusterID)
	if err != nil {
		return store.VolumeRecord{}, false, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if !ok {
		return store.VolumeRecord{}, false, &APIError{
			Status:  http.StatusNotFound,
			Code:    "cluster_not_found",
			Field:   "cluster_id",
			Message: "cluster not found",
			Hint:    "Call cluster_list to verify registered cluster IDs.",
		}
	}

	h.mu.Lock()
	defer h.mu.Unlock()
	existing, err := h.store.ListVolumes(ctx)
	if err != nil {
		return store.VolumeRecord{}, false, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	for _, v := range existing {
		if v.ClusterID == cls.ID && v.Name == normalized.Name {
			return v, false, nil
		}
	}

	record := store.VolumeRecord{
		ID:        newID("vol"),
		ClusterID: cls.ID,
		Name:      normalized.Name,
		Kind:      normalized.Kind,
		Namespace: normalized.Namespace,
		Capacity:  normalized.Capacity,
		Path:      normalized.Path,
		Status:    StatusReady,
		CreatedAt: time.Now().UTC(),
	}
	if err := h.store.SaveVolume(ctx, record); err != nil {
		return store.VolumeRecord{}, false, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	return record, true, nil
}

func (h *Handler) ListVolumes(w http.ResponseWriter, r *http.Request) {
	items, err := h.Volumes(r.Context())
	if err != nil {
		writeStorageError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

func (h *Handler) CreateVolume(w http.ResponseWriter, r *http.Request) {
	var req CreateVolumeRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	record, err := h.CreateVolumeRecord(r.Context(), req)
	if err != nil {
		writeStorageError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, record)
}

func (h *Handler) DeleteVolume(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	id := r.PathValue("id")

	h.mu.Lock()
	vol, ok, err := h.store.GetVolume(ctx, id)
	if err != nil {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusNotFound, "volume_not_found", "storage volume not found")
		return
	}

	vol.Status = StatusDeleting
	if _, err := h.store.UpdateVolume(ctx, vol); err != nil {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}

	allModels, err := h.store.ListModelCache(ctx)
	if err != nil {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	cascadeModels := make([]store.ModelCacheRecord, 0)
	for _, m := range allModels {
		if m.VolumeID != id {
			continue
		}
		if m.Status != StatusDeleting {
			m.Status = StatusDeleting
			m.UpdatedAt = now
			if _, err := h.store.UpdateModelCache(ctx, m); err != nil {
				h.mu.Unlock()
				httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
				return
			}
		}
		cascadeModels = append(cascadeModels, m)
	}
	cls, _, err := h.store.GetCluster(ctx, vol.ClusterID)
	h.mu.Unlock()
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}

	for _, m := range cascadeModels {
		if strings.TrimSpace(m.JobName) != "" {
			_ = h.k8s.DeleteJob(ctx, cls.Kubeconfig, vol.Namespace, m.JobName)
		}
	}

	if vol.Kind == "pvc" || vol.Kind == "nfs" {
		target := k8s.ClusterTarget{ID: vol.ClusterID, Kubeconfig: cls.Kubeconfig}
		if err := h.k8s.DeletePVC(ctx, target, vol.Namespace, vol.Name); err != nil {
			httpx.WriteError(w, http.StatusBadGateway, "pvc_cleanup_failed", redact.Sanitize(err.Error()))
			return
		}
	}

	h.mu.Lock()
	defer h.mu.Unlock()
	remainingModels, err := h.store.ListModelCache(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	for _, m := range remainingModels {
		if m.VolumeID != id {
			continue
		}
		if _, err := h.store.DeleteModelCache(ctx, m.ID); err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
	}
	if _, err := h.store.DeleteVolume(ctx, id); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

// ScanVolumeByID scans a storage volume and reconciles model cache entries (nfs self-heals, local-disk never self-heals).
func (h *Handler) ScanVolumeByID(ctx context.Context, id string) (VolumeScanResponse, error) {
	volID := strings.TrimSpace(id)
	if volID == "" {
		return VolumeScanResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   "volume_id",
			Message: "volume_id is required",
			Hint:    "Call storage_volume_list to find a volume ID.",
		}
	}

	h.mu.Lock()
	vol, ok, err := h.store.GetVolume(ctx, volID)
	if err != nil {
		h.mu.Unlock()
		return VolumeScanResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}
	if !ok {
		h.mu.Unlock()
		return VolumeScanResponse{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "volume_not_found",
			Field:   "volume_id",
			Message: "storage volume not found",
			Hint:    "Call storage_volume_list to verify registered volume IDs.",
		}
	}
	if vol.Status == StatusDeleting {
		h.mu.Unlock()
		return VolumeScanResponse{}, &APIError{Status: http.StatusConflict, Code: "volume_deleting", Field: "volume_id", Message: "storage volume is currently being deleted"}
	}
	cls, _, err := h.store.GetCluster(ctx, vol.ClusterID)
	h.mu.Unlock()
	if err != nil {
		return VolumeScanResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}

	artifacts, scannedNodes, err := h.k8s.ScanStorageVolume(ctx, cls.Kubeconfig, vol.Namespace, vol.Name, vol.Kind, vol.Path)
	if err != nil {
		return VolumeScanResponse{}, &APIError{Status: http.StatusBadGateway, Code: "volume_scan_failed", Message: redact.Sanitize(err.Error())}
	}
	if artifacts == nil {
		artifacts = []k8s.VolumeScanArtifact{}
	}
	scannedNodes = uniqueSorted(scannedNodes)
	now := time.Now().UTC().Format(time.RFC3339Nano)

	h.mu.Lock()
	defer h.mu.Unlock()
	currentVol, ok, err := h.store.GetVolume(ctx, volID)
	if err != nil {
		return VolumeScanResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}
	if !ok {
		return VolumeScanResponse{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "volume_not_found",
			Field:   "volume_id",
			Message: "storage volume not found",
			Hint:    "Call storage_volume_list to verify registered volume IDs.",
		}
	}
	if currentVol.Status == StatusDeleting {
		return VolumeScanResponse{}, &APIError{Status: http.StatusConflict, Code: "volume_deleting", Field: "volume_id", Message: "storage volume is currently being deleted"}
	}
	currentVol.LastScanAt = now
	if _, err := h.store.UpdateVolume(ctx, currentVol); err != nil {
		return VolumeScanResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}

	allModels, err := h.store.ListModelCache(ctx)
	if err != nil {
		return VolumeScanResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}
	updates, healedCount, staleCount := reconcileVolumeScan(currentVol, allModels, artifacts, scannedNodes, now)
	updatedEntries := 0
	for _, m := range updates {
		updated, err := h.store.UpdateModelCache(ctx, m)
		if err != nil {
			return VolumeScanResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
		}
		if updated {
			updatedEntries++
		}
	}

	refreshed, err := h.store.ListModelCache(ctx)
	if err != nil {
		return VolumeScanResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}
	volumeItems := make([]store.ModelCacheRecord, 0)
	for _, m := range refreshed {
		if m.VolumeID == volID {
			volumeItems = append(volumeItems, m)
		}
	}
	sort.Slice(volumeItems, func(i, j int) bool { return volumeItems[i].CreatedAt.After(volumeItems[j].CreatedAt) })

	return VolumeScanResponse{
		Volume:         currentVol,
		ScannedAt:      now,
		ScannedNodes:   scannedNodes,
		Artifacts:      artifacts,
		UpdatedEntries: updatedEntries,
		HealedCount:    healedCount,
		StaleCount:     staleCount,
		Items:          volumeItems,
	}, nil
}

func (h *Handler) ScanVolume(w http.ResponseWriter, r *http.Request) {
	resp, err := h.ScanVolumeByID(r.Context(), r.PathValue("id"))
	if err != nil {
		writeStorageError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func (h *Handler) ListModels(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()

	type pendingProbe struct {
		entry      store.ModelCacheRecord
		kubeconfig string
		namespace  string
	}

	h.mu.Lock()
	items, err := h.store.ListModelCache(ctx)
	if err != nil {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	probes := make([]pendingProbe, 0)
	for _, m := range items {
		if (m.Status != StatusPending && m.Status != StatusDownloading) || strings.TrimSpace(m.JobName) == "" {
			continue
		}
		vol, volOK, volErr := h.store.GetVolume(ctx, m.VolumeID)
		if volErr != nil || !volOK || vol.Status == StatusDeleting {
			continue
		}
		cls, clsOK, clsErr := h.store.GetCluster(ctx, m.ClusterID)
		if clsErr != nil || !clsOK {
			continue
		}
		probes = append(probes, pendingProbe{
			entry:      m,
			kubeconfig: cls.Kubeconfig,
			namespace:  vol.Namespace,
		})
	}
	h.mu.Unlock()

	type probeResult struct {
		id     string
		status k8s.JobStatus
	}
	results := make([]probeResult, 0, len(probes))
	for _, p := range probes {
		st, err := h.k8s.GetJobStatus(ctx, p.kubeconfig, p.namespace, p.entry.JobName)
		if err != nil {
			continue
		}
		results = append(results, probeResult{id: p.entry.ID, status: st})
	}

	now := time.Now().UTC().Format(time.RFC3339Nano)
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, res := range results {
		curr, ok, err := h.store.GetModelCache(ctx, res.id)
		if err != nil || !ok {
			continue
		}
		if curr.Status == StatusDeleting || (curr.Status != StatusPending && curr.Status != StatusDownloading) {
			continue
		}
		vol, volOK, volErr := h.store.GetVolume(ctx, curr.VolumeID)
		if volErr != nil || !volOK || vol.Status == StatusDeleting {
			continue
		}
		if reconcileEntryFromJobStatus(&curr, res.status, now) {
			_, _ = h.store.UpdateModelCache(ctx, curr)
		}
	}

	finalItems, err := h.store.ListModelCache(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	sort.Slice(finalItems, func(i, j int) bool { return finalItems[i].CreatedAt.After(finalItems[j].CreatedAt) })
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": finalItems})
}

// CreateModelCache registers a model cache entry and launches a download Job in the storage namespace.
func (h *Handler) CreateModelCache(ctx context.Context, req CreateModelCacheRequest) (store.ModelCacheRecord, error) {
	repoID, err := ValidateRepoID(req.RepoID)
	if err != nil {
		return store.ModelCacheRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_repo",
			Field:   "repo_id",
			Message: err.Error(),
			Hint:    "Provide a valid HuggingFace repository ID such as org/model-name.",
		}
	}
	rev, err := ValidateRevision(req.Revision)
	if err != nil {
		return store.ModelCacheRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_revision",
			Field:   "revision",
			Message: err.Error(),
			Hint:    "Provide a valid branch, tag, or commit revision without traversal sequences.",
		}
	}
	targetSubpath, err := CacheSubpathFor(repoID, rev)
	if err != nil {
		return store.ModelCacheRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_cache_path",
			Field:   "repo_id",
			Message: err.Error(),
		}
	}

	cls, ok, err := h.store.GetCluster(ctx, strings.TrimSpace(req.ClusterID))
	if err != nil {
		return store.ModelCacheRecord{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}
	if !ok {
		return store.ModelCacheRecord{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "cluster_not_found",
			Field:   "cluster_id",
			Message: "cluster not found",
			Hint:    "Call cluster_list to verify registered cluster IDs.",
		}
	}

	volumeID := strings.TrimSpace(req.VolumeID)
	if volumeID == "" {
		return store.ModelCacheRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_volume",
			Field:   "volume_id",
			Message: "volumeId is required",
			Hint:    "Call storage_volume_list to find a target volume ID.",
		}
	}

	// Best-effort node inspection for safe static tolerations (gracefully degrades on 403/unavailable).
	var tolerations []k8s.NodeTaint
	if _, summary, inspectErr := h.k8s.InspectNodes(ctx, cls.Kubeconfig); inspectErr == nil {
		tolerations = k8s.FilterSafeStaticTolerations(summary.CommonStaticTaints)
	}

	entryID := newID("mdl")
	jobName := CacheJobName("download", entryID)
	now := time.Now().UTC()
	nowStr := now.Format(time.RFC3339Nano)

	h.mu.Lock()
	vol, volOK, volErr := h.store.GetVolume(ctx, volumeID)
	if volErr != nil {
		h.mu.Unlock()
		return store.ModelCacheRecord{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: volErr.Error()}
	}
	if !volOK {
		h.mu.Unlock()
		return store.ModelCacheRecord{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "volume_not_found",
			Field:   "volume_id",
			Message: "storage volume not found",
			Hint:    "Call storage_volume_list to verify registered volume IDs.",
		}
	}
	if vol.ClusterID != cls.ID {
		h.mu.Unlock()
		return store.ModelCacheRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "volume_cluster_mismatch",
			Field:   "volume_id",
			Message: "volume does not belong to target cluster",
			Hint:    "Choose a volume registered on the same cluster_id.",
		}
	}
	if vol.Status == StatusDeleting {
		h.mu.Unlock()
		return store.ModelCacheRecord{}, &APIError{Status: http.StatusConflict, Code: "volume_deleting", Field: "volume_id", Message: "storage volume is currently being deleted"}
	}

	record := store.ModelCacheRecord{
		ID:           entryID,
		ClusterID:    cls.ID,
		VolumeID:     vol.ID,
		RepoID:       repoID,
		Revision:     rev,
		Status:       StatusPending,
		JobName:      jobName,
		ScannedNodes: []string{},
		UpdatedAt:    nowStr,
		CreatedAt:    now,
	}
	if err := h.store.SaveModelCache(ctx, record); err != nil {
		h.mu.Unlock()
		return store.ModelCacheRecord{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}
	h.mu.Unlock()

	jobStatus, jobErr := h.k8s.RunModelCacheJob(ctx, cls.Kubeconfig, k8s.ModelCacheJobRequest{
		JobName:           jobName,
		Namespace:         vol.Namespace,
		Operation:         "download",
		VolumeName:        vol.Name,
		VolumeKind:        vol.Kind,
		VolumePath:        vol.Path,
		RepoID:            repoID,
		Revision:          rev,
		TargetSubpath:     targetSubpath,
		StaticTolerations: tolerations,
		HFSecretName:      DefaultHFSecretName,
	})

	h.mu.Lock()
	curr, exists, err := h.store.GetModelCache(ctx, entryID)
	if err != nil {
		h.mu.Unlock()
		return store.ModelCacheRecord{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}
	if !exists || curr.Status == StatusDeleting {
		h.mu.Unlock()
		if jobErr != nil {
			return store.ModelCacheRecord{}, &APIError{Status: http.StatusBadGateway, Code: "model_cache_job_failed", Message: redact.Sanitize(jobErr.Error())}
		}
		return record, nil
	}
	updatedNow := time.Now().UTC().Format(time.RFC3339Nano)
	if jobErr != nil {
		curr.Status = StatusFailed
		curr.FailureDetail = redact.Sanitize(jobErr.Error())
		curr.UpdatedAt = updatedNow
		_, _ = h.store.UpdateModelCache(ctx, curr)
		h.mu.Unlock()
		return store.ModelCacheRecord{}, &APIError{Status: http.StatusBadGateway, Code: "model_cache_job_failed", Message: curr.FailureDetail}
	}
	if reconcileEntryFromJobStatus(&curr, jobStatus, updatedNow) {
		if _, err := h.store.UpdateModelCache(ctx, curr); err != nil {
			h.mu.Unlock()
			return store.ModelCacheRecord{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
		}
	}
	h.mu.Unlock()
	return curr, nil
}

func (h *Handler) CreateModel(w http.ResponseWriter, r *http.Request) {
	var req CreateModelCacheRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	curr, err := h.CreateModelCache(r.Context(), req)
	if err != nil {
		writeStorageError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, curr)
}

// DeleteModelCache deletes a model cache entry with shared-source preservation while never deleting the backing volume.
func (h *Handler) DeleteModelCache(ctx context.Context, id string) (DeleteModelCacheResponse, error) {
	modelCacheID := strings.TrimSpace(id)
	if modelCacheID == "" {
		return DeleteModelCacheResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   "model_cache_id",
			Message: "model_cache_id is required",
			Hint:    "Provide the model cache entry ID returned by model_cache_create.",
		}
	}

	h.mu.Lock()
	entry, ok, err := h.store.GetModelCache(ctx, modelCacheID)
	if err != nil {
		h.mu.Unlock()
		return DeleteModelCacheResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}
	if !ok {
		h.mu.Unlock()
		return DeleteModelCacheResponse{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "model_cache_not_found",
			Field:   "model_cache_id",
			Message: "model cache entry not found",
		}
	}

	alreadyDeleting := entry.Status == StatusDeleting
	if !alreadyDeleting {
		entry.Status = StatusDeleting
		entry.UpdatedAt = time.Now().UTC().Format(time.RFC3339Nano)
		if _, err := h.store.UpdateModelCache(ctx, entry); err != nil {
			h.mu.Unlock()
			return DeleteModelCacheResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
		}
	}

	allEntries, err := h.store.ListModelCache(ctx)
	if err != nil {
		h.mu.Unlock()
		return DeleteModelCacheResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}
	sharedSourcePreserved := hasOtherSharedCacheRefs(allEntries, entry)
	vol, volOK, volErr := h.store.GetVolume(ctx, entry.VolumeID)
	cls, _, clsErr := h.store.GetCluster(ctx, entry.ClusterID)
	h.mu.Unlock()

	if volErr != nil {
		return DeleteModelCacheResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: volErr.Error()}
	}
	if clsErr != nil {
		return DeleteModelCacheResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: clsErr.Error()}
	}

	ns := h.defaultNamespace
	if volOK && strings.TrimSpace(vol.Namespace) != "" {
		ns = vol.Namespace
	}
	if strings.TrimSpace(entry.JobName) != "" {
		_ = h.k8s.DeleteJob(ctx, cls.Kubeconfig, ns, entry.JobName)
	}

	deleteJobName := ""
	if !sharedSourcePreserved && !alreadyDeleting && volOK && vol.Status != StatusDeleting {
		subpath, pathErr := CacheSubpathFor(entry.RepoID, entry.Revision)
		if pathErr != nil {
			return DeleteModelCacheResponse{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_cache_path", Message: pathErr.Error()}
		}
		var tolerations []k8s.NodeTaint
		if _, summary, inspectErr := h.k8s.InspectNodes(ctx, cls.Kubeconfig); inspectErr == nil {
			tolerations = k8s.FilterSafeStaticTolerations(summary.CommonStaticTaints)
		}
		deleteJobName = CacheJobName("delete", entry.ID)
		if _, err := h.k8s.RunModelCacheJob(ctx, cls.Kubeconfig, k8s.ModelCacheJobRequest{
			JobName:           deleteJobName,
			Namespace:         vol.Namespace,
			Operation:         "delete",
			VolumeName:        vol.Name,
			VolumeKind:        vol.Kind,
			VolumePath:        vol.Path,
			RepoID:            entry.RepoID,
			Revision:          entry.Revision,
			TargetSubpath:     subpath,
			StaticTolerations: tolerations,
		}); err != nil {
			return DeleteModelCacheResponse{}, &APIError{Status: http.StatusBadGateway, Code: "model_cache_delete_job_failed", Message: redact.Sanitize(err.Error())}
		}
	}

	h.mu.Lock()
	_, err = h.store.DeleteModelCache(ctx, modelCacheID)
	h.mu.Unlock()
	if err != nil {
		return DeleteModelCacheResponse{}, &APIError{Status: http.StatusInternalServerError, Code: "store_error", Message: err.Error()}
	}

	return DeleteModelCacheResponse{
		Deleted:               true,
		ID:                    modelCacheID,
		SharedSourcePreserved: sharedSourcePreserved,
		JobName:               deleteJobName,
	}, nil
}

func (h *Handler) DeleteModel(w http.ResponseWriter, r *http.Request) {
	resp, err := h.DeleteModelCache(r.Context(), r.PathValue("id"))
	if err != nil {
		writeStorageError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

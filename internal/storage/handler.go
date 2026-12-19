// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package storage

import (
	"crypto/rand"
	"encoding/hex"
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
	cleanPath, err := ValidateVolumePath(req.Path)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_path", err.Error())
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
	kind := strings.TrimSpace(req.Kind)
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
	if ns != h.defaultNamespace {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_namespace", "storage volumes must use "+h.defaultNamespace)
		return
	}
	capacity := strings.TrimSpace(req.Capacity)
	if capacity == "" {
		capacity = "100Gi"
	}

	target := k8s.ClusterTarget{ID: cls.ID, Kubeconfig: cls.Kubeconfig}
	if err := h.k8s.EnsureNamespace(r.Context(), target, ns, map[string]string{
		"gpuvortex.ai/domain": "storage",
	}); err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "storage_namespace_failed", redact.Sanitize(err.Error()))
		return
	}
	if kind == "pvc" || kind == "nfs" {
		if err := h.k8s.EnsurePVC(r.Context(), target, k8s.PVCRequest{
			Name:      name,
			Namespace: ns,
			Capacity:  capacity,
			Kind:      kind,
		}); err != nil {
			httpx.WriteError(w, http.StatusBadGateway, "pvc_provision_failed", redact.Sanitize(err.Error()))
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
		Path:      cleanPath,
		Status:    StatusReady,
		CreatedAt: time.Now().UTC(),
	}
	h.mu.Lock()
	err = h.store.SaveVolume(r.Context(), record)
	h.mu.Unlock()
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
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

func (h *Handler) ScanVolume(w http.ResponseWriter, r *http.Request) {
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
	if vol.Status == StatusDeleting {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusConflict, "volume_deleting", "storage volume is currently being deleted")
		return
	}
	cls, _, err := h.store.GetCluster(ctx, vol.ClusterID)
	h.mu.Unlock()
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}

	artifacts, scannedNodes, err := h.k8s.ScanStorageVolume(ctx, cls.Kubeconfig, vol.Namespace, vol.Name, vol.Kind, vol.Path)
	if err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "volume_scan_failed", redact.Sanitize(err.Error()))
		return
	}
	if artifacts == nil {
		artifacts = []k8s.VolumeScanArtifact{}
	}
	scannedNodes = uniqueSorted(scannedNodes)
	now := time.Now().UTC().Format(time.RFC3339Nano)

	h.mu.Lock()
	defer h.mu.Unlock()
	currentVol, ok, err := h.store.GetVolume(ctx, id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "volume_not_found", "storage volume not found")
		return
	}
	if currentVol.Status == StatusDeleting {
		httpx.WriteError(w, http.StatusConflict, "volume_deleting", "storage volume is currently being deleted")
		return
	}
	currentVol.LastScanAt = now
	if _, err := h.store.UpdateVolume(ctx, currentVol); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}

	allModels, err := h.store.ListModelCache(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	updates, healedCount, staleCount := reconcileVolumeScan(currentVol, allModels, artifacts, scannedNodes, now)
	updatedEntries := 0
	for _, m := range updates {
		updated, err := h.store.UpdateModelCache(ctx, m)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
		if updated {
			updatedEntries++
		}
	}

	refreshed, err := h.store.ListModelCache(ctx)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	volumeItems := make([]store.ModelCacheRecord, 0)
	for _, m := range refreshed {
		if m.VolumeID == id {
			volumeItems = append(volumeItems, m)
		}
	}
	sort.Slice(volumeItems, func(i, j int) bool { return volumeItems[i].CreatedAt.After(volumeItems[j].CreatedAt) })

	httpx.WriteJSON(w, http.StatusOK, VolumeScanResponse{
		Volume:         currentVol,
		ScannedAt:      now,
		ScannedNodes:   scannedNodes,
		Artifacts:      artifacts,
		UpdatedEntries: updatedEntries,
		HealedCount:    healedCount,
		StaleCount:     staleCount,
		Items:          volumeItems,
	})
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

func (h *Handler) CreateModel(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	var req CreateModelCacheRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	repoID, err := ValidateRepoID(req.RepoID)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_repo", err.Error())
		return
	}
	rev, err := ValidateRevision(req.Revision)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_revision", err.Error())
		return
	}
	targetSubpath, err := CacheSubpathFor(repoID, rev)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_cache_path", err.Error())
		return
	}

	cls, ok, err := h.store.GetCluster(ctx, req.ClusterID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "cluster not found")
		return
	}

	volumeID := strings.TrimSpace(req.VolumeID)
	if volumeID == "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_volume", "volumeId is required")
		return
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
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", volErr.Error())
		return
	}
	if !volOK {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusNotFound, "volume_not_found", "storage volume not found")
		return
	}
	if vol.ClusterID != cls.ID {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusBadRequest, "volume_cluster_mismatch", "volume does not belong to target cluster")
		return
	}
	if vol.Status == StatusDeleting {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusConflict, "volume_deleting", "storage volume is currently being deleted")
		return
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
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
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
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !exists || curr.Status == StatusDeleting {
		h.mu.Unlock()
		if jobErr != nil {
			httpx.WriteError(w, http.StatusBadGateway, "model_cache_job_failed", redact.Sanitize(jobErr.Error()))
			return
		}
		httpx.WriteJSON(w, http.StatusCreated, record)
		return
	}
	updatedNow := time.Now().UTC().Format(time.RFC3339Nano)
	if jobErr != nil {
		curr.Status = StatusFailed
		curr.FailureDetail = redact.Sanitize(jobErr.Error())
		curr.UpdatedAt = updatedNow
		_, _ = h.store.UpdateModelCache(ctx, curr)
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusBadGateway, "model_cache_job_failed", curr.FailureDetail)
		return
	}
	if reconcileEntryFromJobStatus(&curr, jobStatus, updatedNow) {
		if _, err := h.store.UpdateModelCache(ctx, curr); err != nil {
			h.mu.Unlock()
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
	}
	h.mu.Unlock()

	httpx.WriteJSON(w, http.StatusCreated, curr)
}

func (h *Handler) DeleteModel(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	id := r.PathValue("id")

	h.mu.Lock()
	entry, ok, err := h.store.GetModelCache(ctx, id)
	if err != nil {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusNotFound, "model_cache_not_found", "model cache entry not found")
		return
	}

	alreadyDeleting := entry.Status == StatusDeleting
	if !alreadyDeleting {
		entry.Status = StatusDeleting
		entry.UpdatedAt = time.Now().UTC().Format(time.RFC3339Nano)
		if _, err := h.store.UpdateModelCache(ctx, entry); err != nil {
			h.mu.Unlock()
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
	}

	allEntries, err := h.store.ListModelCache(ctx)
	if err != nil {
		h.mu.Unlock()
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	sharedSourcePreserved := hasOtherSharedCacheRefs(allEntries, entry)
	vol, volOK, volErr := h.store.GetVolume(ctx, entry.VolumeID)
	cls, _, clsErr := h.store.GetCluster(ctx, entry.ClusterID)
	h.mu.Unlock()

	if volErr != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", volErr.Error())
		return
	}
	if clsErr != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", clsErr.Error())
		return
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
			httpx.WriteError(w, http.StatusBadRequest, "invalid_cache_path", pathErr.Error())
			return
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
			httpx.WriteError(w, http.StatusBadGateway, "model_cache_delete_job_failed", redact.Sanitize(err.Error()))
			return
		}
	}

	h.mu.Lock()
	_, err = h.store.DeleteModelCache(ctx, id)
	h.mu.Unlock()
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}

	httpx.WriteJSON(w, http.StatusOK, DeleteModelCacheResponse{
		Deleted:               true,
		ID:                    id,
		SharedSourcePreserved: sharedSourcePreserved,
		JobName:               deleteJobName,
	})
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

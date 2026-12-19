// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Options configures deployment handler behavior for dynamic vs Lease-pooled namespaces and async teardown.
type Options struct {
	NamespacePrefix   string
	PoolMode          string
	PoolPrefix        string
	StorageNamespace  string
	InstanceID        string
	DeleteSyncTimeout time.Duration
}

// Handler serves Dynamo deployment endpoints.
type Handler struct {
	store             store.Store
	k8s               k8s.ClusterClient
	namespacePrefix   string
	poolMode          string
	poolPrefix        string
	storageNamespace  string
	instanceID        string
	deleteSyncTimeout time.Duration

	clusterLocksMu sync.Mutex
	clusterLocks   map[string]*sync.Mutex

	stateMu      sync.RWMutex
	claims       map[string]k8s.NamespaceClaim
	deleteErrors map[string]string
}

// NewHandler creates a deployment Handler with default dynamic namespace mode and 45s delete sync timeout.
func NewHandler(st store.Store, client k8s.ClusterClient, namespacePrefix string) *Handler {
	return NewHandlerWithOptions(st, client, Options{
		NamespacePrefix: namespacePrefix,
	})
}

// NewHandlerWithOptions creates a deployment Handler with explicit namespace pool and teardown settings.
func NewHandlerWithOptions(st store.Store, client k8s.ClusterClient, opts Options) *Handler {
	nsPrefix := strings.TrimSpace(opts.NamespacePrefix)
	if nsPrefix == "" {
		nsPrefix = "gpuvortex-run-"
	}
	poolMode := strings.ToLower(strings.TrimSpace(opts.PoolMode))
	if poolMode == "" {
		poolMode = config.NamespacePoolModeDynamic
	}
	poolPrefix := strings.TrimSpace(opts.PoolPrefix)
	if poolPrefix == "" {
		poolPrefix = k8s.DefaultPoolNamespacePrefix
	}
	storageNS := strings.TrimSpace(opts.StorageNamespace)
	if storageNS == "" {
		storageNS = "gpuvortex-storage"
	}
	instanceID := strings.TrimSpace(opts.InstanceID)
	if instanceID == "" {
		instanceID = "gpuvortex-local"
	}
	deleteTimeout := opts.DeleteSyncTimeout
	if deleteTimeout <= 0 {
		deleteTimeout = config.DefaultDeleteSyncTimeoutSeconds * time.Second
	}
	return &Handler{
		store:             st,
		k8s:               client,
		namespacePrefix:   nsPrefix,
		poolMode:          poolMode,
		poolPrefix:        poolPrefix,
		storageNamespace:  storageNS,
		instanceID:        instanceID,
		deleteSyncTimeout: deleteTimeout,
		clusterLocks:      make(map[string]*sync.Mutex),
		claims:            make(map[string]k8s.NamespaceClaim),
		deleteErrors:      make(map[string]string),
	}
}

// SetDeleteSyncTimeout overrides the synchronous wait window for DELETE /api/v1/deployments/{id}.
func (h *Handler) SetDeleteSyncTimeout(d time.Duration) {
	if d <= 0 {
		return
	}
	h.stateMu.Lock()
	h.deleteSyncTimeout = d
	h.stateMu.Unlock()
}

func (h *Handler) currentDeleteSyncTimeout() time.Duration {
	h.stateMu.RLock()
	d := h.deleteSyncTimeout
	h.stateMu.RUnlock()
	if d <= 0 {
		return config.DefaultDeleteSyncTimeoutSeconds * time.Second
	}
	return d
}

func (h *Handler) isPoolNamespace(namespace string) bool {
	ns := strings.TrimSpace(namespace)
	return h.poolPrefix != "" && strings.HasPrefix(ns, h.poolPrefix)
}

func (h *Handler) setClaim(depID string, claim k8s.NamespaceClaim) {
	h.stateMu.Lock()
	h.claims[depID] = claim
	h.stateMu.Unlock()
}

func (h *Handler) getClaim(depID string) (k8s.NamespaceClaim, bool) {
	h.stateMu.RLock()
	cl, ok := h.claims[depID]
	h.stateMu.RUnlock()
	return cl, ok
}

func (h *Handler) clearClaim(depID string) {
	h.stateMu.Lock()
	delete(h.claims, depID)
	h.stateMu.Unlock()
}

func (h *Handler) setDeleteError(depID, msg string) {
	h.stateMu.Lock()
	h.deleteErrors[depID] = msg
	h.stateMu.Unlock()
}

func (h *Handler) getDeleteError(depID string) string {
	h.stateMu.RLock()
	msg := h.deleteErrors[depID]
	h.stateMu.RUnlock()
	return msg
}

func (h *Handler) clearDeleteError(depID string) {
	h.stateMu.Lock()
	delete(h.deleteErrors, depID)
	h.stateMu.Unlock()
}

func (h *Handler) lockCluster(clusterID string) func() {
	h.clusterLocksMu.Lock()
	mu, ok := h.clusterLocks[clusterID]
	if !ok {
		mu = &sync.Mutex{}
		h.clusterLocks[clusterID] = mu
	}
	h.clusterLocksMu.Unlock()
	mu.Lock()
	return mu.Unlock
}

func writeDeploymentError(w http.ResponseWriter, err error) {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		httpx.WriteError(w, apiErr.Status, apiErr.Code, apiErr.Message)
		return
	}
	httpx.WriteError(w, http.StatusBadRequest, "invalid_deployment", err.Error())
}

func (h *Handler) List(w http.ResponseWriter, r *http.Request) {
	items, err := h.store.ListDeployments(r.Context())
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

func (h *Handler) Preview(w http.ResponseWriter, r *http.Request) {
	var req CreateDeploymentRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	norm, err := normalizeDeploymentRequest(req)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}

	var preflight *k8s.PlacementPreflightResult
	if clusterID := strings.TrimSpace(req.ClusterID); clusterID != "" {
		cls, ok, err := h.store.GetCluster(r.Context(), clusterID)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
		if !ok {
			httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "target cluster not found")
			return
		}
		vol, err := resolveModelCacheVolume(r.Context(), h.store, cls.ID, req.ModelCacheVolumeID)
		if err != nil {
			writeDeploymentError(w, err)
			return
		}
		req.ModelCacheVolume = vol

		demands := roleDemandsFromNorm(norm)
		summaryReplicas, summaryTP := preflightSummaryCounts(demands, norm)
		res, err := h.k8s.CheckPlacementPreflight(r.Context(), cls.Kubeconfig, k8s.PlacementPreflightRequest{
			Replicas:           summaryReplicas,
			TensorParallelSize: summaryTP,
			RequireGPU:         true,
			RuntimeClassName:   req.RuntimeClassName,
			RoleDemands:        demands,
		})
		if err != nil {
			httpx.WriteError(w, http.StatusBadGateway, "placement_preflight_error", err.Error())
			return
		}
		req.Tolerations = res.AutoTolerations
		req.RuntimeClassName = res.ResolvedRuntimeClass
		preflight = &res
	} else if req.ModelCacheVolumeID != "" {
		vol, err := resolveModelCacheVolume(r.Context(), h.store, "", req.ModelCacheVolumeID)
		if err != nil {
			writeDeploymentError(w, err)
			return
		}
		req.ModelCacheVolume = vol
	}

	rendered, err := RenderDynamoGraph(req, h.namespacePrefix)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	rendered.Preflight = preflight
	httpx.WriteJSON(w, http.StatusOK, rendered)
}

func (h *Handler) Create(w http.ResponseWriter, r *http.Request) {
	var req CreateDeploymentRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	cls, ok, err := h.store.GetCluster(r.Context(), req.ClusterID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "target cluster not found")
		return
	}

	var loadedPlan *store.DeploymentPlan
	if planID := strings.TrimSpace(req.PlanID); planID != "" {
		plan, found, err := h.store.GetDeploymentPlan(r.Context(), planID)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
		if !found || plan.ClusterID != cls.ID || time.Now().UTC().After(plan.ExpiresAt) {
			httpx.WriteError(w, http.StatusConflict, "plan_stale", "deployment plan is missing, expired, or targets a different cluster")
			return
		}
		if expected := strings.TrimSpace(req.ExpectedDigest); expected != "" && expected != plan.Digest {
			httpx.WriteError(w, http.StatusConflict, "plan_stale", "deployment plan digest does not match expectedDigest")
			return
		}
		loadedPlan = &plan
		if strings.TrimSpace(req.Model) == "" && strings.TrimSpace(plan.RequestJSON) != "" {
			var hydrated CreateDeploymentRequest
			if err := json.Unmarshal([]byte(plan.RequestJSON), &hydrated); err != nil {
				httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
				return
			}
			hydrated.ClusterID = cls.ID
			hydrated.PlanID = planID
			hydrated.ExpectedDigest = req.ExpectedDigest
			req = hydrated
		}
	}

	norm, err := normalizeDeploymentRequest(req)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	vol, err := resolveModelCacheVolume(r.Context(), h.store, cls.ID, req.ModelCacheVolumeID)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	req.ModelCacheVolume = vol

	// Serialize creations/deletions per cluster to prevent concurrent duplicate (clusterId, name) races.
	unlock := h.lockCluster(cls.ID)
	defer unlock()

	existing, err := h.store.ListDeployments(r.Context())
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	nameSlug := sanitizeDNS(norm.name)
	for _, d := range existing {
		if d.ClusterID != cls.ID {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(d.Name), norm.name) || (nameSlug != "" && sanitizeDNS(d.Name) == nameSlug) {
			httpx.WriteError(w, http.StatusConflict, "duplicate_deployment_name", fmt.Sprintf("deployment %q already exists in cluster %q", norm.name, cls.ID))
			return
		}
	}

	// Authoritative server-side VRAM/KV capacity validation before touching Kubernetes.
	gpuMemGiB := req.GPUMemoryGiB
	if gpuMemGiB == 0 {
		gpuMemGiB = inferClusterGPUMemoryGiB(r.Context(), h.k8s, cls.Kubeconfig)
	}
	capRes, err := EstimateCapacity(buildCapacityRequest(req, norm, gpuMemGiB))
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_capacity_request", err.Error())
		return
	}
	if !capRes.Valid {
		issues := collectCapacityIssues(capRes)
		httpx.WriteError(w, http.StatusUnprocessableEntity, "capacity_insufficient", strings.Join(issues, "; "))
		return
	}

	// Run placement preflight gate before creating a namespace or applying the CR.
	demands := roleDemandsFromNorm(norm)
	summaryReplicas, summaryTP := preflightSummaryCounts(demands, norm)
	preflight, err := h.k8s.CheckPlacementPreflight(r.Context(), cls.Kubeconfig, k8s.PlacementPreflightRequest{
		Replicas:           summaryReplicas,
		TensorParallelSize: summaryTP,
		RequireGPU:         true,
		RuntimeClassName:   req.RuntimeClassName,
		RoleDemands:        demands,
	})
	if err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "placement_preflight_error", err.Error())
		return
	}
	if preflight.FitsNow != nil && !*preflight.FitsNow {
		httpx.WriteError(w, http.StatusUnprocessableEntity, "placement_preflight_failed", preflight.FitReason)
		return
	}
	if preflight.FitsNow == nil {
		slog.Warn("deployment_preflight_unverified",
			"clusterId", cls.ID,
			"inventoryLevel", preflight.InventoryLevel,
			"reason", preflight.FitReason,
			"warnings", preflight.Warnings,
		)
	}

	req.Tolerations = preflight.AutoTolerations
	req.RuntimeClassName = preflight.ResolvedRuntimeClass
	rendered, err := RenderDynamoGraph(req, h.namespacePrefix)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}

	if loadedPlan != nil {
		currentDigest, err := ComputePlanDigest(req, rendered.Manifest)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "plan_digest_error", err.Error())
			return
		}
		if currentDigest != loadedPlan.Digest {
			httpx.WriteError(w, http.StatusConflict, "plan_stale", "deployment plan is stale: parameters or cluster state changed since plan creation")
			return
		}
	}

	depID := newID("dep")
	target := k8s.ClusterTarget{ID: cls.ID, Kubeconfig: cls.Kubeconfig}
	var claimedPool *k8s.NamespaceClaim
	if h.poolMode == config.NamespacePoolModePool {
		claim, err := h.k8s.AcquirePoolNamespace(r.Context(), cls.Kubeconfig, h.poolPrefix, cls.ID, depID, h.instanceID)
		if err != nil {
			httpx.WriteError(w, http.StatusBadGateway, "namespace_pool_error", redact.Sanitize(err.Error()))
			return
		}
		claimedPool = &claim
		rendered, err = RenderDynamoGraphInNamespace(req, claim.Namespace)
		if err != nil {
			_ = h.k8s.ReleasePoolNamespace(r.Context(), cls.Kubeconfig, claim)
			writeDeploymentError(w, err)
			return
		}
	}

	if err := h.k8s.ApplyManifest(r.Context(), target, rendered.Namespace, rendered.Manifest); err != nil {
		if claimedPool != nil {
			_ = h.k8s.DeleteDynamoDeployment(r.Context(), target, rendered.Namespace, "dynamo")
			_ = h.k8s.ReleasePoolNamespace(r.Context(), cls.Kubeconfig, *claimedPool)
		}
		httpx.WriteError(w, http.StatusBadGateway, "apply_failed", redact.Sanitize(err.Error()))
		return
	}

	status := "ready"
	if crStatus, err := h.k8s.GetDynamoDeployment(r.Context(), target, rendered.Namespace, "dynamo"); err == nil && crStatus.Phase != "" {
		status = crStatus.Phase
	}

	record := store.DeploymentRecord{
		ID:                 depID,
		Name:               norm.name,
		ClusterID:          cls.ID,
		Namespace:          rendered.Namespace,
		Model:              norm.model,
		Preset:             norm.preset,
		Engine:             norm.engine,
		Replicas:           norm.replicas,
		TensorPar:          norm.tp,
		Roles:              &norm.roles,
		Autoscaling:        norm.autoscaling,
		PlanID:             strings.TrimSpace(req.PlanID),
		ModelCacheVolumeID: norm.modelCacheVolumeID,
		Status:             status,
		EndpointURL:        rendered.EndpointURL,
		Manifest:           rendered.Manifest,
		CreatedAt:          time.Now().UTC(),
	}
	if err := h.store.SaveDeployment(r.Context(), record); err != nil {
		if claimedPool != nil {
			_ = h.k8s.DeleteDynamoDeployment(r.Context(), target, rendered.Namespace, "dynamo")
			_ = h.k8s.ReleasePoolNamespace(r.Context(), cls.Kubeconfig, *claimedPool)
		}
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if claimedPool != nil {
		h.setClaim(depID, *claimedPool)
	}
	resp := DeploymentCreateResponse{
		DeploymentRecord: record,
		Preflight:        &preflight,
		Capacity:         &capRes,
	}
	if len(preflight.Warnings) > 0 {
		resp.Warnings = preflight.Warnings
	}
	httpx.WriteJSON(w, http.StatusCreated, resp)
}

func preflightReplicaCount(preset string, replicas int) int {
	if preset == PresetDisaggregated {
		return replicas + 1
	}
	return replicas
}

func (h *Handler) Status(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	rec, ok, err := h.store.GetDeployment(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "deployment_not_found", "deployment not found")
		return
	}
	if rec.Status == "deleting" {
		httpx.WriteJSON(w, http.StatusOK, k8s.DynamoDeploymentStatus{
			Name:      "dynamo",
			Namespace: rec.Namespace,
			Phase:     "deleting",
			Ready:     false,
			Message:   "deployment teardown in progress",
		})
		return
	}
	if rec.Status == "delete_failed" {
		msg := h.getDeleteError(rec.ID)
		if msg == "" {
			msg = "deployment teardown failed"
		}
		httpx.WriteJSON(w, http.StatusOK, k8s.DynamoDeploymentStatus{
			Name:      "dynamo",
			Namespace: rec.Namespace,
			Phase:     "delete_failed",
			Ready:     false,
			Message:   msg,
		})
		return
	}
	cls, _, err := h.store.GetCluster(r.Context(), rec.ClusterID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	target := k8s.ClusterTarget{ID: rec.ClusterID, Kubeconfig: cls.Kubeconfig}
	crStatus, err := h.k8s.GetDynamoDeployment(r.Context(), target, rec.Namespace, "dynamo")
	if err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "status_failed", err.Error())
		return
	}
	if crStatus.Phase != "" && crStatus.Phase != rec.Status {
		rec.Status = crStatus.Phase
		_ = h.store.SaveDeployment(r.Context(), rec)
	}
	httpx.WriteJSON(w, http.StatusOK, crStatus)
}

func (h *Handler) Delete(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	initial, ok, err := h.store.GetDeployment(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "deployment_not_found", "deployment not found")
		return
	}

	unlock := h.lockCluster(initial.ClusterID)
	rec, ok, err := h.store.GetDeployment(r.Context(), id)
	if err != nil {
		unlock()
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		unlock()
		httpx.WriteError(w, http.StatusNotFound, "deployment_not_found", "deployment not found")
		return
	}
	if rec.Status == "deleting" {
		unlock()
		httpx.WriteJSON(w, http.StatusAccepted, DeleteDeploymentResponse{
			Deleted: false,
			ID:      id,
			Status:  "deleting",
			Message: "deployment teardown continuing in background",
		})
		return
	}

	cls, _, err := h.store.GetCluster(r.Context(), rec.ClusterID)
	if err != nil {
		unlock()
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}

	rec.Status = "deleting"
	if err := h.store.SaveDeployment(r.Context(), rec); err != nil {
		unlock()
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	h.clearDeleteError(id)

	var poolClaim *k8s.NamespaceClaim
	if h.isPoolNamespace(rec.Namespace) {
		if cached, found := h.getClaim(rec.ID); found {
			cp := cached
			poolClaim = &cp
		} else {
			poolClaim = &k8s.NamespaceClaim{
				Namespace:      rec.Namespace,
				LeaseName:      k8s.DefaultNamespaceClaimLeaseName,
				HolderIdentity: k8s.FormatHolderIdentity(h.instanceID, rec.ClusterID, rec.ID),
				ClusterID:      rec.ClusterID,
				DeploymentID:   rec.ID,
			}
		}
	}
	unlock()

	syncTimeout := h.currentDeleteSyncTimeout()
	bgTimeout := syncTimeout * 4
	if bgTimeout < 5*time.Minute {
		bgTimeout = 5 * time.Minute
	}
	target := k8s.ClusterTarget{ID: rec.ClusterID, Kubeconfig: cls.Kubeconfig}
	doneCh := make(chan error, 1)

	go func() {
		bgCtx, cancel := context.WithTimeout(context.Background(), bgTimeout)
		defer cancel()

		var teardownErr error
		if err := h.k8s.DeleteDynamoDeployment(bgCtx, target, rec.Namespace, "dynamo"); err != nil {
			teardownErr = fmt.Errorf("delete DynamoGraphDeployment %s/dynamo: %w", rec.Namespace, err)
		} else if poolClaim != nil {
			if err := h.k8s.ReleasePoolNamespace(bgCtx, cls.Kubeconfig, *poolClaim); err != nil {
				teardownErr = fmt.Errorf("release pool namespace %s: %w", rec.Namespace, err)
			}
		} else {
			if err := h.k8s.DeleteNamespace(bgCtx, target, rec.Namespace); err != nil {
				teardownErr = fmt.Errorf("delete namespace %s: %w", rec.Namespace, err)
			}
		}

		unlockDone := h.lockCluster(rec.ClusterID)
		defer unlockDone()

		if teardownErr != nil {
			redacted := redact.Sanitize(teardownErr.Error())
			h.setDeleteError(rec.ID, redacted)
			if cur, exists, getErr := h.store.GetDeployment(bgCtx, rec.ID); getErr == nil && exists {
				cur.Status = "delete_failed"
				_ = h.store.SaveDeployment(bgCtx, cur)
			}
			slog.Warn("deployment_teardown_failed",
				"deploymentId", rec.ID,
				"clusterId", rec.ClusterID,
				"namespace", rec.Namespace,
				"error", redacted,
			)
			doneCh <- errors.New(redacted)
			return
		}

		if _, err := h.store.DeleteDeployment(bgCtx, rec.ID); err != nil {
			redacted := redact.Sanitize(err.Error())
			h.setDeleteError(rec.ID, redacted)
			slog.Warn("deployment_store_delete_failed",
				"deploymentId", rec.ID,
				"error", redacted,
			)
			doneCh <- errors.New(redacted)
			return
		}
		h.clearClaim(rec.ID)
		h.clearDeleteError(rec.ID)
		doneCh <- nil
	}()

	timer := time.NewTimer(syncTimeout)
	defer timer.Stop()

	select {
	case teardownErr := <-doneCh:
		if teardownErr != nil {
			httpx.WriteError(w, http.StatusBadGateway, "cleanup_failed", teardownErr.Error())
			return
		}
		httpx.WriteJSON(w, http.StatusOK, DeleteDeploymentResponse{
			Deleted: true,
			ID:      id,
			Status:  "deleted",
		})
	case <-timer.C:
		httpx.WriteJSON(w, http.StatusAccepted, DeleteDeploymentResponse{
			Deleted: false,
			ID:      id,
			Status:  "deleting",
			Message: "deployment teardown continuing in background",
		})
	case <-r.Context().Done():
		// Client disconnected; background goroutine continues to completion.
	}
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

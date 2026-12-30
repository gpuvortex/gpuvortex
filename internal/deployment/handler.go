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

// ListDeployments returns all persisted deployments sorted newest-first.
func (h *Handler) ListDeployments(ctx context.Context) ([]store.DeploymentRecord, error) {
	items, err := h.store.ListDeployments(ctx)
	if err != nil {
		return nil, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if items == nil {
		items = []store.DeploymentRecord{}
	}
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	return items, nil
}

// GetDeployment fetches a single deployment record by ID.
func (h *Handler) GetDeployment(ctx context.Context, id string) (store.DeploymentRecord, error) {
	depID := strings.TrimSpace(id)
	if depID == "" {
		return store.DeploymentRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   "deployment_id",
			Message: "deployment_id is required",
			Hint:    "Call deployment_list to find a deployment ID.",
		}
	}
	rec, ok, err := h.store.GetDeployment(ctx, depID)
	if err != nil {
		return store.DeploymentRecord{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if !ok {
		return store.DeploymentRecord{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "deployment_not_found",
			Field:   "deployment_id",
			Message: "deployment not found",
			Hint:    "Call deployment_list to verify active deployment IDs.",
		}
	}
	return rec, nil
}

func (h *Handler) List(w http.ResponseWriter, r *http.Request) {
	items, err := h.ListDeployments(r.Context())
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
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

func requiresFrozenPlan(preset string) bool {
	return preset == PresetDisaggregated || preset == PresetWideEP
}

func planRequiredError(preset, field string) *APIError {
	label := "disaggregated (dynamo-disagg)"
	if preset == PresetWideEP {
		label = "Wide-EP (dynamo-wide-ep)"
	}
	if field == "expected_digest" {
		return &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "plan_required",
			Field:   "expected_digest",
			Message: label + " deployments require expected_digest matching the frozen plan",
			Hint:    "Pass plan_digest returned by deployment_plan as expected_digest.",
		}
	}
	return &APIError{
		Status:  http.StatusUnprocessableEntity,
		Code:    "plan_required",
		Field:   "plan_id",
		Message: label + " deployments require a frozen plan",
		Hint:    "Call deployment_plan first and pass plan_id and expected_digest to deployment_create.",
	}
}

// CreateDeployment validates, gates capacity/preflight/plan, locks per cluster, applies, and persists a deployment.
func (h *Handler) CreateDeployment(ctx context.Context, req CreateDeploymentRequest, opts CreateOptions) (DeploymentCreateResponse, error) {
	clusterID := strings.TrimSpace(req.ClusterID)
	if clusterID == "" {
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   "cluster_id",
			Message: "cluster_id is required",
			Hint:    "Call cluster_list to select a registered cluster ID.",
		}
	}
	cls, ok, err := h.store.GetCluster(ctx, clusterID)
	if err != nil {
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if !ok {
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "cluster_not_found",
			Field:   "cluster_id",
			Message: "target cluster not found",
			Hint:    "Call cluster_list to verify registered cluster IDs.",
		}
	}
	req.ClusterID = cls.ID

	if opts.RequirePlanForDisagg && requiresFrozenPlan(strings.TrimSpace(req.Preset)) {
		preset := strings.TrimSpace(req.Preset)
		if strings.TrimSpace(req.PlanID) == "" {
			return DeploymentCreateResponse{}, planRequiredError(preset, "plan_id")
		}
		if strings.TrimSpace(req.ExpectedDigest) == "" {
			return DeploymentCreateResponse{}, planRequiredError(preset, "expected_digest")
		}
	}

	var loadedPlan *store.DeploymentPlan
	if planID := strings.TrimSpace(req.PlanID); planID != "" {
		plan, found, err := h.store.GetDeploymentPlan(ctx, planID)
		if err != nil {
			return DeploymentCreateResponse{}, &APIError{
				Status:  http.StatusInternalServerError,
				Code:    "store_error",
				Message: err.Error(),
			}
		}
		if !found || plan.ClusterID != cls.ID || time.Now().UTC().After(plan.ExpiresAt) {
			return DeploymentCreateResponse{}, &APIError{
				Status:  http.StatusConflict,
				Code:    "plan_stale",
				Field:   "plan_id",
				Message: "deployment plan is missing, expired, or targets a different cluster",
				Hint:    "Call deployment_plan again to generate a fresh plan_id and plan_digest.",
			}
		}
		if expected := strings.TrimSpace(req.ExpectedDigest); expected != "" && expected != plan.Digest {
			return DeploymentCreateResponse{}, &APIError{
				Status:  http.StatusConflict,
				Code:    "plan_stale",
				Field:   "expected_digest",
				Message: "deployment plan digest does not match expectedDigest",
				Hint:    "Call deployment_plan again to generate a fresh plan_id and plan_digest.",
			}
		}
		loadedPlan = &plan
		if strings.TrimSpace(req.Model) == "" && strings.TrimSpace(plan.RequestJSON) != "" {
			origName := strings.TrimSpace(req.Name)
			origPreset := strings.TrimSpace(req.Preset)
			var hydrated CreateDeploymentRequest
			if err := json.Unmarshal([]byte(plan.RequestJSON), &hydrated); err != nil {
				return DeploymentCreateResponse{}, &APIError{
					Status:  http.StatusInternalServerError,
					Code:    "store_error",
					Message: err.Error(),
				}
			}
			hydrated.ClusterID = cls.ID
			hydrated.PlanID = planID
			hydrated.ExpectedDigest = req.ExpectedDigest
			if origName != "" {
				hydrated.Name = origName
			}
			if origPreset != "" {
				hydrated.Preset = origPreset
			}
			req = hydrated
		}
	}

	norm, err := normalizeDeploymentRequest(req)
	if err != nil {
		return DeploymentCreateResponse{}, err
	}
	if opts.RequirePlanForDisagg && requiresFrozenPlan(norm.preset) {
		if strings.TrimSpace(req.PlanID) == "" {
			return DeploymentCreateResponse{}, planRequiredError(norm.preset, "plan_id")
		}
		if strings.TrimSpace(req.ExpectedDigest) == "" {
			return DeploymentCreateResponse{}, planRequiredError(norm.preset, "expected_digest")
		}
	}
	vol, err := resolveModelCacheVolume(ctx, h.store, cls.ID, req.ModelCacheVolumeID)
	if err != nil {
		return DeploymentCreateResponse{}, err
	}
	req.ModelCacheVolume = vol

	// Serialize creations/deletions per cluster to prevent concurrent duplicate (clusterId, name) races.
	unlock := h.lockCluster(cls.ID)
	defer unlock()

	existing, err := h.store.ListDeployments(ctx)
	if err != nil {
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	nameSlug := sanitizeDNS(norm.name)
	for _, d := range existing {
		if d.ClusterID != cls.ID {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(d.Name), norm.name) || (nameSlug != "" && sanitizeDNS(d.Name) == nameSlug) {
			return DeploymentCreateResponse{}, &APIError{
				Status:  http.StatusConflict,
				Code:    "duplicate_deployment_name",
				Field:   "name",
				Message: fmt.Sprintf("deployment %q already exists in cluster %q", norm.name, cls.ID),
				Hint:    "Choose a different deployment name or inspect/delete the existing deployment referenced in conflict_state.",
				ConflictState: &ConflictInfo{
					ID:        d.ID,
					Name:      d.Name,
					Status:    d.Status,
					Namespace: d.Namespace,
				},
			}
		}
	}

	// Authoritative server-side VRAM/KV capacity validation before touching Kubernetes.
	gpuMemGiB, gpuSKU, _ := inferClusterGPUProfile(ctx, h.k8s, cls.Kubeconfig)
	if req.GPUMemoryGiB > 0 {
		gpuMemGiB = req.GPUMemoryGiB
	}
	capRes, err := EstimateCapacityWithCatalog(ctx, buildCapacityRequest(req, norm, gpuMemGiB, gpuSKU), h.store)
	if err != nil {
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_capacity_request",
			Message: err.Error(),
		}
	}
	if !capRes.Valid {
		issues := collectCapacityIssues(capRes)
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "capacity_insufficient",
			Field:   "roles",
			Message: strings.Join(issues, "; "),
			Hint:    strings.Join(capRes.Recommendations, "; "),
		}
	}

	// Run placement preflight gate before creating a namespace or applying the CR.
	demands := roleDemandsFromNorm(norm)
	summaryReplicas, summaryTP := preflightSummaryCounts(demands, norm)
	preflight, err := h.k8s.CheckPlacementPreflight(ctx, cls.Kubeconfig, k8s.PlacementPreflightRequest{
		Replicas:           summaryReplicas,
		TensorParallelSize: summaryTP,
		RequireGPU:         true,
		RuntimeClassName:   req.RuntimeClassName,
		RoleDemands:        demands,
	})
	if err != nil {
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "placement_preflight_error",
			Message: err.Error(),
		}
	}
	if preflight.FitsNow != nil && !*preflight.FitsNow {
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "placement_preflight_failed",
			Field:   "replicas",
			Message: preflight.FitReason,
			Hint:    "Run placement_probe or cluster_nodes_get to inspect healthy GPU capacity and adjust replicas or parallelism.",
		}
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
		return DeploymentCreateResponse{}, err
	}

	if loadedPlan != nil {
		currentDigest, err := ComputePlanDigest(req, rendered.Manifest)
		if err != nil {
			return DeploymentCreateResponse{}, &APIError{
				Status:  http.StatusInternalServerError,
				Code:    "plan_digest_error",
				Message: err.Error(),
			}
		}
		if currentDigest != loadedPlan.Digest {
			return DeploymentCreateResponse{}, &APIError{
				Status:  http.StatusConflict,
				Code:    "plan_stale",
				Field:   "expected_digest",
				Message: "deployment plan is stale: parameters or cluster state changed since plan creation",
				Hint:    "Call deployment_plan again to generate a fresh plan_id and plan_digest.",
			}
		}
	}

	depID := newID("dep")
	target := k8s.ClusterTarget{ID: cls.ID, Kubeconfig: cls.Kubeconfig}
	var claimedPool *k8s.NamespaceClaim
	if h.poolMode == config.NamespacePoolModePool {
		claim, err := h.k8s.AcquirePoolNamespace(ctx, cls.Kubeconfig, h.poolPrefix, cls.ID, depID, h.instanceID)
		if err != nil {
			return DeploymentCreateResponse{}, &APIError{
				Status:  http.StatusBadGateway,
				Code:    "namespace_pool_error",
				Message: redact.Sanitize(err.Error()),
			}
		}
		claimedPool = &claim
		rendered, err = RenderDynamoGraphInNamespace(req, claim.Namespace)
		if err != nil {
			_ = h.k8s.ReleasePoolNamespace(ctx, cls.Kubeconfig, claim)
			return DeploymentCreateResponse{}, err
		}
	}

	if err := h.k8s.ApplyManifest(ctx, target, rendered.Namespace, rendered.Manifest); err != nil {
		if claimedPool != nil {
			_ = h.k8s.DeleteDynamoDeployment(ctx, target, rendered.Namespace, "dynamo")
			_ = h.k8s.ReleasePoolNamespace(ctx, cls.Kubeconfig, *claimedPool)
		}
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "apply_failed",
			Message: redact.Sanitize(err.Error()),
		}
	}

	status := "ready"
	if crStatus, err := h.k8s.GetDynamoDeployment(ctx, target, rendered.Namespace, "dynamo"); err == nil && crStatus.Phase != "" {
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
	if err := h.store.SaveDeployment(ctx, record); err != nil {
		if claimedPool != nil {
			_ = h.k8s.DeleteDynamoDeployment(ctx, target, rendered.Namespace, "dynamo")
			_ = h.k8s.ReleasePoolNamespace(ctx, cls.Kubeconfig, *claimedPool)
		}
		return DeploymentCreateResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if claimedPool != nil {
		h.setClaim(depID, *claimedPool)
	}
	if loadedPlan != nil {
		updatedPlan := *loadedPlan
		updatedPlan.DeploymentID = record.ID
		updatedPlan.Status = "deploying"
		updatedPlan.UpdatedAt = time.Now().UTC().Format(time.RFC3339Nano)
		if _, err := h.store.UpdateDeploymentPlan(ctx, updatedPlan); err != nil {
			slog.Warn("deployment_plan_link_failed",
				"planId", loadedPlan.ID,
				"deploymentId", record.ID,
				"error", err.Error(),
			)
		}
	}
	resp := DeploymentCreateResponse{
		DeploymentRecord: record,
		Preflight:        &preflight,
		Capacity:         &capRes,
	}
	warnings := make([]string, 0, len(preflight.Warnings)+len(capRes.Warnings))
	warnings = append(warnings, preflight.Warnings...)
	warnings = append(warnings, capRes.Warnings...)
	if len(warnings) > 0 {
		resp.Warnings = warnings
	}
	return resp, nil
}

func (h *Handler) Create(w http.ResponseWriter, r *http.Request) {
	var req CreateDeploymentRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	resp, err := h.CreateDeployment(r.Context(), req, CreateOptions{RequirePlanForDisagg: false})
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, resp)
}

func preflightReplicaCount(preset string, replicas int) int {
	if preset == PresetDisaggregated {
		return replicas + 1
	}
	return replicas
}

// GetDeploymentStatus returns live CR phase and readiness for a deployment.
func (h *Handler) GetDeploymentStatus(ctx context.Context, id string) (k8s.DynamoDeploymentStatus, error) {
	rec, err := h.GetDeployment(ctx, id)
	if err != nil {
		return k8s.DynamoDeploymentStatus{}, err
	}
	if rec.Status == "deleting" {
		return k8s.DynamoDeploymentStatus{
			Name:      "dynamo",
			Namespace: rec.Namespace,
			Phase:     "deleting",
			Ready:     false,
			Message:   "deployment teardown in progress",
		}, nil
	}
	if rec.Status == "delete_failed" {
		msg := h.getDeleteError(rec.ID)
		if msg == "" {
			msg = "deployment teardown failed"
		}
		return k8s.DynamoDeploymentStatus{
			Name:      "dynamo",
			Namespace: rec.Namespace,
			Phase:     "delete_failed",
			Ready:     false,
			Message:   msg,
		}, nil
	}
	cls, _, err := h.store.GetCluster(ctx, rec.ClusterID)
	if err != nil {
		return k8s.DynamoDeploymentStatus{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	target := k8s.ClusterTarget{ID: rec.ClusterID, Kubeconfig: cls.Kubeconfig}
	crStatus, err := h.k8s.GetDynamoDeployment(ctx, target, rec.Namespace, "dynamo")
	if err != nil {
		return k8s.DynamoDeploymentStatus{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "status_failed",
			Message: err.Error(),
		}
	}
	if crStatus.Phase != "" && crStatus.Phase != rec.Status {
		rec.Status = crStatus.Phase
		_ = h.store.SaveDeployment(ctx, rec)
	}
	return crStatus, nil
}

func (h *Handler) Status(w http.ResponseWriter, r *http.Request) {
	crStatus, err := h.GetDeploymentStatus(r.Context(), r.PathValue("id"))
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, crStatus)
}

// DeleteDeployment performs concurrent-safe timeout-bounded teardown, returning 200 deleted or 202 deleting.
func (h *Handler) DeleteDeployment(ctx context.Context, id string) (DeleteDeploymentResponse, int, error) {
	initial, err := h.GetDeployment(ctx, id)
	if err != nil {
		return DeleteDeploymentResponse{}, 0, err
	}
	depID := initial.ID

	unlock := h.lockCluster(initial.ClusterID)
	rec, ok, err := h.store.GetDeployment(ctx, depID)
	if err != nil {
		unlock()
		return DeleteDeploymentResponse{}, 0, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if !ok {
		unlock()
		return DeleteDeploymentResponse{}, 0, &APIError{
			Status:  http.StatusNotFound,
			Code:    "deployment_not_found",
			Field:   "deployment_id",
			Message: "deployment not found",
			Hint:    "Call deployment_list to verify active deployment IDs.",
		}
	}
	if rec.Status == "deleting" {
		unlock()
		return DeleteDeploymentResponse{
			Deleted: false,
			ID:      depID,
			Status:  "deleting",
			Message: "deployment teardown continuing in background",
		}, http.StatusAccepted, nil
	}

	cls, _, err := h.store.GetCluster(ctx, rec.ClusterID)
	if err != nil {
		unlock()
		return DeleteDeploymentResponse{}, 0, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	rec.Status = "deleting"
	if err := h.store.SaveDeployment(ctx, rec); err != nil {
		unlock()
		return DeleteDeploymentResponse{}, 0, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	h.clearDeleteError(depID)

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
			return DeleteDeploymentResponse{}, 0, &APIError{
				Status:  http.StatusBadGateway,
				Code:    "cleanup_failed",
				Message: teardownErr.Error(),
			}
		}
		return DeleteDeploymentResponse{
			Deleted: true,
			ID:      depID,
			Status:  "deleted",
		}, http.StatusOK, nil
	case <-timer.C:
		return DeleteDeploymentResponse{
			Deleted: false,
			ID:      depID,
			Status:  "deleting",
			Message: "deployment teardown continuing in background",
		}, http.StatusAccepted, nil
	case <-ctx.Done():
		return DeleteDeploymentResponse{
			Deleted: false,
			ID:      depID,
			Status:  "deleting",
			Message: "deployment teardown continuing in background",
		}, http.StatusAccepted, ctx.Err()
	}
}

func (h *Handler) Delete(w http.ResponseWriter, r *http.Request) {
	resp, status, err := h.DeleteDeployment(r.Context(), r.PathValue("id"))
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return
		}
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, status, resp)
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

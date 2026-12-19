// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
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

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Handler serves Dynamo deployment endpoints.
type Handler struct {
	store           store.Store
	k8s             k8s.ClusterClient
	namespacePrefix string
	clusterLocksMu  sync.Mutex
	clusterLocks    map[string]*sync.Mutex
}

// NewHandler creates a deployment Handler.
func NewHandler(st store.Store, client k8s.ClusterClient, namespacePrefix string) *Handler {
	return &Handler{
		store:           st,
		k8s:             client,
		namespacePrefix: namespacePrefix,
		clusterLocks:    make(map[string]*sync.Mutex),
	}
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

	target := k8s.ClusterTarget{ID: cls.ID, Kubeconfig: cls.Kubeconfig}
	if err := h.k8s.ApplyManifest(r.Context(), target, rendered.Namespace, rendered.Manifest); err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "apply_failed", err.Error())
		return
	}

	status := "ready"
	if crStatus, err := h.k8s.GetDynamoDeployment(r.Context(), target, rendered.Namespace, "dynamo"); err == nil && crStatus.Phase != "" {
		status = crStatus.Phase
	}

	record := store.DeploymentRecord{
		ID:                 newID("dep"),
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
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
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
	rec, ok, err := h.store.GetDeployment(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "deployment_not_found", "deployment not found")
		return
	}
	unlock := h.lockCluster(rec.ClusterID)
	defer unlock()

	cls, _, err := h.store.GetCluster(r.Context(), rec.ClusterID)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	target := k8s.ClusterTarget{ID: rec.ClusterID, Kubeconfig: cls.Kubeconfig}
	_ = h.k8s.DeleteDynamoDeployment(r.Context(), target, rec.Namespace, "dynamo")
	if err := h.k8s.DeleteNamespace(r.Context(), target, rec.Namespace); err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "cleanup_failed", err.Error())
		return
	}
	if _, err := h.store.DeleteDeployment(r.Context(), id); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

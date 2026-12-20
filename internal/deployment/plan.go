// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

const planTTL = 30 * time.Minute

func roleDemandsFromNorm(norm normalizedDeployment) []k8s.RolePlacementDemand {
	demands := make([]k8s.RolePlacementDemand, 0, 2)
	if norm.preset == PresetDisaggregated {
		if norm.roles.Prefill != nil {
			demands = append(demands, k8s.RolePlacementDemand{
				Role:           "prefill",
				Replicas:       norm.roles.Prefill.Replicas,
				GPUsPerReplica: roleGPUsPerReplica(*norm.roles.Prefill),
			})
		}
		if norm.roles.Decode != nil {
			demands = append(demands, k8s.RolePlacementDemand{
				Role:           "decode",
				Replicas:       norm.roles.Decode.Replicas,
				GPUsPerReplica: roleGPUsPerReplica(*norm.roles.Decode),
			})
		}
		return demands
	}
	if norm.roles.Worker != nil {
		demands = append(demands, k8s.RolePlacementDemand{
			Role:           "worker",
			Replicas:       norm.roles.Worker.Replicas,
			GPUsPerReplica: roleGPUsPerReplica(*norm.roles.Worker),
		})
	}
	return demands
}

func preflightSummaryCounts(demands []k8s.RolePlacementDemand, norm normalizedDeployment) (int, int) {
	if len(demands) == 0 {
		return preflightReplicaCount(norm.preset, norm.replicas), norm.tp
	}
	totalPods := 0
	maxGPUs := 0
	for _, d := range demands {
		totalPods += d.Replicas
		if d.GPUsPerReplica > maxGPUs {
			maxGPUs = d.GPUsPerReplica
		}
	}
	if totalPods < 1 {
		totalPods = 1
	}
	if maxGPUs < 1 {
		maxGPUs = 1
	}
	return totalPods, maxGPUs
}

func inferClusterGPUMemoryGiB(ctx context.Context, client k8s.ClusterClient, kubeconfig string) float64 {
	nodes, _, err := client.InspectNodes(ctx, kubeconfig)
	if err != nil {
		return defaultGPUMemoryGiB
	}
	minGiB := 0.0
	for _, n := range nodes {
		if !n.Schedulable || n.AllocatableGPUs <= 0 {
			continue
		}
		mem := InferGPUMemoryGiBFromSKU(n.GPUSku)
		if mem > 0 && (minGiB == 0 || mem < minGiB) {
			minGiB = mem
		}
	}
	if minGiB > 0 {
		return minGiB
	}
	return defaultGPUMemoryGiB
}

func resolveModelCacheVolume(ctx context.Context, st store.Store, clusterID, volumeID string) (*store.VolumeRecord, error) {
	id := strings.TrimSpace(volumeID)
	if id == "" {
		return nil, nil
	}
	vol, ok, err := st.GetVolume(ctx, id)
	if err != nil {
		return nil, err
	}
	if !ok || (clusterID != "" && vol.ClusterID != clusterID) {
		return nil, &APIError{
			Status:  http.StatusNotFound,
			Code:    "volume_not_found",
			Message: "model cache volume not found on target cluster",
		}
	}
	return &vol, nil
}

func collectCapacityIssues(capRes CapacityEstimateResponse) []string {
	issues := make([]string, 0)
	for _, role := range capRes.Roles {
		issues = append(issues, role.Issues...)
	}
	return issues
}

func buildCapacityRequest(req CreateDeploymentRequest, norm normalizedDeployment, gpuMemGiB float64) CapacityEstimateRequest {
	return CapacityEstimateRequest{
		ClusterID:           req.ClusterID,
		Model:               norm.model,
		Preset:              norm.preset,
		Engine:              norm.engine,
		Quantization:        norm.quantization,
		ModelParamsBillions: req.ModelParamsBillions,
		GPUMemoryGiB:        gpuMemGiB,
		Replicas:            norm.replicas,
		TensorParallelSize:  norm.tp,
		Roles:               &norm.roles,
	}
}

func (h *Handler) EstimateCapacity(w http.ResponseWriter, r *http.Request) {
	var req CapacityEstimateRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	if clusterID := strings.TrimSpace(req.ClusterID); clusterID != "" && req.GPUMemoryGiB == 0 {
		cls, ok, err := h.store.GetCluster(r.Context(), clusterID)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
		if !ok {
			httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "target cluster not found")
			return
		}
		req.GPUMemoryGiB = inferClusterGPUMemoryGiB(r.Context(), h.k8s, cls.Kubeconfig)
	}
	res, err := EstimateCapacity(req)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_capacity_request", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusOK, res)
}

// PlanDeployment validates roles/capacity/evaluation mode, runs preflight, freezes and persists a 30m TTL plan.
func (h *Handler) PlanDeployment(ctx context.Context, req CreateDeploymentRequest) (DeploymentPlanResponse, error) {
	clusterID := strings.TrimSpace(req.ClusterID)
	if clusterID == "" {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   "cluster_id",
			Message: "cluster_id is required",
			Hint:    "Call cluster_list to select a registered cluster ID.",
		}
	}
	cls, ok, err := h.store.GetCluster(ctx, clusterID)
	if err != nil {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if !ok {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "cluster_not_found",
			Field:   "cluster_id",
			Message: "target cluster not found",
			Hint:    "Call cluster_list to verify registered cluster IDs.",
		}
	}
	req.ClusterID = cls.ID

	norm, err := normalizeDeploymentRequest(req)
	if err != nil {
		return DeploymentPlanResponse{}, err
	}
	vol, err := resolveModelCacheVolume(ctx, h.store, cls.ID, req.ModelCacheVolumeID)
	if err != nil {
		return DeploymentPlanResponse{}, err
	}
	req.ModelCacheVolume = vol

	gpuMemGiB := req.GPUMemoryGiB
	if gpuMemGiB == 0 {
		gpuMemGiB = inferClusterGPUMemoryGiB(ctx, h.k8s, cls.Kubeconfig)
	}
	capRes, err := EstimateCapacity(buildCapacityRequest(req, norm, gpuMemGiB))
	if err != nil {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_capacity_request",
			Message: err.Error(),
		}
	}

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
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "placement_preflight_error",
			Message: err.Error(),
		}
	}

	req.Tolerations = preflight.AutoTolerations
	req.RuntimeClassName = preflight.ResolvedRuntimeClass
	rendered, err := RenderDynamoGraph(req, h.namespacePrefix)
	if err != nil {
		return DeploymentPlanResponse{}, err
	}
	digest, err := ComputePlanDigest(req, rendered.Manifest)
	if err != nil {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "plan_digest_error",
			Message: err.Error(),
		}
	}

	storedReq := req
	storedReq.PlanID = ""
	storedReq.ExpectedDigest = ""
	storedReq.Tolerations = nil
	storedReq.ModelCacheVolume = nil
	reqJSON, err := json.Marshal(storedReq)
	if err != nil {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	preflightJSON, err := json.Marshal(preflight)
	if err != nil {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	capacityJSON, err := json.Marshal(capRes)
	if err != nil {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	now := time.Now().UTC()
	plan := store.DeploymentPlan{
		ID:            newID("pln"),
		ClusterID:     cls.ID,
		Digest:        digest,
		RequestJSON:   string(reqJSON),
		Manifest:      rendered.Manifest,
		PreflightJSON: string(preflightJSON),
		CapacityJSON:  string(capacityJSON),
		CreatedAt:     now,
		ExpiresAt:     now.Add(planTTL),
	}
	if err := h.store.CreateDeploymentPlan(ctx, plan); err != nil {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	warnings := make([]string, 0, len(preflight.Warnings)+2)
	warnings = append(warnings, preflight.Warnings...)
	if !capRes.Valid {
		warnings = append(warnings, collectCapacityIssues(capRes)...)
	}

	resp := DeploymentPlanResponse{
		PlanID:     plan.ID,
		PlanDigest: plan.Digest,
		ClusterID:  plan.ClusterID,
		Namespace:  rendered.Namespace,
		ExpiresAt:  plan.ExpiresAt,
		Capacity:   capRes,
		Preflight:  &preflight,
		Manifest:   rendered.Manifest,
	}
	if len(warnings) > 0 {
		resp.Warnings = warnings
	}
	return resp, nil
}

func (h *Handler) Plan(w http.ResponseWriter, r *http.Request) {
	var req CreateDeploymentRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	resp, err := h.PlanDeployment(r.Context(), req)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

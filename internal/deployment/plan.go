// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strconv"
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

func inferClusterGPUProfile(ctx context.Context, client k8s.ClusterClient, kubeconfig string) (float64, string, []string) {
	nodes, _, err := client.InspectNodes(ctx, kubeconfig)
	if err != nil {
		return defaultGPUMemoryGiB, "", nil
	}
	minGiB := 0.0
	firstSKU := ""
	firstNonHopperSKU := ""
	seenNonHopper := make(map[string]struct{})
	nonHopper := make([]string, 0)
	for _, n := range nodes {
		if !n.Schedulable || n.AllocatableGPUs <= 0 {
			continue
		}
		sku := strings.TrimSpace(n.GPUSku)
		if sku != "" {
			if firstSKU == "" {
				firstSKU = sku
			}
			if !IsHopperOrBlackwellSKU(sku) {
				if firstNonHopperSKU == "" {
					firstNonHopperSKU = sku
				}
				if _, exists := seenNonHopper[sku]; !exists {
					seenNonHopper[sku] = struct{}{}
					nonHopper = append(nonHopper, sku)
				}
			}
		}
		mem := InferGPUMemoryGiBFromSKU(sku)
		if mem > 0 && (minGiB == 0 || mem < minGiB) {
			minGiB = mem
		}
	}
	if minGiB == 0 {
		minGiB = defaultGPUMemoryGiB
	}
	selectedSKU := firstSKU
	if firstNonHopperSKU != "" {
		selectedSKU = firstNonHopperSKU
	}
	return minGiB, selectedSKU, nonHopper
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

func buildCapacityRequest(req CreateDeploymentRequest, norm normalizedDeployment, gpuMemGiB float64, gpuSKU string) CapacityEstimateRequest {
	resolvedSKU := strings.TrimSpace(req.GPUSku)
	if resolvedSKU == "" {
		resolvedSKU = strings.TrimSpace(gpuSKU)
	}
	return CapacityEstimateRequest{
		ClusterID:           req.ClusterID,
		Model:               norm.model,
		Preset:              norm.preset,
		Engine:              norm.engine,
		Quantization:        norm.quantization,
		ModelParamsBillions: req.ModelParamsBillions,
		GPUMemoryGiB:        gpuMemGiB,
		GPUSku:              resolvedSKU,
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
	if clusterID := strings.TrimSpace(req.ClusterID); clusterID != "" && (req.GPUMemoryGiB == 0 || strings.TrimSpace(req.GPUSku) == "") {
		cls, ok, err := h.store.GetCluster(r.Context(), clusterID)
		if err != nil {
			httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
			return
		}
		if !ok {
			httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "target cluster not found")
			return
		}
		minGiB, sku, _ := inferClusterGPUProfile(r.Context(), h.k8s, cls.Kubeconfig)
		if req.GPUMemoryGiB == 0 {
			req.GPUMemoryGiB = minGiB
		}
		if strings.TrimSpace(req.GPUSku) == "" {
			req.GPUSku = sku
		}
	}
	res, err := EstimateCapacityWithCatalog(r.Context(), req, h.store)
	if err != nil {
		var apiErr *APIError
		if errors.As(err, &apiErr) {
			writeDeploymentError(w, err)
			return
		}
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

	workloadJSON, err := normalizePlanJSONObject(req.Workload, "workload")
	if err != nil {
		return DeploymentPlanResponse{}, err
	}
	candidatesJSON, err := normalizePlanJSONArray(req.Candidates, "candidates")
	if err != nil {
		return DeploymentPlanResponse{}, err
	}

	norm, err := normalizeDeploymentRequest(req)
	if err != nil {
		return DeploymentPlanResponse{}, err
	}
	vol, err := resolveModelCacheVolume(ctx, h.store, cls.ID, req.ModelCacheVolumeID)
	if err != nil {
		return DeploymentPlanResponse{}, err
	}
	req.ModelCacheVolume = vol

	gpuMemGiB, gpuSKU, _ := inferClusterGPUProfile(ctx, h.k8s, cls.Kubeconfig)
	if req.GPUMemoryGiB > 0 {
		gpuMemGiB = req.GPUMemoryGiB
	}
	capRes, err := EstimateCapacityWithCatalog(ctx, buildCapacityRequest(req, norm, gpuMemGiB, gpuSKU), h.store)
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
	storedReq.EstimateRunID = ""
	storedReq.Workload = nil
	storedReq.Candidates = nil
	storedReq.SelectedCandidateID = ""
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
		ID:                  newID("pln"),
		ClusterID:           cls.ID,
		Name:                norm.name,
		Status:              "planned",
		EstimateRunID:       strings.TrimSpace(req.EstimateRunID),
		Digest:              digest,
		RequestJSON:         string(reqJSON),
		Manifest:            rendered.Manifest,
		PreflightJSON:       string(preflightJSON),
		CapacityJSON:        string(capacityJSON),
		WorkloadJSON:        workloadJSON,
		CandidatesJSON:      candidatesJSON,
		SelectedCandidateID: strings.TrimSpace(req.SelectedCandidateID),
		CreatedAt:           now,
		ExpiresAt:           now.Add(planTTL),
		UpdatedAt:           now.Format(time.RFC3339Nano),
	}
	if err := h.store.CreateDeploymentPlan(ctx, plan); err != nil {
		return DeploymentPlanResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	warnings := make([]string, 0, len(preflight.Warnings)+len(capRes.Warnings)+2)
	warnings = append(warnings, preflight.Warnings...)
	warnings = append(warnings, capRes.Warnings...)
	if !capRes.Valid {
		warnings = append(warnings, collectCapacityIssues(capRes)...)
	}

	resp := DeploymentPlanResponse{
		PlanID:              plan.ID,
		PlanDigest:          plan.Digest,
		ClusterID:           plan.ClusterID,
		Namespace:           rendered.Namespace,
		Name:                plan.Name,
		Status:              plan.Status,
		EstimateRunID:       plan.EstimateRunID,
		SelectedCandidateID: plan.SelectedCandidateID,
		CreatedAt:           plan.CreatedAt,
		ExpiresAt:           plan.ExpiresAt,
		Capacity:            capRes,
		Preflight:           &preflight,
		Manifest:            rendered.Manifest,
	}
	if len(warnings) > 0 {
		resp.Warnings = warnings
	}
	return resp, nil
}

func normalizePlanJSONObject(raw json.RawMessage, field string) (string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return "{}", nil
	}
	if !json.Valid(trimmed) || trimmed[0] != '{' {
		return "", &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   field,
			Message: field + " must be a JSON object",
		}
	}
	var compacted bytes.Buffer
	if err := json.Compact(&compacted, trimmed); err != nil {
		return "", &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   field,
			Message: field + " must be a valid JSON object",
		}
	}
	return compacted.String(), nil
}

func normalizePlanJSONArray(raw json.RawMessage, field string) (string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return "[]", nil
	}
	if !json.Valid(trimmed) || trimmed[0] != '[' {
		return "", &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   field,
			Message: field + " must be a JSON array",
		}
	}
	var compacted bytes.Buffer
	if err := json.Compact(&compacted, trimmed); err != nil {
		return "", &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   field,
			Message: field + " must be a valid JSON array",
		}
	}
	return compacted.String(), nil
}

// ProjectPlanStatus derives a plan's effective read-time status from its linked deployment status and TTL.
func ProjectPlanStatus(plan DeploymentPlan, depStatuses map[string]string, now time.Time) (effectiveStatus string, deploymentStatus string, isTerminal bool) {
	if depID := strings.TrimSpace(plan.DeploymentID); depID != "" {
		rawStatus, ok := depStatuses[depID]
		if !ok {
			return "deleted", "", true
		}
		depStatus := strings.TrimSpace(rawStatus)
		switch strings.ToLower(depStatus) {
		case "ready", "running":
			return "succeeded", depStatus, true
		case "failed":
			return "failed", depStatus, true
		case "deleting":
			return "deleting", depStatus, false
		case "delete_failed":
			return "delete_failed", depStatus, true
		default:
			return "deploying", depStatus, false
		}
	}
	if now.IsZero() {
		now = time.Now().UTC()
	}
	if !plan.ExpiresAt.IsZero() && now.After(plan.ExpiresAt) {
		return "expired", "", true
	}
	return "planned", "", false
}

func buildDeploymentPlanSummary(plan DeploymentPlan, depStatuses map[string]string, now time.Time) DeploymentPlanSummary {
	effectiveStatus, depStatus, isTerminal := ProjectPlanStatus(plan, depStatuses, now)
	storedStatus := strings.TrimSpace(plan.Status)
	if storedStatus == "" {
		storedStatus = "planned"
	}
	summary := DeploymentPlanSummary{
		ID:                  plan.ID,
		Name:                plan.Name,
		ClusterID:           plan.ClusterID,
		Digest:              plan.Digest,
		Status:              effectiveStatus,
		StoredStatus:        storedStatus,
		DeploymentID:        plan.DeploymentID,
		DeploymentStatus:    depStatus,
		IsTerminal:          isTerminal,
		EstimateRunID:       plan.EstimateRunID,
		SelectedCandidateID: plan.SelectedCandidateID,
		CreatedAt:           plan.CreatedAt,
		ExpiresAt:           plan.ExpiresAt,
		UpdatedAt:           plan.UpdatedAt,
	}
	if trimmed := strings.TrimSpace(plan.RequestJSON); trimmed != "" && trimmed != "{}" && trimmed != "null" {
		var meta struct {
			Model  string `json:"model"`
			Preset string `json:"preset"`
			Engine string `json:"engine"`
		}
		if err := json.Unmarshal([]byte(trimmed), &meta); err == nil {
			summary.Model = meta.Model
			summary.Preset = meta.Preset
			summary.Engine = meta.Engine
		}
	}
	return summary
}

func buildDeploymentPlanDetail(plan DeploymentPlan, depStatuses map[string]string, now time.Time, includeManifest bool) DeploymentPlanDetail {
	detail := DeploymentPlanDetail{
		DeploymentPlanSummary: buildDeploymentPlanSummary(plan, depStatuses, now),
		RequestJSON:           plan.RequestJSON,
		PreflightJSON:         plan.PreflightJSON,
		CapacityJSON:          plan.CapacityJSON,
		WorkloadJSON:          plan.WorkloadJSON,
		CandidatesJSON:        plan.CandidatesJSON,
	}
	if includeManifest {
		detail.Manifest = plan.Manifest
	}
	if trimmed := strings.TrimSpace(plan.RequestJSON); trimmed != "" && trimmed != "{}" && trimmed != "null" {
		var req CreateDeploymentRequest
		if err := json.Unmarshal([]byte(trimmed), &req); err == nil {
			detail.Request = &req
		}
	}
	if trimmed := strings.TrimSpace(plan.PreflightJSON); trimmed != "" && trimmed != "{}" && trimmed != "null" {
		var pf k8s.PlacementPreflightResult
		if err := json.Unmarshal([]byte(trimmed), &pf); err == nil {
			detail.Preflight = &pf
		}
	}
	if trimmed := strings.TrimSpace(plan.CapacityJSON); trimmed != "" && trimmed != "{}" && trimmed != "null" {
		var capRes CapacityEstimateResponse
		if err := json.Unmarshal([]byte(trimmed), &capRes); err == nil {
			detail.Capacity = &capRes
		}
	}
	if trimmed := strings.TrimSpace(plan.WorkloadJSON); trimmed != "" && json.Valid([]byte(trimmed)) {
		detail.Workload = json.RawMessage(trimmed)
	}
	if trimmed := strings.TrimSpace(plan.CandidatesJSON); trimmed != "" && json.Valid([]byte(trimmed)) {
		detail.Candidates = json.RawMessage(trimmed)
	}
	return detail
}

// ListDeploymentPlans returns saved deployment plans ordered newest-first with read-time projected status.
func (h *Handler) ListDeploymentPlans(ctx context.Context, clusterID string, limit int) ([]DeploymentPlanSummary, error) {
	plans, err := h.store.ListDeploymentPlans(ctx, strings.TrimSpace(clusterID), limit)
	if err != nil {
		return nil, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	depIDs := make([]string, 0, len(plans))
	for _, p := range plans {
		if id := strings.TrimSpace(p.DeploymentID); id != "" {
			depIDs = append(depIDs, id)
		}
	}
	var depStatuses map[string]string
	if len(depIDs) > 0 {
		depStatuses, err = h.store.GetDeploymentStatusesByIDs(ctx, depIDs)
		if err != nil {
			return nil, &APIError{
				Status:  http.StatusInternalServerError,
				Code:    "store_error",
				Message: err.Error(),
			}
		}
	}
	now := time.Now().UTC()
	items := make([]DeploymentPlanSummary, 0, len(plans))
	for _, p := range plans {
		items = append(items, buildDeploymentPlanSummary(p, depStatuses, now))
	}
	return items, nil
}

// GetDeploymentPlan fetches one saved deployment plan with read-time projected status and optional manifest inclusion.
func (h *Handler) GetDeploymentPlan(ctx context.Context, id string, includeManifest bool) (DeploymentPlanDetail, error) {
	planID := strings.TrimSpace(id)
	if planID == "" {
		return DeploymentPlanDetail{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   "plan_id",
			Message: "plan_id is required",
			Hint:    "Call deployment_plan_list to find a saved plan ID.",
		}
	}
	plan, found, err := h.store.GetDeploymentPlan(ctx, planID)
	if err != nil {
		return DeploymentPlanDetail{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if !found {
		return DeploymentPlanDetail{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "deployment_plan_not_found",
			Field:   "plan_id",
			Message: "deployment plan not found",
			Hint:    "Call deployment_plan_list to verify saved plan IDs.",
		}
	}
	var depStatuses map[string]string
	if depID := strings.TrimSpace(plan.DeploymentID); depID != "" {
		depStatuses, err = h.store.GetDeploymentStatusesByIDs(ctx, []string{depID})
		if err != nil {
			return DeploymentPlanDetail{}, &APIError{
				Status:  http.StatusInternalServerError,
				Code:    "store_error",
				Message: err.Error(),
			}
		}
	}
	return buildDeploymentPlanDetail(plan, depStatuses, time.Now().UTC(), includeManifest), nil
}

func (h *Handler) ListPlans(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	clusterID := strings.TrimSpace(q.Get("clusterId"))
	if clusterID == "" {
		clusterID = strings.TrimSpace(q.Get("cluster_id"))
	}
	limit := 0
	if raw := strings.TrimSpace(q.Get("limit")); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed < 0 {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_request", "limit must be a non-negative integer")
			return
		}
		limit = parsed
	}
	items, err := h.ListDeploymentPlans(r.Context(), clusterID, limit)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

func (h *Handler) GetPlan(w http.ResponseWriter, r *http.Request) {
	detail, err := h.GetDeploymentPlan(r.Context(), r.PathValue("id"), true)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, detail)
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

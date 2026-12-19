// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package cluster

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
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

func writeClusterError(w http.ResponseWriter, err error) {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		httpx.WriteError(w, apiErr.Status, apiErr.Code, apiErr.Message)
		return
	}
	httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
}

// ListClusters returns all registered clusters sorted newest-first.
func (h *Handler) ListClusters(ctx context.Context) ([]store.ClusterRecord, error) {
	items, err := h.store.ListClusters(ctx)
	if err != nil {
		return nil, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if items == nil {
		items = []store.ClusterRecord{}
	}
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	return items, nil
}

// GetCluster fetches a single registered cluster by ID.
func (h *Handler) GetCluster(ctx context.Context, id string) (store.ClusterRecord, error) {
	clusterID := strings.TrimSpace(id)
	if clusterID == "" {
		return store.ClusterRecord{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_argument",
			Field:   "cluster_id",
			Message: "cluster_id is required",
			Hint:    "Call cluster_list to find a registered cluster ID.",
		}
	}
	c, ok, err := h.store.GetCluster(ctx, clusterID)
	if err != nil {
		return store.ClusterRecord{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}
	if !ok {
		return store.ClusterRecord{}, &APIError{
			Status:  http.StatusNotFound,
			Code:    "cluster_not_found",
			Field:   "cluster_id",
			Message: "cluster not found",
			Hint:    "Call cluster_list to verify registered cluster IDs.",
		}
	}
	return c, nil
}

// GetClusterNodes inspects live node health, pressure conditions, taints, and RuntimeClasses with graceful 403 degradation.
func (h *Handler) GetClusterNodes(ctx context.Context, id string) (ClusterNodesResponse, error) {
	cls, err := h.GetCluster(ctx, id)
	if err != nil {
		return ClusterNodesResponse{}, err
	}
	nodes, summary, err := h.k8s.InspectNodes(ctx, cls.Kubeconfig)
	if err != nil {
		if k8s.IsForbiddenError(err) {
			warnings := []string{"node health and taint discovery restricted by Kubernetes RBAC (403 Forbidden)"}
			summary = h.unverifiedNodeSummary(ctx, cls.Kubeconfig, warnings)
			return ClusterNodesResponse{
				ClusterID:      cls.ID,
				InventoryLevel: k8s.InventoryUnverified,
				Summary:        summary,
				Nodes:          []k8s.NodeInfo{},
				Warnings:       summary.Warnings,
			}, nil
		}
		return ClusterNodesResponse{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "node_inspection_failed",
			Message: err.Error(),
		}
	}
	if nodes == nil {
		nodes = []k8s.NodeInfo{}
	}
	return ClusterNodesResponse{
		ClusterID:      cls.ID,
		InventoryLevel: k8s.InventoryVerified,
		Summary:        summary,
		Nodes:          nodes,
		Warnings:       summary.Warnings,
	}, nil
}

// RunPlacementProbe executes placement preflight checks against a registered cluster.
func (h *Handler) RunPlacementProbe(ctx context.Context, id string, req k8s.PlacementPreflightRequest) (k8s.PlacementPreflightResult, error) {
	cls, err := h.GetCluster(ctx, id)
	if err != nil {
		return k8s.PlacementPreflightResult{}, err
	}
	result, err := h.k8s.CheckPlacementPreflight(ctx, cls.Kubeconfig, req)
	if err != nil {
		return k8s.PlacementPreflightResult{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "placement_probe_failed",
			Message: err.Error(),
		}
	}
	return result, nil
}

func (h *Handler) List(w http.ResponseWriter, r *http.Request) {
	items, err := h.ListClusters(r.Context())
	if err != nil {
		writeClusterError(w, err)
		return
	}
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
	inventoryLevel := k8s.InventoryVerified
	warnings := make([]string, 0)

	gpus, err := h.k8s.DiscoverGPUs(r.Context(), target)
	if err != nil {
		if k8s.IsForbiddenError(err) {
			inventoryLevel = k8s.InventoryUnverified
			gpus = []k8s.GPUGroup{}
			warnings = append(warnings, "GPU node discovery restricted by Kubernetes RBAC (403 Forbidden)")
		} else {
			httpx.WriteError(w, http.StatusBadGateway, "gpu_discovery_failed", err.Error())
			return
		}
	}

	_, summary, err := h.k8s.InspectNodes(r.Context(), req.Kubeconfig)
	if err != nil {
		if k8s.IsForbiddenError(err) {
			inventoryLevel = k8s.InventoryUnverified
			warnings = append(warnings, "node health and taint discovery restricted by Kubernetes RBAC (403 Forbidden)")
			summary = h.unverifiedNodeSummary(r.Context(), req.Kubeconfig, warnings)
		} else {
			httpx.WriteError(w, http.StatusBadGateway, "node_inspection_failed", err.Error())
			return
		}
	} else {
		warnings = append(warnings, summary.Warnings...)
	}
	warnings = dedupeStrings(warnings)
	summary.Warnings = dedupeStrings(summary.Warnings)

	record := store.ClusterRecord{
		ID:             id,
		Name:           name,
		Description:    strings.TrimSpace(req.Description),
		KubeconfigSet:  strings.TrimSpace(req.Kubeconfig) != "",
		Kubeconfig:     req.Kubeconfig,
		Ready:          health.Healthy,
		K8sVersion:     health.Version,
		InventoryLevel: inventoryLevel,
		GPUs:           gpus,
		NodeSummary:    summary,
		Warnings:       warnings,
		CreatedAt:      time.Now().UTC(),
	}
	if err := h.store.SaveCluster(r.Context(), record); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, record)
}

func (h *Handler) Get(w http.ResponseWriter, r *http.Request) {
	c, err := h.GetCluster(r.Context(), r.PathValue("id"))
	if err != nil {
		writeClusterError(w, err)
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

func (h *Handler) Nodes(w http.ResponseWriter, r *http.Request) {
	resp, err := h.GetClusterNodes(r.Context(), r.PathValue("id"))
	if err != nil {
		writeClusterError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func (h *Handler) PlacementProbe(w http.ResponseWriter, r *http.Request) {
	var req k8s.PlacementPreflightRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	result, err := h.RunPlacementProbe(r.Context(), r.PathValue("id"), req)
	if err != nil {
		writeClusterError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, result)
}

func (h *Handler) unverifiedNodeSummary(ctx context.Context, kubeconfig string, baseWarnings []string) k8s.ClusterNodeSummary {
	warnings := append([]string{}, baseWarnings...)
	rcStatus := k8s.InventoryVerified
	rcs, err := h.k8s.ListRuntimeClasses(ctx, kubeconfig)
	if err != nil {
		rcs = []string{}
		rcStatus = k8s.InventoryUnverified
		if k8s.IsForbiddenError(err) {
			warnings = append(warnings, "RuntimeClass discovery restricted by Kubernetes RBAC (403 Forbidden)")
		} else {
			warnings = append(warnings, fmt.Sprintf("RuntimeClass discovery unavailable: %v", err))
		}
	}
	sort.Strings(rcs)
	return k8s.ClusterNodeSummary{
		CommonStaticTaints: []k8s.NodeTaint{},
		RuntimeClasses:     rcs,
		RuntimeClassStatus: rcStatus,
		Warnings:           dedupeStrings(warnings),
	}
}

func dedupeStrings(items []string) []string {
	if len(items) == 0 {
		return []string{}
	}
	seen := make(map[string]struct{}, len(items))
	out := make([]string, 0, len(items))
	for _, item := range items {
		trimmed := strings.TrimSpace(item)
		if trimmed == "" {
			continue
		}
		if _, ok := seen[trimmed]; ok {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	return out
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

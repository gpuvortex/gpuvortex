// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"crypto/rand"
	"encoding/hex"
	"log/slog"
	"net/http"
	"sort"
	"strings"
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
}

// NewHandler creates a deployment Handler.
func NewHandler(st store.Store, client k8s.ClusterClient, namespacePrefix string) *Handler {
	return &Handler{store: st, k8s: client, namespacePrefix: namespacePrefix}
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
		httpx.WriteError(w, http.StatusBadRequest, "invalid_deployment", err.Error())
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
		res, err := h.k8s.CheckPlacementPreflight(r.Context(), cls.Kubeconfig, k8s.PlacementPreflightRequest{
			Replicas:           preflightReplicaCount(norm.preset, norm.replicas),
			TensorParallelSize: norm.tp,
			RequireGPU:         true,
			RuntimeClassName:   req.RuntimeClassName,
		})
		if err != nil {
			httpx.WriteError(w, http.StatusBadGateway, "placement_preflight_error", err.Error())
			return
		}
		req.Tolerations = res.AutoTolerations
		req.RuntimeClassName = res.ResolvedRuntimeClass
		preflight = &res
	}

	rendered, err := RenderDynamoGraph(req, h.namespacePrefix)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_deployment", err.Error())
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
	norm, err := normalizeDeploymentRequest(req)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_deployment", err.Error())
		return
	}

	// Run placement preflight gate before creating a namespace or applying the CR.
	preflight, err := h.k8s.CheckPlacementPreflight(r.Context(), cls.Kubeconfig, k8s.PlacementPreflightRequest{
		Replicas:           preflightReplicaCount(norm.preset, norm.replicas),
		TensorParallelSize: norm.tp,
		RequireGPU:         true,
		RuntimeClassName:   req.RuntimeClassName,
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
		httpx.WriteError(w, http.StatusBadRequest, "invalid_deployment", err.Error())
		return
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

	name := strings.TrimSpace(req.Name)
	if name == "" {
		name = norm.model
	}

	record := store.DeploymentRecord{
		ID:          newID("dep"),
		Name:        name,
		ClusterID:   req.ClusterID,
		Namespace:   rendered.Namespace,
		Model:       norm.model,
		Preset:      norm.preset,
		Engine:      norm.engine,
		Replicas:    norm.replicas,
		TensorPar:   norm.tp,
		Status:      status,
		EndpointURL: rendered.EndpointURL,
		Manifest:    rendered.Manifest,
		CreatedAt:   time.Now().UTC(),
	}
	if err := h.store.SaveDeployment(r.Context(), record); err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	resp := DeploymentCreateResponse{
		DeploymentRecord: record,
		Preflight:        &preflight,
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

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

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

// Handler serves Dynamo deployment endpoints.
type Handler struct {
	store           *store.MemoryStore
	k8s             k8s.ClusterClient
	namespacePrefix string
}

// NewHandler creates a deployment Handler.
func NewHandler(st *store.MemoryStore, client k8s.ClusterClient, namespacePrefix string) *Handler {
	return &Handler{store: st, k8s: client, namespacePrefix: namespacePrefix}
}

func (h *Handler) List(w http.ResponseWriter, _ *http.Request) {
	items := h.store.ListDeployments()
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

func (h *Handler) Preview(w http.ResponseWriter, r *http.Request) {
	var req CreateDeploymentRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	rendered, err := RenderDynamoGraph(req, h.namespacePrefix)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_deployment", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusOK, rendered)
}

func (h *Handler) Create(w http.ResponseWriter, r *http.Request) {
	var req CreateDeploymentRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	if _, ok := h.store.GetCluster(req.ClusterID); !ok {
		httpx.WriteError(w, http.StatusNotFound, "cluster_not_found", "target cluster not found")
		return
	}
	rendered, err := RenderDynamoGraph(req, h.namespacePrefix)
	if err != nil {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_deployment", err.Error())
		return
	}
	if err := h.k8s.ApplyManifest(r.Context(), req.ClusterID, rendered.Namespace, rendered.Manifest); err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "apply_failed", err.Error())
		return
	}

	preset := req.Preset
	if preset == "" {
		preset = PresetAggregated
	}
	engine := req.Engine
	if engine == "" {
		engine = EngineVLLM
	}
	replicas := req.Replicas
	if replicas <= 0 {
		replicas = 1
	}
	tp := req.TensorParallelSize
	if tp <= 0 {
		tp = 1
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		name = strings.TrimSpace(req.Model)
	}

	record := store.DeploymentRecord{
		ID:          newID("dep"),
		Name:        name,
		ClusterID:   req.ClusterID,
		Namespace:   rendered.Namespace,
		Model:       strings.TrimSpace(req.Model),
		Preset:      preset,
		Engine:      engine,
		Replicas:    replicas,
		TensorPar:   tp,
		Status:      "ready",
		EndpointURL: rendered.EndpointURL,
		Manifest:    rendered.Manifest,
		CreatedAt:   time.Now().UTC(),
	}
	h.store.SaveDeployment(record)
	httpx.WriteJSON(w, http.StatusCreated, record)
}

func (h *Handler) Delete(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	rec, ok := h.store.GetDeployment(id)
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "deployment_not_found", "deployment not found")
		return
	}
	if err := h.k8s.DeleteNamespace(r.Context(), rec.ClusterID, rec.Namespace); err != nil {
		httpx.WriteError(w, http.StatusBadGateway, "cleanup_failed", err.Error())
		return
	}
	h.store.DeleteDeployment(id)
	httpx.WriteJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func newID(prefix string) string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return prefix + "-" + hex.EncodeToString(buf)
}

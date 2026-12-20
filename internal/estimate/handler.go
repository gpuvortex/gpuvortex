// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package estimate

import (
	"errors"
	"net/http"
	"strconv"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/redact"
)

// Handler serves AISimulate estimate, recommendation, and run history endpoints.
type Handler struct {
	svc *Service
}

// NewHandler creates an estimate HTTP Handler backed by svc.
func NewHandler(svc *Service) *Handler {
	return &Handler{svc: svc}
}

func (h *Handler) Status(w http.ResponseWriter, r *http.Request) {
	httpx.WriteJSON(w, http.StatusOK, h.svc.Status(r.Context()))
}

func (h *Handler) Support(w http.ResponseWriter, r *http.Request) {
	var req SupportRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	resp, err := h.svc.Support(r.Context(), req)
	if err != nil {
		writeEstimateError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func (h *Handler) Replay(w http.ResponseWriter, r *http.Request) {
	var req ReplayRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	resp, err := h.svc.Replay(r.Context(), req)
	if err != nil {
		writeEstimateError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func (h *Handler) Recommend(w http.ResponseWriter, r *http.Request) {
	var req RecommendRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	resp, err := h.svc.Recommend(r.Context(), req)
	if err != nil {
		writeEstimateError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

func (h *Handler) ListRuns(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	limit := 0
	if raw := strings.TrimSpace(q.Get("limit")); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed < 0 {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_request", "limit must be a non-negative integer")
			return
		}
		limit = parsed
	}
	runs, err := h.svc.ListRuns(r.Context(), q.Get("kind"), q.Get("clusterId"), limit)
	if err != nil {
		writeEstimateError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": runs})
}

func (h *Handler) GetRun(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimSpace(r.PathValue("id"))
	run, ok, err := h.svc.GetRun(r.Context(), id)
	if err != nil {
		writeEstimateError(w, err)
		return
	}
	if !ok {
		httpx.WriteError(w, http.StatusNotFound, "estimate_run_not_found", "estimate run not found")
		return
	}
	httpx.WriteJSON(w, http.StatusOK, run)
}

func writeEstimateError(w http.ResponseWriter, err error) {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		httpx.WriteError(w, apiErr.Status, apiErr.Code, redact.Sanitize(apiErr.Message))
		return
	}
	httpx.WriteError(w, http.StatusInternalServerError, "estimate_error", redact.Sanitize(err.Error()))
}

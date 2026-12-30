// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package catalog

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Handler serves custom model catalog CRUD endpoints.
type Handler struct {
	store store.Store
}

// NewHandler creates a catalog Handler backed by st.
func NewHandler(st store.Store) *Handler {
	return &Handler{store: st}
}

func (h *Handler) List(w http.ResponseWriter, r *http.Request) {
	items, err := h.store.ListModelCatalogEntries(r.Context())
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if items == nil {
		items = []store.ModelCatalogEntry{}
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

func (h *Handler) Create(w http.ResponseWriter, r *http.Request) {
	var req UpsertModelCatalogRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	entry, err := validateAndNormalize(req)
	if err != nil {
		writeAPIError(w, err)
		return
	}
	now := time.Now().UTC()
	entry.ID = newCatalogID()
	entry.CreatedAt = now
	entry.UpdatedAt = now

	created, err := h.store.CreateModelCatalogEntry(r.Context(), entry)
	if err != nil {
		if errors.Is(err, store.ErrDuplicateRepoID) {
			httpx.WriteError(w, http.StatusConflict, "duplicate_repo_id", err.Error())
			return
		}
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, created)
}

func (h *Handler) Update(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimSpace(r.PathValue("id"))
	if id == "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_id", "catalog entry id is required")
		return
	}
	var req UpsertModelCatalogRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	entry, err := validateAndNormalize(req)
	if err != nil {
		writeAPIError(w, err)
		return
	}
	entry.ID = id
	entry.UpdatedAt = time.Now().UTC()

	updated, found, err := h.store.UpdateModelCatalogEntry(r.Context(), entry)
	if err != nil {
		if errors.Is(err, store.ErrDuplicateRepoID) {
			httpx.WriteError(w, http.StatusConflict, "duplicate_repo_id", err.Error())
			return
		}
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !found {
		httpx.WriteError(w, http.StatusNotFound, "catalog_entry_not_found", "model catalog entry not found")
		return
	}
	httpx.WriteJSON(w, http.StatusOK, updated)
}

func (h *Handler) Delete(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimSpace(r.PathValue("id"))
	if id == "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_id", "catalog entry id is required")
		return
	}
	deleted, err := h.store.DeleteModelCatalogEntry(r.Context(), id)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !deleted {
		httpx.WriteError(w, http.StatusNotFound, "catalog_entry_not_found", "model catalog entry not found")
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func writeAPIError(w http.ResponseWriter, err error) {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		httpx.WriteError(w, apiErr.Status, apiErr.Code, apiErr.Message)
		return
	}
	httpx.WriteError(w, http.StatusBadRequest, "invalid_catalog_entry", err.Error())
}

func newCatalogID() string {
	buf := make([]byte, 4)
	_, _ = rand.Read(buf)
	return "cat-" + hex.EncodeToString(buf)
}

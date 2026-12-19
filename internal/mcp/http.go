// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
)

const maxMCPBodyBytes = 1 << 20 // 1 MiB

// HTTPHandler returns a stateless Streamable HTTP handler for /api/mcp.
func (s *Server) HTTPHandler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", http.MethodPost)
			httpx.WriteError(w, http.StatusMethodNotAllowed, "method_not_allowed", "only POST is supported on /api/mcp")
			return
		}

		bodyReader := http.MaxBytesReader(w, r.Body, maxMCPBodyBytes)
		raw, err := io.ReadAll(bodyReader)
		if err != nil {
			var maxErr *http.MaxBytesError
			if errors.As(err, &maxErr) {
				httpx.WriteJSON(w, http.StatusRequestEntityTooLarge, newErrorResponse(nil, ErrCodeInvalidRequest, "request body exceeds 1 MiB limit", nil))
				return
			}
			httpx.WriteJSON(w, http.StatusBadRequest, newErrorResponse(nil, ErrCodeParseError, "failed to read request body", nil))
			return
		}

		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) == 0 {
			httpx.WriteJSON(w, http.StatusBadRequest, newErrorResponse(nil, ErrCodeParseError, "empty request body", nil))
			return
		}
		if trimmed[0] == '[' {
			httpx.WriteJSON(w, http.StatusBadRequest, newErrorResponse(nil, ErrCodeInvalidRequest, "JSON-RPC batch requests are not supported", nil))
			return
		}

		var req Request
		if err := json.Unmarshal(trimmed, &req); err != nil {
			httpx.WriteJSON(w, http.StatusBadRequest, newErrorResponse(nil, ErrCodeParseError, "invalid JSON payload", nil))
			return
		}

		resp := s.HandleRequest(r.Context(), req)
		if resp == nil {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		httpx.WriteJSON(w, http.StatusOK, resp)
	})
}

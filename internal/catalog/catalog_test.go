// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package catalog

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/gpuvortex/gpuvortex/internal/store"
)

func newTestMux() http.Handler {
	h := NewHandler(store.NewMemoryStore())
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/v1/catalog/models", h.List)
	mux.HandleFunc("POST /api/v1/catalog/models", h.Create)
	mux.HandleFunc("PUT /api/v1/catalog/models/{id}", h.Update)
	mux.HandleFunc("DELETE /api/v1/catalog/models/{id}", h.Delete)
	return mux
}

func doJSON(t *testing.T, mux http.Handler, method, path string, body any) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		if err := json.NewEncoder(&buf).Encode(body); err != nil {
			t.Fatalf("encode body: %v", err)
		}
	}
	req := httptest.NewRequest(method, path, &buf)
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	mux.ServeHTTP(rr, req)
	return rr
}

func TestCatalogCRUDValidationAndNoInheritance(t *testing.T) {
	mux := newTestMux()

	// 1. Empty list returns {"items":[]}.
	listRR := doJSON(t, mux, http.MethodGet, "/api/v1/catalog/models", nil)
	if listRR.Code != http.StatusOK {
		t.Fatalf("expected 200 list, got %d: %s", listRR.Code, listRR.Body.String())
	}
	var listResp struct {
		Items []store.ModelCatalogEntry `json:"items"`
	}
	if err := json.Unmarshal(listRR.Body.Bytes(), &listResp); err != nil {
		t.Fatalf("unmarshal empty list: %v", err)
	}
	if listResp.Items == nil || len(listResp.Items) != 0 {
		t.Fatalf("expected empty non-nil items, got %#v", listResp.Items)
	}

	// 2. Create entry referencing a built-in repoId with omitted optional fields: never inherits metadata.
	createRR := doJSON(t, mux, http.MethodPost, "/api/v1/catalog/models", map[string]any{
		"name":            "Custom Qwen Override",
		"repoId":          "Qwen/Qwen3-8B",
		"weightGiB":       12.5,
		"contextLength":   16384,
		"maxOutputTokens": 4096,
		"parametersB":     9.5,
		"inputTypes":      []string{"TEXT", "text", "Image"},
		"outputTypes":     []string{"text", "EMBEDDING", "embedding", "score"},
	})
	if createRR.Code != http.StatusCreated {
		t.Fatalf("expected 201 create, got %d: %s", createRR.Code, createRR.Body.String())
	}
	var created store.ModelCatalogEntry
	if err := json.Unmarshal(createRR.Body.Bytes(), &created); err != nil {
		t.Fatalf("unmarshal created: %v", err)
	}
	if created.ID == "" || created.Publisher != "" || created.Task != "" || created.Dtype != "" || created.DefaultEngine != "" || created.DefaultPreset != "" {
		t.Fatalf("custom entry must not inherit built-in metadata: %+v", created)
	}
	if !reflect.DeepEqual(created.InputTypes, []string{"text", "image"}) {
		t.Fatalf("expected normalized deduplicated inputTypes, got %v", created.InputTypes)
	}
	if !reflect.DeepEqual(created.OutputTypes, []string{"text", "embedding", "score"}) {
		t.Fatalf("expected normalized deduplicated outputTypes, got %v", created.OutputTypes)
	}

	// 3. Duplicate repoId returns 409.
	dupRR := doJSON(t, mux, http.MethodPost, "/api/v1/catalog/models", map[string]any{
		"name":            "Duplicate",
		"repoId":          "Qwen/Qwen3-8B",
		"weightGiB":       0,
		"contextLength":   4096,
		"maxOutputTokens": 1024,
		"parametersB":     8,
		"inputTypes":      []string{"text"},
		"outputTypes":     []string{"text"},
	})
	if dupRR.Code != http.StatusConflict {
		t.Fatalf("expected 409 duplicate repoId, got %d: %s", dupRR.Code, dupRR.Body.String())
	}

	// 4. Create second entry to verify update conflict handling.
	secondRR := doJSON(t, mux, http.MethodPost, "/api/v1/catalog/models", map[string]any{
		"name":            "Second Custom",
		"repoId":          "acme/second",
		"contextLength":   8192,
		"maxOutputTokens": 2048,
		"parametersB":     14,
		"inputTypes":      []string{"text"},
		"outputTypes":     []string{"text"},
		"defaultEngine":   "SGLANG",
		"defaultPreset":   "dynamo-disagg",
	})
	if secondRR.Code != http.StatusCreated {
		t.Fatalf("expected 201 second create, got %d: %s", secondRR.Code, secondRR.Body.String())
	}
	var second store.ModelCatalogEntry
	_ = json.Unmarshal(secondRR.Body.Bytes(), &second)

	// Updating second with first's repoId returns 409.
	conflictUpd := doJSON(t, mux, http.MethodPut, "/api/v1/catalog/models/"+second.ID, map[string]any{
		"name":            "Second Conflict",
		"repoId":          created.RepoID,
		"contextLength":   8192,
		"maxOutputTokens": 2048,
		"parametersB":     14,
		"inputTypes":      []string{"text"},
		"outputTypes":     []string{"text"},
	})
	if conflictUpd.Code != http.StatusConflict {
		t.Fatalf("expected 409 on update repoId collision, got %d: %s", conflictUpd.Code, conflictUpd.Body.String())
	}

	// Updating keeping own repoId returns 200.
	okUpd := doJSON(t, mux, http.MethodPut, "/api/v1/catalog/models/"+second.ID, map[string]any{
		"name":            "Second Updated",
		"repoId":          "acme/second",
		"publisher":       "Acme AI",
		"task":            "Text Generation",
		"dtype":           "fp8",
		"weightGiB":       16,
		"contextLength":   32768,
		"maxOutputTokens": 8192,
		"parametersB":     16,
		"inputTypes":      []string{"text", "audio"},
		"outputTypes":     []string{"text"},
		"defaultEngine":   "vllm",
		"defaultPreset":   "dynamo-wide-ep",
	})
	if okUpd.Code != http.StatusOK {
		t.Fatalf("expected 200 update, got %d: %s", okUpd.Code, okUpd.Body.String())
	}
	var updated store.ModelCatalogEntry
	_ = json.Unmarshal(okUpd.Body.Bytes(), &updated)
	if updated.Name != "Second Updated" || updated.ParametersB != 16 || updated.DefaultPreset != "dynamo-wide-ep" {
		t.Fatalf("unexpected updated entry: %+v", updated)
	}

	// 5. Missing IDs return 404.
	if rr := doJSON(t, mux, http.MethodPut, "/api/v1/catalog/models/cat-missing", map[string]any{
		"name": "Missing", "repoId": "acme/missing", "contextLength": 4096, "maxOutputTokens": 1024,
		"parametersB": 8, "inputTypes": []string{"text"}, "outputTypes": []string{"text"},
	}); rr.Code != http.StatusNotFound {
		t.Fatalf("expected 404 update missing, got %d", rr.Code)
	}
	if rr := doJSON(t, mux, http.MethodDelete, "/api/v1/catalog/models/cat-missing", nil); rr.Code != http.StatusNotFound {
		t.Fatalf("expected 404 delete missing, got %d", rr.Code)
	}

	// 6. All validation failures return 400.
	basePayload := func(override func(m map[string]any)) map[string]any {
		m := map[string]any{
			"name":            "Valid",
			"repoId":          "acme/valid",
			"weightGiB":       10,
			"contextLength":   8192,
			"maxOutputTokens": 4096,
			"parametersB":     7,
			"inputTypes":      []string{"text"},
			"outputTypes":     []string{"text"},
		}
		override(m)
		return m
	}
	cases := []struct {
		name string
		body map[string]any
		code string
	}{
		{"empty name", basePayload(func(m map[string]any) { m["name"] = "  " }), "invalid_name"},
		{"empty repoId", basePayload(func(m map[string]any) { m["repoId"] = "" }), "invalid_repo_id"},
		{"whitespace repoId", basePayload(func(m map[string]any) { m["repoId"] = "acme/bad id" }), "invalid_repo_id"},
		{"empty inputTypes", basePayload(func(m map[string]any) { m["inputTypes"] = []string{} }), "invalid_input_types"},
		{"bad inputType", basePayload(func(m map[string]any) { m["inputTypes"] = []string{"embedding"} }), "invalid_input_types"},
		{"empty outputTypes", basePayload(func(m map[string]any) { m["outputTypes"] = []string{} }), "invalid_output_types"},
		{"bad outputType", basePayload(func(m map[string]any) { m["outputTypes"] = []string{"tensor"} }), "invalid_output_types"},
		{"zero contextLength", basePayload(func(m map[string]any) { m["contextLength"] = 0 }), "invalid_context_length"},
		{"zero maxOutputTokens", basePayload(func(m map[string]any) { m["maxOutputTokens"] = 0 }), "invalid_max_output_tokens"},
		{"maxOutput > context", basePayload(func(m map[string]any) { m["maxOutputTokens"] = 9000 }), "invalid_max_output_tokens"},
		{"zero parametersB", basePayload(func(m map[string]any) { m["parametersB"] = 0 }), "invalid_parameters_b"},
		{"negative weightGiB", basePayload(func(m map[string]any) { m["weightGiB"] = -1 }), "invalid_weight_gib"},
		{"bad defaultEngine", basePayload(func(m map[string]any) { m["defaultEngine"] = "llamacpp" }), "invalid_default_engine"},
		{"bad defaultPreset", basePayload(func(m map[string]any) { m["defaultPreset"] = "unknown" }), "invalid_default_preset"},
		{"unknown field", basePayload(func(m map[string]any) { m["extraField"] = true }), "invalid_json"},
	}
	for _, tc := range cases {
		rr := doJSON(t, mux, http.MethodPost, "/api/v1/catalog/models", tc.body)
		if rr.Code != http.StatusBadRequest {
			t.Errorf("%s: expected 400, got %d: %s", tc.name, rr.Code, rr.Body.String())
			continue
		}
		var errBody struct {
			Code string `json:"code"`
		}
		_ = json.Unmarshal(rr.Body.Bytes(), &errBody)
		if errBody.Code != tc.code {
			t.Errorf("%s: expected code %q, got %q", tc.name, tc.code, errBody.Code)
		}
	}

	// 7. Delete removes entries cleanly.
	if rr := doJSON(t, mux, http.MethodDelete, "/api/v1/catalog/models/"+created.ID, nil); rr.Code != http.StatusOK {
		t.Fatalf("expected 200 delete, got %d: %s", rr.Code, rr.Body.String())
	}
	if rr := doJSON(t, mux, http.MethodDelete, "/api/v1/catalog/models/"+second.ID, nil); rr.Code != http.StatusOK {
		t.Fatalf("expected 200 delete second, got %d: %s", rr.Code, rr.Body.String())
	}
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gpuvortex/gpuvortex/internal/auth"
	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func newTestHandler() http.Handler {
	cfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("unit-test-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
	}
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)
	return NewRouter(cfg, authSvc, store.NewMemoryStore(), k8s.NewStubClient(), nil)
}

func doJSON(t *testing.T, h http.Handler, method, path, token string, body any) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		if err := json.NewEncoder(&buf).Encode(body); err != nil {
			t.Fatalf("encode body: %v", err)
		}
	}
	req := httptest.NewRequest(method, path, &buf)
	req.Header.Set("Content-Type", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestHealthAndAdminFlow(t *testing.T) {
	h := newTestHandler()

	// 1. Health is public.
	health := doJSON(t, h, http.MethodGet, "/api/v1/health", "", nil)
	if health.Code != http.StatusOK {
		t.Fatalf("expected 200 on health, got %d", health.Code)
	}

	// 2. Protected routes reject anonymous calls.
	unauth := doJSON(t, h, http.MethodGet, "/api/v1/clusters", "", nil)
	if unauth.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", unauth.Code)
	}

	// 3. Login as admin.
	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
		"username": "admin",
		"password": "secret",
	})
	if login.Code != http.StatusOK {
		t.Fatalf("expected 200 on login, got %d: %s", login.Code, login.Body.String())
	}
	var loginPayload struct {
		Token string `json:"token"`
	}
	if err := json.Unmarshal(login.Body.Bytes(), &loginPayload); err != nil {
		t.Fatalf("unmarshal login: %v", err)
	}

	// 4. Register a cluster.
	clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", loginPayload.Token, map[string]string{
		"name":        "prod-h100",
		"description": "NVIDIA Dynamo cluster",
	})
	if clsRes.Code != http.StatusCreated {
		t.Fatalf("expected 201 creating cluster, got %d: %s", clsRes.Code, clsRes.Body.String())
	}
	var cls struct {
		ID string `json:"id"`
	}
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)

	// 5. Preview and create a DynamoGraphDeployment.
	previewRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments/preview", loginPayload.Token, map[string]any{
		"name":   "qwen3",
		"model":  "Qwen/Qwen3-8B",
		"preset": "dynamo-kv-router",
		"engine": "vllm",
	})
	if previewRes.Code != http.StatusOK {
		t.Fatalf("expected 200 on preview, got %d: %s", previewRes.Code, previewRes.Body.String())
	}

	depRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments", loginPayload.Token, map[string]any{
		"name":               "qwen3",
		"clusterId":          cls.ID,
		"model":              "Qwen/Qwen3-8B",
		"preset":             "dynamo-agg",
		"engine":             "vllm",
		"replicas":           2,
		"tensorParallelSize": 2,
	})
	if depRes.Code != http.StatusCreated {
		t.Fatalf("expected 201 creating deployment, got %d: %s", depRes.Code, depRes.Body.String())
	}

	// 6. Create a storage volume (defaults to gpuvortex-storage).
	volRes := doJSON(t, h, http.MethodPost, "/api/v1/storage/volumes", loginPayload.Token, map[string]string{
		"clusterId": cls.ID,
		"name":      "nvme-cache",
		"kind":      "local-disk",
		"path":      "/mnt/models",
	})
	if volRes.Code != http.StatusCreated {
		t.Fatalf("expected 201 creating volume, got %d: %s", volRes.Code, volRes.Body.String())
	}
	var vol struct {
		Namespace string `json:"namespace"`
	}
	_ = json.Unmarshal(volRes.Body.Bytes(), &vol)
	if vol.Namespace != "gpuvortex-storage" {
		t.Fatalf("expected default namespace gpuvortex-storage, got %q", vol.Namespace)
	}

	// 7. Telemetry overview reflects counts.
	telRes := doJSON(t, h, http.MethodGet, "/api/v1/telemetry/overview", loginPayload.Token, nil)
	if telRes.Code != http.StatusOK {
		t.Fatalf("expected 200 on telemetry overview, got %d", telRes.Code)
	}
	var overview struct {
		Clusters       int `json:"clusters"`
		TotalGPUs      int `json:"totalGpus"`
		Deployments    int `json:"deployments"`
		StorageVolumes int `json:"storageVolumes"`
	}
	_ = json.Unmarshal(telRes.Body.Bytes(), &overview)
	if overview.Clusters != 1 || overview.TotalGPUs != 8 || overview.Deployments != 1 || overview.StorageVolumes != 1 {
		t.Fatalf("unexpected overview counts: %+v", overview)
	}
}

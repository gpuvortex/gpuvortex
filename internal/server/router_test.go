// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/gpuvortex/gpuvortex/internal/auth"
	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/version"
	fakediscovery "k8s.io/client-go/discovery/fake"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	kubefake "k8s.io/client-go/kubernetes/fake"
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

func TestKubeModeWithSQLitePersistence(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "gpuvortex.db")

	typed := kubefake.NewSimpleClientset(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "h100-node-1"},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "dynamo-system"}},
		&appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{Name: "dynamo-operator", Namespace: "dynamo-system"},
			Status:     appsv1.DeploymentStatus{AvailableReplicas: 1, ReadyReplicas: 1},
		},
	)
	if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
		fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.2"}
	}
	dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
		k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
	})

	k8sClient := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
		return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
	})

	cfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("fixed-restart-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
	}
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)

	// Boot 1: register cluster, deploy DynamoGraphDeployment, create PVC volume.
	st1, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore boot1: %v", err)
	}
	h1 := NewRouter(cfg, authSvc, st1, k8sClient, nil)

	login := doJSON(t, h1, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
		"username": "admin",
		"password": "secret",
	})
	var tok struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &tok)

	clsRes := doJSON(t, h1, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{
		"name": "fake-h100",
	})
	if clsRes.Code != http.StatusCreated {
		t.Fatalf("create cluster: %d %s", clsRes.Code, clsRes.Body.String())
	}
	var cls struct {
		ID         string `json:"id"`
		K8sVersion string `json:"k8sVersion"`
	}
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)
	if cls.K8sVersion != "v1.31.2" {
		t.Fatalf("expected k8sVersion v1.31.2, got %q", cls.K8sVersion)
	}

	depRes := doJSON(t, h1, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":      "qwen-real",
		"clusterId": cls.ID,
		"model":     "Qwen/Qwen3-8B",
		"preset":    "dynamo-agg",
		"engine":    "vllm",
	})
	if depRes.Code != http.StatusCreated {
		t.Fatalf("create deployment: %d %s", depRes.Code, depRes.Body.String())
	}
	var dep struct {
		ID        string `json:"id"`
		Namespace string `json:"namespace"`
		Status    string `json:"status"`
	}
	_ = json.Unmarshal(depRes.Body.Bytes(), &dep)
	if dep.Status != "provisioning" {
		t.Fatalf("expected initial provisioning status from real CR, got %q", dep.Status)
	}

	volRes := doJSON(t, h1, http.MethodPost, "/api/v1/storage/volumes", tok.Token, map[string]string{
		"clusterId": cls.ID,
		"name":      "shared-pvc",
		"kind":      "pvc",
		"capacity":  "100Gi",
	})
	if volRes.Code != http.StatusCreated {
		t.Fatalf("create pvc volume: %d %s", volRes.Code, volRes.Body.String())
	}
	if _, err := typed.CoreV1().PersistentVolumeClaims("gpuvortex-storage").Get(ctx, "shared-pvc", metav1.GetOptions{}); err != nil {
		t.Fatalf("expected PVC in gpuvortex-storage: %v", err)
	}

	if err := st1.Close(); err != nil {
		t.Fatalf("close store boot1: %v", err)
	}

	// Boot 2: verify state persisted across restart and status/cleanup still work.
	st2, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore boot2: %v", err)
	}
	defer st2.Close()
	h2 := NewRouter(cfg, authSvc, st2, k8sClient, nil)

	telRes := doJSON(t, h2, http.MethodGet, "/api/v1/telemetry/overview", tok.Token, nil)
	if telRes.Code != http.StatusOK {
		t.Fatalf("overview after restart: %d", telRes.Code)
	}
	var overview struct {
		Clusters       int `json:"clusters"`
		TotalGPUs      int `json:"totalGpus"`
		Deployments    int `json:"deployments"`
		StorageVolumes int `json:"storageVolumes"`
	}
	_ = json.Unmarshal(telRes.Body.Bytes(), &overview)
	if overview.Clusters != 1 || overview.TotalGPUs != 4 || overview.Deployments != 1 || overview.StorageVolumes != 1 {
		t.Fatalf("unexpected overview after restart: %+v", overview)
	}

	statusRes := doJSON(t, h2, http.MethodGet, "/api/v1/deployments/"+dep.ID+"/status", tok.Token, nil)
	if statusRes.Code != http.StatusOK {
		t.Fatalf("deployment status after restart: %d %s", statusRes.Code, statusRes.Body.String())
	}

	delRes := doJSON(t, h2, http.MethodDelete, "/api/v1/deployments/"+dep.ID, tok.Token, nil)
	if delRes.Code != http.StatusOK {
		t.Fatalf("delete deployment after restart: %d %s", delRes.Code, delRes.Body.String())
	}
}

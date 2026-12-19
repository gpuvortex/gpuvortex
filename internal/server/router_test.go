// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/auth"
	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	nodev1 "k8s.io/api/node/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/version"
	fakediscovery "k8s.io/client-go/discovery/fake"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	kubefake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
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

func TestCluster403DegradationAndDeploymentPreflight(t *testing.T) {
	ctx := context.Background()
	cfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("preflight-test-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
	}
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)
	loginToken := func(h http.Handler) string {
		res := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
			"username": "admin",
			"password": "secret",
		})
		var tok struct {
			Token string `json:"token"`
		}
		_ = json.Unmarshal(res.Body.Bytes(), &tok)
		return tok.Token
	}

	// 1. 403 Forbidden on nodes and runtimeclasses degrades cleanly across cluster register, /nodes, /placement-probe, and deployment create.
	t.Run("403 degradation", func(t *testing.T) {
		typed := kubefake.NewSimpleClientset()
		if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
			fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.4"}
		}
		typed.PrependReactor("list", "nodes", func(_ k8stesting.Action) (bool, runtime.Object, error) {
			return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "nodes"}, "", errors.New("denied"))
		})
		typed.PrependReactor("list", "runtimeclasses", func(_ k8stesting.Action) (bool, runtime.Object, error) {
			return true, nil, apierrors.NewForbidden(schema.GroupResource{Group: "node.k8s.io", Resource: "runtimeclasses"}, "", errors.New("denied"))
		})
		dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
			k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
		})
		kc := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
			return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
		})
		h := NewRouter(cfg, authSvc, store.NewMemoryStore(), kc, nil)
		tok := loginToken(h)

		clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", tok, map[string]string{"name": "restricted"})
		if clsRes.Code != http.StatusCreated {
			t.Fatalf("expected 201 on 403 cluster registration, got %d: %s", clsRes.Code, clsRes.Body.String())
		}
		var cls store.ClusterRecord
		if err := json.Unmarshal(clsRes.Body.Bytes(), &cls); err != nil {
			t.Fatalf("unmarshal cluster: %v", err)
		}
		if cls.InventoryLevel != k8s.InventoryUnverified || len(cls.Warnings) == 0 {
			t.Fatalf("expected unverified inventoryLevel with warnings, got %+v", cls)
		}

		nodesRes := doJSON(t, h, http.MethodGet, "/api/v1/clusters/"+cls.ID+"/nodes", tok, nil)
		if nodesRes.Code != http.StatusOK {
			t.Fatalf("expected 200 on /nodes 403 degradation, got %d: %s", nodesRes.Code, nodesRes.Body.String())
		}
		if !strings.Contains(nodesRes.Body.String(), `"inventoryLevel":"unverified"`) {
			t.Fatalf("expected unverified in /nodes response: %s", nodesRes.Body.String())
		}

		probeRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters/"+cls.ID+"/placement-probe", tok, map[string]any{
			"replicas":           1,
			"tensorParallelSize": 1,
			"requireGpu":         true,
			"runtimeClassName":   "auto",
		})
		if probeRes.Code != http.StatusOK {
			t.Fatalf("expected 200 on /placement-probe, got %d: %s", probeRes.Code, probeRes.Body.String())
		}
		if !strings.Contains(probeRes.Body.String(), `"fitsNow":null`) || !strings.Contains(probeRes.Body.String(), `"resolvedRuntimeClass":"nvidia"`) {
			t.Fatalf("expected tri-state null fitsNow and nvidia resolution, got %s", probeRes.Body.String())
		}

		depRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok, map[string]any{
			"name":             "unverified-dep",
			"clusterId":        cls.ID,
			"model":            "Qwen/Qwen3-8B",
			"runtimeClassName": "auto",
		})
		if depRes.Code != http.StatusCreated {
			t.Fatalf("expected 201 proceeding under unverified 403 preflight, got %d: %s", depRes.Code, depRes.Body.String())
		}
		if !strings.Contains(depRes.Body.String(), `"warnings"`) {
			t.Fatalf("expected warnings in deployment response under unverified preflight, got %s", depRes.Body.String())
		}
	})

	// 2. 401 Unauthorized on node list still returns 502.
	t.Run("401 returns 502", func(t *testing.T) {
		typed := kubefake.NewSimpleClientset()
		if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
			fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.4"}
		}
		typed.PrependReactor("list", "nodes", func(_ k8stesting.Action) (bool, runtime.Object, error) {
			return true, nil, apierrors.NewUnauthorized("expired token")
		})
		dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
			k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
		})
		kc := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
			return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
		})
		h := NewRouter(cfg, authSvc, store.NewMemoryStore(), kc, nil)
		tok := loginToken(h)

		clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", tok, map[string]string{"name": "bad-auth"})
		if clsRes.Code != http.StatusBadGateway {
			t.Fatalf("expected 502 on 401 Unauthorized, got %d: %s", clsRes.Code, clsRes.Body.String())
		}
	})

	// 3. Unhealthy pressured GPU node fails fast with 422 before creating any namespace.
	t.Run("unhealthy node fails fast 422 without namespace", func(t *testing.T) {
		typed := kubefake.NewSimpleClientset(
			&corev1.Node{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-bad"},
				Status: corev1.NodeStatus{
					Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
					Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
					Conditions: []corev1.NodeCondition{
						{Type: corev1.NodeReady, Status: corev1.ConditionTrue},
						{Type: corev1.NodeDiskPressure, Status: corev1.ConditionTrue},
					},
				},
			},
		)
		if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
			fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.4"}
		}
		dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
			k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
		})
		kc := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
			return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
		})
		h := NewRouter(cfg, authSvc, store.NewMemoryStore(), kc, nil)
		tok := loginToken(h)

		clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", tok, map[string]string{"name": "pressured"})
		var cls store.ClusterRecord
		_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)

		depRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok, map[string]any{
			"name":      "blocked-dep",
			"clusterId": cls.ID,
			"model":     "Qwen/Qwen3-8B",
		})
		if depRes.Code != http.StatusUnprocessableEntity {
			t.Fatalf("expected 422 on pressured node preflight, got %d: %s", depRes.Code, depRes.Body.String())
		}
		if !strings.Contains(depRes.Body.String(), "placement_preflight_failed") || !strings.Contains(depRes.Body.String(), "gpu-bad") {
			t.Fatalf("expected actionable node diagnostics in 422 body, got %s", depRes.Body.String())
		}
		nsList, err := typed.CoreV1().Namespaces().List(ctx, metav1.ListOptions{})
		if err != nil {
			t.Fatalf("list namespaces: %v", err)
		}
		if len(nsList.Items) != 0 {
			t.Fatalf("expected zero namespaces created on failed preflight, got %+v", nsList.Items)
		}
	})

	// 4. Healthy tainted GPU nodes derive safe static tolerations + runtimeClassName when clusterId is supplied.
	t.Run("safe static tolerations and backward-compatible preview", func(t *testing.T) {
		typed := kubefake.NewSimpleClientset(
			&corev1.Node{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-good"},
				Spec: corev1.NodeSpec{
					Taints: []corev1.Taint{
						{Key: "nvidia.com/gpu", Value: "present", Effect: corev1.TaintEffectNoSchedule},
					},
				},
				Status: corev1.NodeStatus{
					Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
					Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
					Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
				},
			},
			&nodev1.RuntimeClass{ObjectMeta: metav1.ObjectMeta{Name: "nvidia"}},
		)
		if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
			fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.4"}
		}
		dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
			k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
		})
		kc := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
			return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
		})
		h := NewRouter(cfg, authSvc, store.NewMemoryStore(), kc, nil)
		tok := loginToken(h)

		clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", tok, map[string]string{"name": "healthy"})
		var cls store.ClusterRecord
		_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)

		// Preview without clusterId keeps v0.1.0 clean output.
		legacyPrev := doJSON(t, h, http.MethodPost, "/api/v1/deployments/preview", tok, map[string]any{
			"name":  "legacy",
			"model": "Qwen/Qwen3-8B",
		})
		if legacyPrev.Code != http.StatusOK {
			t.Fatalf("legacy preview: %d %s", legacyPrev.Code, legacyPrev.Body.String())
		}
		if strings.Contains(legacyPrev.Body.String(), `"preflight"`) || strings.Contains(legacyPrev.Body.String(), `tolerations`) || strings.Contains(legacyPrev.Body.String(), `runtimeClassName`) {
			t.Fatalf("expected clean legacy preview without preflight/tolerations/runtimeClassName: %s", legacyPrev.Body.String())
		}

		// Preview with clusterId includes preflight, derived tolerations, and resolved runtimeClassName.
		clusterPrev := doJSON(t, h, http.MethodPost, "/api/v1/deployments/preview", tok, map[string]any{
			"name":             "with-cluster",
			"clusterId":        cls.ID,
			"model":            "Qwen/Qwen3-8B",
			"runtimeClassName": "auto",
		})
		if clusterPrev.Code != http.StatusOK {
			t.Fatalf("cluster preview: %d %s", clusterPrev.Code, clusterPrev.Body.String())
		}
		body := clusterPrev.Body.String()
		if !strings.Contains(body, `"preflight"`) || !strings.Contains(body, `nvidia.com/gpu`) || !strings.Contains(body, `"resolvedRuntimeClass":"nvidia"`) {
			t.Fatalf("expected preflight, tolerations, and resolvedRuntimeClass in cluster preview: %s", body)
		}

		// Create succeeds and embeds tolerations + runtimeClassName in manifest.
		depRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok, map[string]any{
			"name":             "with-cluster",
			"clusterId":        cls.ID,
			"model":            "Qwen/Qwen3-8B",
			"runtimeClassName": "auto",
		})
		if depRes.Code != http.StatusCreated {
			t.Fatalf("create deployment: %d %s", depRes.Code, depRes.Body.String())
		}
		var dep store.DeploymentRecord
		_ = json.Unmarshal(depRes.Body.Bytes(), &dep)
		if !strings.Contains(dep.Manifest, `"nvidia.com/gpu"`) || !strings.Contains(dep.Manifest, `"runtimeClassName": "nvidia"`) {
			t.Fatalf("expected auto tolerations and runtimeClassName in saved manifest:\n%s", dep.Manifest)
		}
	})
}

func TestCapacityPlansDuplicateLockAndAutoscalingGate(t *testing.T) {
	ctx := context.Background()
	typed := kubefake.NewSimpleClientset(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name:   "h100-node-0",
				Labels: map[string]string{"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name:   "h100-node-1",
				Labels: map[string]string{"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&nodev1.RuntimeClass{ObjectMeta: metav1.ObjectMeta{Name: "nvidia"}},
	)
	if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
		fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.4"}
	}
	dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
		k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
	})
	kc := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
		return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
	})
	st := store.NewMemoryStore()
	cfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("phase1-pr12-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
	}
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)
	h := NewRouter(cfg, authSvc, st, kc, nil)

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
		"username": "admin",
		"password": "secret",
	})
	var tok struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &tok)

	clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{"name": "h100-cluster"})
	var cls store.ClusterRecord
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)
	otherClsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{"name": "other-cluster"})
	var otherCls store.ClusterRecord
	_ = json.Unmarshal(otherClsRes.Body.Bytes(), &otherCls)

	volRes := doJSON(t, h, http.MethodPost, "/api/v1/storage/volumes", tok.Token, map[string]string{
		"clusterId": cls.ID,
		"name":      "model-cache-pvc",
		"kind":      "pvc",
		"capacity":  "200Gi",
		"path":      "/cache",
	})
	if volRes.Code != http.StatusCreated {
		t.Fatalf("create volume: %d %s", volRes.Code, volRes.Body.String())
	}
	var vol store.VolumeRecord
	_ = json.Unmarshal(volRes.Body.Bytes(), &vol)

	// 1. Capacity estimate endpoint infers SKU memory and reports valid vs invalid.
	badCap := doJSON(t, h, http.MethodPost, "/api/v1/capacity/estimate", tok.Token, map[string]any{
		"clusterId":          cls.ID,
		"model":              "meta-llama/Llama-3.1-70B",
		"quantization":       "bf16",
		"tensorParallelSize": 1,
	})
	if badCap.Code != http.StatusOK {
		t.Fatalf("capacity estimate bad 70B: %d %s", badCap.Code, badCap.Body.String())
	}
	if !strings.Contains(badCap.Body.String(), `"valid":false`) || !strings.Contains(badCap.Body.String(), `"gpuMemoryGiB":80`) {
		t.Fatalf("expected invalid 70B bf16 TP=1 on 80GiB GPU: %s", badCap.Body.String())
	}

	// 2. Authoritative server-side capacity check rejects oversized deployment before creating any workload namespace.
	oversized := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":               "too-big",
		"clusterId":          cls.ID,
		"model":              "meta-llama/Llama-3.1-70B",
		"quantization":       "bf16",
		"tensorParallelSize": 1,
	})
	if oversized.Code != http.StatusUnprocessableEntity || !strings.Contains(oversized.Body.String(), "capacity_insufficient") {
		t.Fatalf("expected 422 capacity_insufficient, got %d: %s", oversized.Code, oversized.Body.String())
	}
	nsList, _ := typed.CoreV1().Namespaces().List(ctx, metav1.ListOptions{})
	for _, ns := range nsList.Items {
		if strings.HasPrefix(ns.Name, "gpuvortex-run-") {
			t.Fatalf("expected no workload namespace created on capacity failure, found %s", ns.Name)
		}
	}

	// 3. Evaluation mode forces autoscaling off with 422 autoscaling_disabled_for_evaluation.
	evalPlan := doJSON(t, h, http.MethodPost, "/api/v1/deployments/plan", tok.Token, map[string]any{
		"name":           "eval-autoscale",
		"clusterId":      cls.ID,
		"model":          "Qwen/Qwen3-8B",
		"evaluationMode": true,
		"autoscaling":    map[string]any{"enabled": true, "minReplicas": 1, "maxReplicas": 3},
	})
	if evalPlan.Code != http.StatusUnprocessableEntity || !strings.Contains(evalPlan.Body.String(), "autoscaling_disabled_for_evaluation") {
		t.Fatalf("expected 422 autoscaling_disabled_for_evaluation on plan, got %d: %s", evalPlan.Code, evalPlan.Body.String())
	}
	evalCreate := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":           "eval-autoscale",
		"clusterId":      cls.ID,
		"model":          "Qwen/Qwen3-8B",
		"evaluationMode": true,
		"autoscaling":    map[string]any{"enabled": true, "minReplicas": 1, "maxReplicas": 3},
	})
	if evalCreate.Code != http.StatusUnprocessableEntity || !strings.Contains(evalCreate.Body.String(), "autoscaling_disabled_for_evaluation") {
		t.Fatalf("expected 422 autoscaling_disabled_for_evaluation on create, got %d: %s", evalCreate.Code, evalCreate.Body.String())
	}

	// 4. Plan creation persists frozen digest, capacity, preflight, and volume mount.
	planPayload := map[string]any{
		"name":               "pd-planned",
		"clusterId":          cls.ID,
		"model":              "Qwen/Qwen3-8B",
		"preset":             "dynamo-disagg",
		"engine":             "vllm",
		"modelCacheVolumeId": vol.ID,
		"evaluationMode":     true,
		"autoscaling":        map[string]any{"enabled": false},
		"roles": map[string]any{
			"prefill": map[string]any{"replicas": 2, "tensorParallelSize": 2},
			"decode":  map[string]any{"replicas": 1, "tensorParallelSize": 4},
		},
	}
	planRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments/plan", tok.Token, planPayload)
	if planRes.Code != http.StatusOK {
		t.Fatalf("create plan: %d %s", planRes.Code, planRes.Body.String())
	}
	var plan struct {
		PlanID     string `json:"planId"`
		PlanDigest string `json:"planDigest"`
		Manifest   string `json:"manifest"`
		Capacity   struct {
			Valid             bool `json:"valid"`
			TotalGPUsRequired int  `json:"totalGpusRequired"`
		} `json:"capacity"`
		Preflight struct {
			FitsNow *bool `json:"fitsNow"`
		} `json:"preflight"`
	}
	if err := json.Unmarshal(planRes.Body.Bytes(), &plan); err != nil {
		t.Fatalf("unmarshal plan: %v", err)
	}
	if !strings.HasPrefix(plan.PlanID, "pln-") || !strings.HasPrefix(plan.PlanDigest, "sha256:") || !plan.Capacity.Valid || plan.Capacity.TotalGPUsRequired != 8 || plan.Preflight.FitsNow == nil || !*plan.Preflight.FitsNow {
		t.Fatalf("unexpected plan response: %+v", plan)
	}
	if !strings.Contains(plan.Manifest, `"claimName": "model-cache-pvc"`) {
		t.Fatalf("expected volume mount in plan manifest:\n%s", plan.Manifest)
	}

	// 5. Stale plan checks (digest mismatch, mutated parameter, wrong cluster, unknown plan, expired plan).
	badDigest := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"clusterId":      cls.ID,
		"planId":         plan.PlanID,
		"expectedDigest": "sha256:0000",
	})
	if badDigest.Code != http.StatusConflict || !strings.Contains(badDigest.Body.String(), "plan_stale") {
		t.Fatalf("expected 409 plan_stale on digest mismatch, got %d: %s", badDigest.Code, badDigest.Body.String())
	}

	mutated := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":               "pd-planned",
		"clusterId":          cls.ID,
		"model":              "Qwen/Qwen3-8B",
		"preset":             "dynamo-disagg",
		"engine":             "vllm",
		"modelCacheVolumeId": vol.ID,
		"planId":             plan.PlanID,
		"expectedDigest":     plan.PlanDigest,
		"roles": map[string]any{
			"prefill": map[string]any{"replicas": 1, "tensorParallelSize": 2},
			"decode":  map[string]any{"replicas": 1, "tensorParallelSize": 4},
		},
	})
	if mutated.Code != http.StatusConflict || !strings.Contains(mutated.Body.String(), "plan_stale") {
		t.Fatalf("expected 409 plan_stale on mutated request, got %d: %s", mutated.Code, mutated.Body.String())
	}

	wrongCls := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"clusterId":      otherCls.ID,
		"planId":         plan.PlanID,
		"expectedDigest": plan.PlanDigest,
	})
	if wrongCls.Code != http.StatusConflict || !strings.Contains(wrongCls.Body.String(), "plan_stale") {
		t.Fatalf("expected 409 plan_stale on wrong cluster, got %d: %s", wrongCls.Code, wrongCls.Body.String())
	}

	unknownPlan := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"clusterId": cls.ID,
		"planId":    "pln-missing",
	})
	if unknownPlan.Code != http.StatusConflict || !strings.Contains(unknownPlan.Body.String(), "plan_stale") {
		t.Fatalf("expected 409 plan_stale on missing plan, got %d: %s", unknownPlan.Code, unknownPlan.Body.String())
	}

	expiredPlan := store.DeploymentPlan{
		ID:        "pln-expired",
		ClusterID: cls.ID,
		Digest:    "sha256:old",
		CreatedAt: time.Now().UTC().Add(-2 * time.Hour),
		ExpiresAt: time.Now().UTC().Add(-1 * time.Hour),
	}
	_ = st.CreateDeploymentPlan(ctx, expiredPlan)
	expiredRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"clusterId":      cls.ID,
		"planId":         expiredPlan.ID,
		"expectedDigest": expiredPlan.Digest,
	})
	if expiredRes.Code != http.StatusConflict || !strings.Contains(expiredRes.Body.String(), "plan_stale") {
		t.Fatalf("expected 409 plan_stale on expired plan, got %d: %s", expiredRes.Code, expiredRes.Body.String())
	}

	// 6. Deploy from frozen plan succeeds and persists planId, roles, autoscaling, volumeId.
	planPayload["planId"] = plan.PlanID
	planPayload["expectedDigest"] = plan.PlanDigest
	plannedDep := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, planPayload)
	if plannedDep.Code != http.StatusCreated {
		t.Fatalf("create from plan: %d %s", plannedDep.Code, plannedDep.Body.String())
	}
	var savedDep store.DeploymentRecord
	_ = json.Unmarshal(plannedDep.Body.Bytes(), &savedDep)
	if savedDep.PlanID != plan.PlanID || savedDep.ModelCacheVolumeID != vol.ID || savedDep.Roles == nil || savedDep.Roles.Prefill.Replicas != 2 || savedDep.Roles.Decode.TensorParallelSize != 4 {
		t.Fatalf("unexpected saved planned deployment: %+v", savedDep)
	}

	// 7. Concurrent duplicate-name protection: 8 synchronized requests produce exactly one 201 and seven 409 duplicate_deployment_name.
	const contenders = 8
	start := make(chan struct{})
	codes := make([]int, contenders)
	bodies := make([]string, contenders)
	var wg sync.WaitGroup
	wg.Add(contenders)
	for i := 0; i < contenders; i++ {
		go func(idx int) {
			defer wg.Done()
			<-start
			res := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
				"name":      "race-target",
				"clusterId": cls.ID,
				"model":     "Qwen/Qwen3-8B",
			})
			codes[idx] = res.Code
			bodies[idx] = res.Body.String()
		}(i)
	}
	close(start)
	wg.Wait()

	createdCount := 0
	conflictCount := 0
	for i := 0; i < contenders; i++ {
		switch codes[i] {
		case http.StatusCreated:
			createdCount++
		case http.StatusConflict:
			if !strings.Contains(bodies[i], "duplicate_deployment_name") {
				t.Fatalf("expected duplicate_deployment_name in 409 body, got %s", bodies[i])
			}
			conflictCount++
		default:
			t.Fatalf("unexpected concurrent status %d: %s", codes[i], bodies[i])
		}
	}
	if createdCount != 1 || conflictCount != contenders-1 {
		t.Fatalf("expected 1x201 and %dx409, got %d created and %d conflicts", contenders-1, createdCount, conflictCount)
	}
	allDeps, _ := st.ListDeployments(ctx)
	raceMatches := 0
	for _, d := range allDeps {
		if d.ClusterID == cls.ID && d.Name == "race-target" {
			raceMatches++
		}
	}
	if raceMatches != 1 {
		t.Fatalf("expected exactly 1 persisted race-target deployment, got %d", raceMatches)
	}
}

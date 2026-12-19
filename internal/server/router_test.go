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
	"testing"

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

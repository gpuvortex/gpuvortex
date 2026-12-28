// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/auth"
	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/evaluation"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/mcp"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/simulation"
	"github.com/gpuvortex/gpuvortex/internal/store"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	nodev1 "k8s.io/api/node/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/version"
	fakediscovery "k8s.io/client-go/discovery/fake"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	"k8s.io/client-go/kubernetes"
	kubefake "k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/rest"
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

func TestClusterPreProbeStatelessReadOnlyAndRedaction(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "probe.db")
	st, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore: %v", err)
	}
	defer func() { _ = st.Close() }()

	const secretVal = "hf_ProbeSecretDoNotLeak12345"
	sc := "standard-rwx"
	typed := kubefake.NewSimpleClientset(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name:   "gpu-0",
				Labels: map[string]string{"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("8")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("8")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-storage"}},
		&corev1.PersistentVolumeClaim{
			ObjectMeta: metav1.ObjectMeta{Name: "existing-cache", Namespace: "gpuvortex-storage"},
			Spec: corev1.PersistentVolumeClaimSpec{
				StorageClassName: &sc,
				AccessModes:      []corev1.PersistentVolumeAccessMode{corev1.ReadWriteMany},
				Resources: corev1.VolumeResourceRequirements{
					Requests: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("300Gi")},
				},
			},
			Status: corev1.PersistentVolumeClaimStatus{
				Phase:    corev1.ClaimBound,
				Capacity: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("300Gi")},
			},
		},
		&corev1.Secret{
			ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-hf-token", Namespace: "gpuvortex-storage"},
			Data:       map[string][]byte{"HF_TOKEN": []byte(secretVal)},
			StringData: map[string]string{"HF_TOKEN": secretVal},
		},
	)
	if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
		fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.4"}
	}
	dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
		k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
	})
	kc := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(inline string) (k8s.ClientBundle, error) {
		if strings.Contains(inline, "bad-kubeconfig") {
			return k8s.ClientBundle{}, errors.New("unreachable cluster with Bearer LeakedKubeErrToken99")
		}
		return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
	})
	cfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("probe-test-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
	}
	authSvc := auth.NewServiceWithStore(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret, st)
	h := NewRouter(cfg, authSvc, st, kc, nil)

	// 1. Unauthenticated request rejected with 401.
	if unauth := doJSON(t, h, http.MethodPost, "/api/v1/clusters/probe", "", map[string]any{}); unauth.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 for unauthenticated probe, got %d", unauth.Code)
	}

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var sess struct{ Token string `json:"token"` }
	_ = json.Unmarshal(login.Body.Bytes(), &sess)

	// 2. Credentialed unreachable Prometheus URL + missing Dynamo & monitoring produce setupHints with zero writes and zero secret leakage.
	deadProm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
	}))
	deadPromURL := strings.Replace(deadProm.URL, "http://", "http://promadmin:PromSuperSecret77@", 1)
	deadProm.Close()

	res := doJSON(t, h, http.MethodPost, "/api/v1/clusters/probe", sess.Token, map[string]any{
		"prometheusUrl": deadPromURL,
	})
	if res.Code != http.StatusOK {
		t.Fatalf("expected 200 probe, got %d: %s", res.Code, res.Body.String())
	}
	body := res.Body.String()
	if strings.Contains(body, secretVal) || strings.Contains(body, "PromSuperSecret77") || strings.Contains(body, "promadmin") {
		t.Fatalf("probe response leaked secret material: %s", body)
	}
	var payload struct {
		Ready          bool                   `json:"ready"`
		K8sVersion     string                 `json:"k8sVersion"`
		InventoryLevel string                 `json:"inventoryLevel"`
		GPUs           []k8s.GPUGroup         `json:"gpus"`
		Dynamo         k8s.DynamoPlatformStatus `json:"dynamo"`
		StorageReuse   k8s.StorageReuseProbe  `json:"storageReuse"`
		SetupHints     []struct {
			Component string `json:"component"`
		} `json:"setupHints"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal probe response: %v", err)
	}
	if !payload.Ready || payload.K8sVersion != "v1.31.4" || payload.InventoryLevel != k8s.InventoryVerified {
		t.Fatalf("unexpected probe header: %+v", payload)
	}
	if len(payload.GPUs) != 1 || payload.GPUs[0].TotalGPUs != 8 {
		t.Fatalf("unexpected probed GPUs: %+v", payload.GPUs)
	}
	if payload.Dynamo.Installed {
		t.Fatalf("expected dynamo.installed=false, got %+v", payload.Dynamo)
	}
	if len(payload.StorageReuse.PVCs) != 1 || payload.StorageReuse.PVCs[0].Name != "existing-cache" || payload.StorageReuse.HFTokenSecretPresent == nil || !*payload.StorageReuse.HFTokenSecretPresent {
		t.Fatalf("unexpected storageReuse: %+v", payload.StorageReuse)
	}
	hintSet := make(map[string]bool)
	for _, hint := range payload.SetupHints {
		hintSet[hint.Component] = true
	}
	for _, want := range []string{"dynamo", "prometheus", "dcgm-exporter"} {
		if !hintSet[want] {
			t.Fatalf("expected setupHint for %q, got %+v", want, payload.SetupHints)
		}
	}

	// Assert ZERO K8s write actions.
	for _, act := range typed.Actions() {
		if v := act.GetVerb(); v == "create" || v == "update" || v == "patch" || v == "delete" || v == "delete-collection" {
			t.Fatalf("probe performed mutating typed K8s verb %q on %s", v, act.GetResource().Resource)
		}
	}
	for _, act := range dyn.Actions() {
		if v := act.GetVerb(); v == "create" || v == "update" || v == "patch" || v == "delete" || v == "delete-collection" {
			t.Fatalf("probe performed mutating dynamic K8s verb %q on %s", v, act.GetResource().Resource)
		}
	}
	// Assert ZERO SQLite writes.
	clusters, _ := st.ListClusters(ctx)
	vols, _ := st.ListVolumes(ctx)
	models, _ := st.ListModelCache(ctx)
	if len(clusters) != 0 || len(vols) != 0 || len(models) != 0 {
		t.Fatalf("probe wrote to SQLite: clusters=%d vols=%d models=%d", len(clusters), len(vols), len(models))
	}

	// 3. 403 RBAC degradation returns 200 with unverified inventory and explicit null hfTokenSecretPresent.
	rbTyped := kubefake.NewSimpleClientset()
	if fd, ok := rbTyped.Discovery().(*fakediscovery.FakeDiscovery); ok {
		fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.4"}
	}
	rbTyped.PrependReactor("list", "nodes", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "nodes"}, "", errors.New("denied"))
	})
	rbTyped.PrependReactor("get", "namespaces", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "namespaces"}, "", errors.New("denied"))
	})
	rbTyped.PrependReactor("list", "persistentvolumeclaims", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "persistentvolumeclaims"}, "", errors.New("denied"))
	})
	rbTyped.PrependReactor("get", "secrets", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "secrets"}, "", errors.New("denied"))
	})
	rbKC := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
		return k8s.ClientBundle{Typed: rbTyped, Dynamic: dyn}, nil
	})
	rbH := NewRouter(cfg, authSvc, st, rbKC, nil)
	rbRes := doJSON(t, rbH, http.MethodPost, "/api/v1/clusters/probe", sess.Token, map[string]any{})
	if rbRes.Code != http.StatusOK {
		t.Fatalf("expected 200 on RBAC 403 probe, got %d: %s", rbRes.Code, rbRes.Body.String())
	}
	rbBody := rbRes.Body.String()
	if !strings.Contains(rbBody, `"inventoryLevel":"unverified"`) || !strings.Contains(rbBody, `"accessLevel":"unverified"`) || !strings.Contains(rbBody, `"hfTokenSecretPresent":null`) {
		t.Fatalf("unexpected RBAC 403 probe body: %s", rbBody)
	}

	// 4. Unreachable cluster returns 502 with redacted error.
	badRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters/probe", sess.Token, map[string]any{
		"kubeconfig": "bad-kubeconfig",
	})
	if badRes.Code != http.StatusBadGateway {
		t.Fatalf("expected 502 for unreachable cluster, got %d: %s", badRes.Code, badRes.Body.String())
	}
	if strings.Contains(badRes.Body.String(), "LeakedKubeErrToken99") {
		t.Fatalf("unreachable probe error leaked bearer token: %s", badRes.Body.String())
	}
}

type failingScanClusterClient struct {
	*k8s.StubClient
	scanErr error
}

func (c *failingScanClusterClient) ScanStorageVolume(_ context.Context, _, _, _, _, _ string) ([]k8s.VolumeScanArtifact, []string, error) {
	return nil, nil, c.scanErr
}

func TestClusterCreateAdoptVolumesAndOptionalScan(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "adopt.db")
	st, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore: %v", err)
	}
	defer func() { _ = st.Close() }()

	typed := kubefake.NewSimpleClientset(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-0"},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-storage"}},
		&corev1.PersistentVolumeClaim{
			ObjectMeta: metav1.ObjectMeta{Name: "preexisting-pvc", Namespace: "gpuvortex-storage"},
			Spec: corev1.PersistentVolumeClaimSpec{
				AccessModes: []corev1.PersistentVolumeAccessMode{corev1.ReadWriteMany},
				Resources: corev1.VolumeResourceRequirements{
					Requests: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("200Gi")},
				},
			},
			Status: corev1.PersistentVolumeClaimStatus{Phase: corev1.ClaimBound},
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
	cfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("adopt-test-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
	}
	authSvc := auth.NewServiceWithStore(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret, st)
	h := NewRouter(cfg, authSvc, st, kc, nil)

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var sess struct{ Token string `json:"token"` }
	_ = json.Unmarshal(login.Body.Bytes(), &sess)

	// 1. Backward compatibility: omitting adoptVolumes omits adoptedVolumeIds and creates 0 volumes.
	plainRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", sess.Token, map[string]any{
		"name": "plain-cluster",
	})
	if plainRes.Code != http.StatusCreated {
		t.Fatalf("expected 201 plain cluster, got %d: %s", plainRes.Code, plainRes.Body.String())
	}
	if strings.Contains(plainRes.Body.String(), "adoptedVolumeIds") {
		t.Fatalf("expected adoptedVolumeIds omitted for plain cluster create: %s", plainRes.Body.String())
	}
	vols, _ := st.ListVolumes(ctx)
	if len(vols) != 0 {
		t.Fatalf("expected 0 volumes after plain create, got %d", len(vols))
	}

	// 2. Invalid adoptVolumes spec fails with 400 and does NOT save cluster.
	badRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", sess.Token, map[string]any{
		"name": "bad-adopt",
		"adoptVolumes": []map[string]any{
			{"name": "bad-vol", "kind": "invalid-kind"},
		},
	})
	if badRes.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for invalid adoptVolumes, got %d: %s", badRes.Code, badRes.Body.String())
	}
	clustersAfterBad, _ := st.ListClusters(ctx)
	if len(clustersAfterBad) != 1 {
		t.Fatalf("expected bad create to save no cluster, got %d clusters", len(clustersAfterBad))
	}

	// 3. Adopt existing PVC (with duplicate entry in request) without scanning or creating K8s PVCs.
	adoptRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", sess.Token, map[string]any{
		"name": "adopted-cluster",
		"adoptVolumes": []map[string]any{
			{"name": "preexisting-pvc", "kind": "pvc", "capacity": "200Gi", "storageClass": "standard-rwx"},
			{"name": "preexisting-pvc", "kind": "pvc", "capacity": "200Gi"},
		},
		"scanAdoptedVolumes": false,
	})
	if adoptRes.Code != http.StatusCreated {
		t.Fatalf("expected 201 adopt cluster, got %d: %s", adoptRes.Code, adoptRes.Body.String())
	}
	var adoptPayload struct {
		ID               string               `json:"id"`
		AdoptedVolumeIDs []string             `json:"adoptedVolumeIds"`
		AdoptedVolumes   []store.VolumeRecord `json:"adoptedVolumes"`
	}
	_ = json.Unmarshal(adoptRes.Body.Bytes(), &adoptPayload)
	if len(adoptPayload.AdoptedVolumeIDs) != 1 || len(adoptPayload.AdoptedVolumes) != 1 {
		t.Fatalf("expected 1 deduplicated adopted volume, got %+v", adoptPayload)
	}
	for _, act := range typed.Actions() {
		resName := act.GetResource().Resource
		if act.GetVerb() == "create" && (resName == "namespaces" || resName == "persistentvolumeclaims") {
			t.Fatalf("cluster create adoptVolumes must not create K8s %s", resName)
		}
	}

	// 4. Adopt with scanAdoptedVolumes=true populates lastScanAt and scanResults.
	stub := k8s.NewStubClient()
	stub.SetVolumeScanArtifacts("gpuvortex-storage", "gpuvortex-model-cache", []k8s.VolumeScanArtifact{
		{RepoID: "Qwen/Qwen3-8B", Revision: "main", TargetSubpath: "models/Qwen--Qwen3-8B/main", SizeBytes: 1024, Present: true, Nodes: []string{"stub-gpu-node-0"}},
	}, []string{"stub-gpu-node-0"})
	stubH := NewRouter(cfg, authSvc, st, stub, nil)
	scanRes := doJSON(t, stubH, http.MethodPost, "/api/v1/clusters", sess.Token, map[string]any{
		"name": "adopted-scan-cluster",
		"adoptVolumes": []map[string]any{
			{"name": "gpuvortex-model-cache", "kind": "pvc", "capacity": "500Gi"},
		},
		"scanAdoptedVolumes": true,
	})
	if scanRes.Code != http.StatusCreated {
		t.Fatalf("expected 201 adopt+scan cluster, got %d: %s", scanRes.Code, scanRes.Body.String())
	}
	var scanPayload struct {
		AdoptedVolumes []store.VolumeRecord `json:"adoptedVolumes"`
		ScanResults    []struct {
			VolumeID       string `json:"volumeId"`
			ScannedAt      string `json:"scannedAt"`
			ArtifactsFound int    `json:"artifactsFound"`
		} `json:"scanResults"`
	}
	_ = json.Unmarshal(scanRes.Body.Bytes(), &scanPayload)
	if len(scanPayload.AdoptedVolumes) != 1 || scanPayload.AdoptedVolumes[0].LastScanAt == "" {
		t.Fatalf("expected lastScanAt populated on adopted volume, got %+v", scanPayload.AdoptedVolumes)
	}
	if len(scanPayload.ScanResults) != 1 || scanPayload.ScanResults[0].ArtifactsFound != 1 || scanPayload.ScanResults[0].ScannedAt == "" {
		t.Fatalf("expected scanResults with 1 artifact, got %+v", scanPayload.ScanResults)
	}

	// 5. Scan failure does NOT fail registration and redacts secrets in scanWarnings.
	failKC := &failingScanClusterClient{
		StubClient: k8s.NewStubClient(),
		scanErr:    errors.New("scan error Bearer ScanLeakSecret99"),
	}
	failH := NewRouter(cfg, authSvc, st, failKC, nil)
	failRes := doJSON(t, failH, http.MethodPost, "/api/v1/clusters", sess.Token, map[string]any{
		"name": "adopted-scan-warn-cluster",
		"adoptVolumes": []map[string]any{
			{"name": "warn-pvc", "kind": "pvc", "capacity": "100Gi"},
		},
		"scanAdoptedVolumes": true,
	})
	if failRes.Code != http.StatusCreated {
		t.Fatalf("expected 201 even when scan fails, got %d: %s", failRes.Code, failRes.Body.String())
	}
	if strings.Contains(failRes.Body.String(), "ScanLeakSecret99") || !strings.Contains(failRes.Body.String(), "scanWarnings") {
		t.Fatalf("expected redacted scanWarnings on scan failure, got %s", failRes.Body.String())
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

func TestRuntimeConfigDiagnoseAndLogsEndpoints(t *testing.T) {
	ctx := context.Background()
	now := time.Now().UTC().Truncate(time.Second)
	cfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("phase1-pr13-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
	}
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)

	// 1. Auth required on all four new endpoints.
	unauthHandler := newTestHandler()
	for _, ep := range []struct{ method, path string }{
		{http.MethodGet, "/api/v1/deployments/dep-x/runtime-config"},
		{http.MethodPatch, "/api/v1/deployments/dep-x/runtime-config"},
		{http.MethodGet, "/api/v1/deployments/dep-x/diagnose"},
		{http.MethodGet, "/api/v1/deployments/dep-x/logs"},
	} {
		res := doJSON(t, unauthHandler, ep.method, ep.path, "", nil)
		if res.Code != http.StatusUnauthorized {
			t.Fatalf("expected 401 on %s %s, got %d", ep.method, ep.path, res.Code)
		}
	}

	// 2. Live runtime-config, dryRun diff, apply patch with HF_TOKEN valueFrom preservation, and 422 guards.
	typed := kubefake.NewSimpleClientset(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "h100-0"},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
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
	st := store.NewMemoryStore()
	h := NewRouter(cfg, authSvc, st, kc, nil)

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var tok struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &tok)

	clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{"name": "ops-cluster"})
	var cls store.ClusterRecord
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)

	depRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":      "live-ops",
		"clusterId": cls.ID,
		"model":     "Qwen/Qwen3-8B",
		"preset":    "dynamo-kv-router",
		"engine":    "vllm",
		"replicas":  1,
	})
	if depRes.Code != http.StatusCreated {
		t.Fatalf("create deployment: %d %s", depRes.Code, depRes.Body.String())
	}
	var dep store.DeploymentRecord
	_ = json.Unmarshal(depRes.Body.Bytes(), &dep)

	// GET runtime-config.
	rcRes := doJSON(t, h, http.MethodGet, "/api/v1/deployments/"+dep.ID+"/runtime-config", tok.Token, nil)
	if rcRes.Code != http.StatusOK {
		t.Fatalf("GET runtime-config: %d %s", rcRes.Code, rcRes.Body.String())
	}
	if !strings.Contains(rcRes.Body.String(), `"protectedEnvKeys":["HF_TOKEN"]`) || !strings.Contains(rcRes.Body.String(), `"DYN_ROUTER_MODE":"kv"`) || !strings.Contains(rcRes.Body.String(), `"source":"live"`) {
		t.Fatalf("unexpected runtime-config body: %s", rcRes.Body.String())
	}

	// PATCH dryRun=true returns unified diff without mutating store or K8s CR.
	dryRes := doJSON(t, h, http.MethodPatch, "/api/v1/deployments/"+dep.ID+"/runtime-config?dryRun=true", tok.Token, map[string]any{
		"components": map[string]any{
			"worker": map[string]any{
				"replicas": 2,
				"env":      map[string]string{"VLLM_LOGGING_LEVEL": "DEBUG"},
			},
		},
	})
	if dryRes.Code != http.StatusOK {
		t.Fatalf("PATCH dryRun: %d %s", dryRes.Code, dryRes.Body.String())
	}
	dryBody := dryRes.Body.String()
	if !strings.Contains(dryBody, `"dryRun":true`) || !strings.Contains(dryBody, `"applied":false`) || !strings.Contains(dryBody, `"changed":true`) || !strings.Contains(dryBody, "@@") {
		t.Fatalf("unexpected dryRun body: %s", dryBody)
	}
	storedAfterDry, _, _ := st.GetDeployment(ctx, dep.ID)
	if storedAfterDry.Replicas != 1 {
		t.Fatalf("dryRun must not mutate stored replicas, got %d", storedAfterDry.Replicas)
	}

	// 422 protected_env_immutable.
	protOverwrite := doJSON(t, h, http.MethodPatch, "/api/v1/deployments/"+dep.ID+"/runtime-config", tok.Token, map[string]any{
		"components": map[string]any{
			"worker": map[string]any{"env": map[string]string{"HF_TOKEN": "plain"}},
		},
	})
	if protOverwrite.Code != http.StatusUnprocessableEntity || !strings.Contains(protOverwrite.Body.String(), "protected_env_immutable") {
		t.Fatalf("expected 422 protected_env_immutable overwrite, got %d: %s", protOverwrite.Code, protOverwrite.Body.String())
	}
	protUnset := doJSON(t, h, http.MethodPatch, "/api/v1/deployments/"+dep.ID+"/runtime-config", tok.Token, map[string]any{
		"components": map[string]any{
			"worker": map[string]any{"unsetEnv": []string{"HF_TOKEN"}},
		},
	})
	if protUnset.Code != http.StatusUnprocessableEntity || !strings.Contains(protUnset.Body.String(), "protected_env_immutable") {
		t.Fatalf("expected 422 protected_env_immutable unset, got %d: %s", protUnset.Code, protUnset.Body.String())
	}

	// 422 secret_in_runtime_config.
	for _, secretVal := range []string{"hf_AbCdEf1234567890", "Bearer secret-tok-999", "https://u:p@reg.internal/m"} {
		secRes := doJSON(t, h, http.MethodPatch, "/api/v1/deployments/"+dep.ID+"/runtime-config", tok.Token, map[string]any{
			"components": map[string]any{
				"worker": map[string]any{"env": map[string]string{"CUSTOM_CFG": secretVal}},
			},
		})
		if secRes.Code != http.StatusUnprocessableEntity || !strings.Contains(secRes.Body.String(), "secret_in_runtime_config") {
			t.Fatalf("expected 422 secret_in_runtime_config for %q, got %d: %s", secretVal, secRes.Code, secRes.Body.String())
		}
	}

	// PATCH dryRun=false applies rolling update, updates store, and preserves gpuvortex-hf-token valueFrom.
	applyRes := doJSON(t, h, http.MethodPatch, "/api/v1/deployments/"+dep.ID+"/runtime-config", tok.Token, map[string]any{
		"dryRun": false,
		"components": map[string]any{
			"worker": map[string]any{
				"replicas":    2,
				"maxModelLen": 16384,
				"env":         map[string]string{"VLLM_LOGGING_LEVEL": "DEBUG"},
			},
		},
	})
	if applyRes.Code != http.StatusOK {
		t.Fatalf("PATCH apply: %d %s", applyRes.Code, applyRes.Body.String())
	}
	if !strings.Contains(applyRes.Body.String(), `"applied":true`) {
		t.Fatalf("expected applied=true, got %s", applyRes.Body.String())
	}
	storedAfterApply, _, _ := st.GetDeployment(ctx, dep.ID)
	if storedAfterApply.Replicas != 2 || !strings.Contains(storedAfterApply.Manifest, "gpuvortex-hf-token") || !strings.Contains(storedAfterApply.Manifest, "secretKeyRef") || !strings.Contains(storedAfterApply.Manifest, "VLLM_LOGGING_LEVEL") {
		t.Fatalf("unexpected stored deployment after patch: replicas=%d manifest:\n%s", storedAfterApply.Replicas, storedAfterApply.Manifest)
	}

	// 3. Diagnose classifies all categories, redacts secrets, flags untrustedText, and degrades gracefully on 403.
	_, _ = typed.CoreV1().Pods(dep.Namespace).Create(ctx, &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "dynamo-worker-pending", Namespace: dep.Namespace, CreationTimestamp: metav1.NewTime(now)},
		Status: corev1.PodStatus{
			Phase: corev1.PodPending,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodScheduled, Status: corev1.ConditionFalse, Reason: "Unschedulable", Message: "insufficient GPUs"},
			},
		},
	}, metav1.CreateOptions{})
	_, _ = typed.CoreV1().Events(dep.Namespace).Create(ctx, &corev1.Event{
		ObjectMeta:     metav1.ObjectMeta{Name: "ev-mount", Namespace: dep.Namespace},
		Type:           "Warning",
		Reason:         "FailedMount",
		Message:        "MountVolume failed https://u:pw@nas.internal/vol",
		InvolvedObject: corev1.ObjectReference{Kind: "Pod", Name: "dynamo-worker-pending"},
		Count:          2,
		LastTimestamp:  metav1.NewTime(now),
	}, metav1.CreateOptions{})
	_, _ = typed.CoreV1().Events(dep.Namespace).Create(ctx, &corev1.Event{
		ObjectMeta:     metav1.ObjectMeta{Name: "ev-dra", Namespace: dep.Namespace},
		Type:           "Warning",
		Reason:         "ClaimAllocationFailed",
		Message:        "ResourceClaim gpu-0 unavailable",
		InvolvedObject: corev1.ObjectReference{Kind: "ResourceClaim", Name: "gpu-0"},
		Count:          1,
		LastTimestamp:  metav1.NewTime(now),
	}, metav1.CreateOptions{})
	_, _ = typed.CoreV1().Events(dep.Namespace).Create(ctx, &corev1.Event{
		ObjectMeta:     metav1.ObjectMeta{Name: "ev-pull", Namespace: dep.Namespace},
		Type:           "Warning",
		Reason:         "ImagePullBackOff",
		Message:        "ErrImagePull hf_leaktoken123456",
		InvolvedObject: corev1.ObjectReference{Kind: "Pod", Name: "dynamo-worker-pending"},
		Count:          1,
		LastTimestamp:  metav1.NewTime(now),
	}, metav1.CreateOptions{})
	_, _ = typed.CoreV1().Events(dep.Namespace).Create(ctx, &corev1.Event{
		ObjectMeta:     metav1.ObjectMeta{Name: "ev-backoff", Namespace: dep.Namespace},
		Type:           "Warning",
		Reason:         "CrashLoopBackOff",
		Message:        "Back-off restarting container main",
		InvolvedObject: corev1.ObjectReference{Kind: "Pod", Name: "dynamo-worker-pending"},
		Count:          3,
		LastTimestamp:  metav1.NewTime(now),
	}, metav1.CreateOptions{})
	_, _ = typed.CoreV1().Events(dep.Namespace).Create(ctx, &corev1.Event{
		ObjectMeta:     metav1.ObjectMeta{Name: "ev-other", Namespace: dep.Namespace},
		Type:           "Warning",
		Reason:         "NodePressureNotice",
		Message:        "custom warning surfaced",
		InvolvedObject: corev1.ObjectReference{Kind: "Pod", Name: "dynamo-worker-pending"},
		Count:          1,
		LastTimestamp:  metav1.NewTime(now),
	}, metav1.CreateOptions{})

	diagRes := doJSON(t, h, http.MethodGet, "/api/v1/deployments/"+dep.ID+"/diagnose", tok.Token, nil)
	if diagRes.Code != http.StatusOK {
		t.Fatalf("GET diagnose: %d %s", diagRes.Code, diagRes.Body.String())
	}
	diagBody := diagRes.Body.String()
	for _, want := range []string{`"untrustedText":true`, `"scheduling"`, `"volume_mount"`, `"resource_claim"`, `"image_pull"`, `"crash_backoff"`, `"warning"`, `[REDACTED_HF_TOKEN]`, `https://[REDACTED]@nas.internal/vol`} {
		if !strings.Contains(diagBody, want) {
			t.Fatalf("diagnose response missing %q: %s", want, diagBody)
		}
	}
	if strings.Contains(diagBody, "hf_leaktoken123456") || strings.Contains(diagBody, "u:pw@") {
		t.Fatalf("diagnose leaked credential: %s", diagBody)
	}

	// 403 Forbidden on pods and events degrades gracefully to 200 with warnings.
	typed.PrependReactor("list", "pods", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "pods"}, "", errors.New("denied"))
	})
	typed.PrependReactor("list", "events", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "events"}, "", errors.New("denied"))
	})
	diag403 := doJSON(t, h, http.MethodGet, "/api/v1/deployments/"+dep.ID+"/diagnose", tok.Token, nil)
	if diag403.Code != http.StatusOK || !strings.Contains(diag403.Body.String(), "403 Forbidden") {
		t.Fatalf("expected 200 degraded diagnose on 403, got %d: %s", diag403.Code, diag403.Body.String())
	}

	// 4. GET /logs via httptest.NewServer-backed KubeClient: auto-selects unhealthy pod, redacts, caps at 64 KiB, and returns 403 when forbidden.
	var logMode string
	logSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/pods") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"kind":"PodList","apiVersion":"v1",
				"items":[
					{"metadata":{"name":"dynamo-frontend-0","namespace":"` + dep.Namespace + `"},"status":{"phase":"Running","conditions":[{"type":"Ready","status":"True"}],"containerStatuses":[{"name":"main","ready":true,"state":{"running":{}}}]}},
					{"metadata":{"name":"dynamo-worker-bad","namespace":"` + dep.Namespace + `"},"status":{"phase":"Running","conditions":[{"type":"Ready","status":"False"}],"containerStatuses":[{"name":"main","ready":false,"state":{"waiting":{"reason":"CrashLoopBackOff"}}}]}}
				]
			}`))
			return
		}
		if strings.HasSuffix(r.URL.Path, "/log") {
			if logMode == "forbidden" {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusForbidden)
				_, _ = w.Write([]byte(`{"kind":"Status","apiVersion":"v1","status":"Failure","message":"forbidden","reason":"Forbidden","code":403}`))
				return
			}
			if !strings.Contains(r.URL.Path, "dynamo-worker-bad") {
				http.Error(w, "expected auto-selected unhealthy pod, got "+r.URL.Path, http.StatusBadRequest)
				return
			}
			w.Header().Set("Content-Type", "text/plain")
			_, _ = w.Write([]byte("HF_TOKEN=hf_logsecret123456\nAuthorization: Bearer my-bearer-secret\nhttps://svc:pw99@cache.local/m\n" + strings.Repeat("z", 70000)))
			return
		}
		http.NotFound(w, r)
	}))
	defer logSrv.Close()

	logCS, err := kubernetes.NewForConfig(&rest.Config{Host: logSrv.URL})
	if err != nil {
		t.Fatalf("NewForConfig logSrv: %v", err)
	}
	logKC := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
		return k8s.ClientBundle{Typed: logCS, Dynamic: dyn}, nil
	})
	logHandler := NewRouter(cfg, authSvc, st, logKC, nil)

	logRes := doJSON(t, logHandler, http.MethodGet, "/api/v1/deployments/"+dep.ID+"/logs", tok.Token, nil)
	if logRes.Code != http.StatusOK {
		t.Fatalf("GET logs: %d %s", logRes.Code, logRes.Body.String())
	}
	var logPayload k8s.PodLogResponse
	if err := json.Unmarshal(logRes.Body.Bytes(), &logPayload); err != nil {
		t.Fatalf("unmarshal logs: %v", err)
	}
	if logPayload.PodName != "dynamo-worker-bad" || !logPayload.UntrustedText || !logPayload.Truncated || logPayload.Bytes <= 0 || logPayload.Bytes > int(k8s.MaxPodLogBytes) {
		t.Fatalf("unexpected log payload metadata: pod=%s untrusted=%v truncated=%v bytes=%d", logPayload.PodName, logPayload.UntrustedText, logPayload.Truncated, logPayload.Bytes)
	}
	for _, secret := range []string{"hf_logsecret123456", "my-bearer-secret", "svc:pw99"} {
		if strings.Contains(logPayload.Content, secret) {
			t.Fatalf("GET /logs leaked %q", secret)
		}
	}
	if !strings.Contains(logPayload.Content, "[REDACTED_HF_TOKEN]") || !strings.Contains(logPayload.Content, "Bearer [REDACTED]") {
		t.Fatalf("expected redaction markers in log content")
	}

	logMode = "forbidden"
	log403 := doJSON(t, logHandler, http.MethodGet, "/api/v1/deployments/"+dep.ID+"/logs?pod=dynamo-worker-bad", tok.Token, nil)
	if log403.Code != http.StatusForbidden || !strings.Contains(log403.Body.String(), "rbac_forbidden") {
		t.Fatalf("expected 403 rbac_forbidden on forbidden logs, got %d: %s", log403.Code, log403.Body.String())
	}
}

func TestModelCacheJobsScanDeleteAndStorageIsolation(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "storage-jobs.db")
	st, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore: %v", err)
	}
	defer st.Close()

	typed := kubefake.NewSimpleClientset(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-node-0"},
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
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-node-blocked"},
			Spec: corev1.NodeSpec{
				Taints: []corev1.Taint{
					{Key: "node.kubernetes.io/unschedulable", Effect: corev1.TaintEffectNoSchedule},
				},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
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
	cfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("phase1-pr14-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
	}
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)
	h := NewRouter(cfg, authSvc, st, kc, nil)

	// New endpoints require admin authentication.
	if res := doJSON(t, h, http.MethodDelete, "/api/v1/storage/models/mdl-1", "", nil); res.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 deleting model without token, got %d", res.Code)
	}
	if res := doJSON(t, h, http.MethodPost, "/api/v1/storage/volumes/vol-1/scan", "", nil); res.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 scanning volume without token, got %d", res.Code)
	}

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
		"username": "admin",
		"password": "secret",
	})
	var tok struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &tok)

	clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{"name": "storage-cls"})
	var cls store.ClusterRecord
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)

	volRes := doJSON(t, h, http.MethodPost, "/api/v1/storage/volumes", tok.Token, map[string]string{
		"clusterId": cls.ID,
		"name":      "shared-nfs-vol",
		"kind":      "nfs",
		"capacity":  "200Gi",
		"path":      "/mnt/nfs",
	})
	if volRes.Code != http.StatusCreated {
		t.Fatalf("create volume: %d %s", volRes.Code, volRes.Body.String())
	}
	var vol store.VolumeRecord
	_ = json.Unmarshal(volRes.Body.Bytes(), &vol)

	mdlRes := doJSON(t, h, http.MethodPost, "/api/v1/storage/models", tok.Token, map[string]string{
		"clusterId": cls.ID,
		"volumeId":  vol.ID,
		"repoId":    "Qwen/Qwen3-8B",
		"revision":  "main",
	})
	if mdlRes.Code != http.StatusCreated {
		t.Fatalf("create model cache: %d %s", mdlRes.Code, mdlRes.Body.String())
	}
	var mdl store.ModelCacheRecord
	_ = json.Unmarshal(mdlRes.Body.Bytes(), &mdl)
	if mdl.Status != "pending" || mdl.JobName == "" {
		t.Fatalf("expected pending model cache with real jobName, got %+v", mdl)
	}

	// Verify real batch/v1 Job in gpuvortex-storage with optional gpuvortex-hf-token and safe static tolerations only.
	job, err := typed.BatchV1().Jobs("gpuvortex-storage").Get(ctx, mdl.JobName, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("expected batch/v1 job %s in gpuvortex-storage: %v", mdl.JobName, err)
	}
	if len(job.Spec.Template.Spec.Tolerations) != 1 || job.Spec.Template.Spec.Tolerations[0].Key != "nvidia.com/gpu" {
		t.Fatalf("expected only safe static toleration on cache job, got %+v", job.Spec.Template.Spec.Tolerations)
	}
	foundHFSecret := false
	for _, env := range job.Spec.Template.Spec.Containers[0].Env {
		if env.Name == "HF_TOKEN" && env.ValueFrom != nil && env.ValueFrom.SecretKeyRef != nil {
			ref := env.ValueFrom.SecretKeyRef
			if ref.Name == "gpuvortex-hf-token" && ref.Key == "HF_TOKEN" && ref.Optional != nil && *ref.Optional {
				foundHFSecret = true
			}
		}
	}
	if !foundHFSecret {
		t.Fatalf("expected optional gpuvortex-hf-token secretKeyRef on cache job, got %+v", job.Spec.Template.Spec.Containers[0].Env)
	}

	// Transition Job to succeeded and verify GET /api/v1/storage/models reconciles to ready.
	job.Status.Succeeded = 1
	if job.Annotations == nil {
		job.Annotations = map[string]string{}
	}
	job.Annotations["gpuvortex.ai/size-bytes"] = "2048"
	if _, err := typed.BatchV1().Jobs("gpuvortex-storage").Update(ctx, job, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("update job status: %v", err)
	}
	listRes := doJSON(t, h, http.MethodGet, "/api/v1/storage/models", tok.Token, nil)
	if listRes.Code != http.StatusOK || !strings.Contains(listRes.Body.String(), `"status":"ready"`) || !strings.Contains(listRes.Body.String(), `"sizeBytes":2048`) {
		t.Fatalf("expected reconciled ready model with sizeBytes=2048, got %d %s", listRes.Code, listRes.Body.String())
	}

	// Scan volume updates lastScanAt.
	scanRes := doJSON(t, h, http.MethodPost, "/api/v1/storage/volumes/"+vol.ID+"/scan", tok.Token, nil)
	if scanRes.Code != http.StatusOK || !strings.Contains(scanRes.Body.String(), `"lastScanAt":"`) {
		t.Fatalf("expected 200 scan response with lastScanAt, got %d %s", scanRes.Code, scanRes.Body.String())
	}

	// Creating and deleting a deployment never touches gpuvortex-storage volumes or cached models.
	depRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":               "cache-consumer",
		"clusterId":          cls.ID,
		"model":              "Qwen/Qwen3-8B",
		"modelCacheVolumeId": vol.ID,
	})
	if depRes.Code != http.StatusCreated {
		t.Fatalf("create deployment: %d %s", depRes.Code, depRes.Body.String())
	}
	var dep store.DeploymentRecord
	_ = json.Unmarshal(depRes.Body.Bytes(), &dep)
	delDep := doJSON(t, h, http.MethodDelete, "/api/v1/deployments/"+dep.ID, tok.Token, nil)
	if delDep.Code != http.StatusOK {
		t.Fatalf("delete deployment: %d %s", delDep.Code, delDep.Body.String())
	}
	if _, ok, _ := st.GetVolume(ctx, vol.ID); !ok {
		t.Fatal("deleting deployment must never delete storage volume")
	}
	if _, ok, _ := st.GetModelCache(ctx, mdl.ID); !ok {
		t.Fatal("deleting deployment must never delete cached model")
	}

	// Deleting the model cache removes only the model entry and preserves the volume.
	delMdl := doJSON(t, h, http.MethodDelete, "/api/v1/storage/models/"+mdl.ID, tok.Token, nil)
	if delMdl.Code != http.StatusOK || !strings.Contains(delMdl.Body.String(), `"deleted":true`) {
		t.Fatalf("delete model cache: %d %s", delMdl.Code, delMdl.Body.String())
	}
	if _, ok, _ := st.GetVolume(ctx, vol.ID); !ok {
		t.Fatal("deleting model cache must never delete storage volume")
	}
	if _, err := typed.CoreV1().PersistentVolumeClaims("gpuvortex-storage").Get(ctx, "shared-nfs-vol", metav1.GetOptions{}); err != nil {
		t.Fatalf("expected PVC preserved after deleting model cache: %v", err)
	}
}

func TestNamespacePoolOrphansAsyncDeleteAndTelemetryRoutes(t *testing.T) {
	ctx := context.Background()
	promSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query().Get("query")
		w.Header().Set("Content-Type", "application/json")
		switch {
		case q == "1":
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"scalar","result":[1700000000,"1"]}}`))
		case strings.Contains(q, "DCGM_FI_DEV_GPU_UTIL"):
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[{"metric":{"instance":"POOL-NODE-0.prod.local:9400"},"value":[1700000000,"55.5"]}]}}`))
		default:
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[]}}`))
		}
	}))
	defer promSrv.Close()

	var oneReplica int32 = 1
	typed := kubefake.NewSimpleClientset(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "pool-node-0"},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-storage"}},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-run-stale"}},
		&corev1.Service{
			ObjectMeta: metav1.ObjectMeta{Name: "prometheus", Namespace: "monitoring", Labels: map[string]string{"app.kubernetes.io/name": "prometheus"}},
			Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Port: 9090}}},
		},
		&appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{Name: "grafana", Namespace: "monitoring", Labels: map[string]string{"app.kubernetes.io/name": "grafana"}},
			Spec:       appsv1.DeploymentSpec{Replicas: &oneReplica},
			Status:     appsv1.DeploymentStatus{AvailableReplicas: 1, ReadyReplicas: 1},
		},
	)
	if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
		fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.5"}
	}
	dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
		k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
	})
	kc := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
		return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
	})
	kc.SetNamespacePoolPrefix("gpuvortex-run-pool-")

	cfg := config.Config{
		AdminUsername:            "admin",
		AdminPassword:            "secret",
		SessionSecret:            []byte("pr15-router-secret"),
		NamespacePrefix:          "gpuvortex-run-",
		NamespacePoolMode:        config.NamespacePoolModePool,
		NamespacePoolPrefix:      "gpuvortex-run-pool-",
		InstanceID:               "ctrl-router-1",
		PrometheusURL:            promSrv.URL,
		DeleteSyncTimeoutSeconds: 1,
		StorageNamespace:         "gpuvortex-storage",
	}
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)
	st := store.NewMemoryStore()
	h := NewRouter(cfg, authSvc, st, kc, nil)

	// New orphan routes require admin auth.
	if unauth := doJSON(t, h, http.MethodGet, "/api/v1/deployments/orphans", "", nil); unauth.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 on GET /orphans without auth, got %d", unauth.Code)
	}
	if unauth := doJSON(t, h, http.MethodPost, "/api/v1/deployments/orphans/clean", "", map[string]any{"clusterId": "x"}); unauth.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 on POST /orphans/clean without auth, got %d", unauth.Code)
	}

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var tok struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &tok)

	clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{"name": "pool-prod"})
	var cls store.ClusterRecord
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)

	// Pool mode deployment claims gpuvortex-run-pool-01 with a Lease.
	depRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":      "pooled-qwen",
		"clusterId": cls.ID,
		"model":     "Qwen/Qwen3-8B",
	})
	if depRes.Code != http.StatusCreated {
		t.Fatalf("pool create: %d %s", depRes.Code, depRes.Body.String())
	}
	var dep store.DeploymentRecord
	_ = json.Unmarshal(depRes.Body.Bytes(), &dep)
	if dep.Namespace != "gpuvortex-run-pool-01" {
		t.Fatalf("expected pooled namespace gpuvortex-run-pool-01, got %q", dep.Namespace)
	}

	// Orphan scan sees only gpuvortex-run-stale (skips active pool lease & gpuvortex-storage).
	orphansRes := doJSON(t, h, http.MethodGet, "/api/v1/deployments/orphans?clusterId="+cls.ID, tok.Token, nil)
	if orphansRes.Code != http.StatusOK || !strings.Contains(orphansRes.Body.String(), "gpuvortex-run-stale") || strings.Contains(orphansRes.Body.String(), "gpuvortex-run-pool-01") || strings.Contains(orphansRes.Body.String(), "gpuvortex-storage") {
		t.Fatalf("unexpected orphan list: %d %s", orphansRes.Code, orphansRes.Body.String())
	}

	// Safe clean removes only gpuvortex-run-stale.
	cleanRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments/orphans/clean", tok.Token, map[string]any{
		"clusterId":  cls.ID,
		"namespaces": []string{"gpuvortex-storage", "gpuvortex-run-pool-01", "gpuvortex-run-stale"},
	})
	if cleanRes.Code != http.StatusOK || !strings.Contains(cleanRes.Body.String(), `"deleted":["gpuvortex-run-stale"]`) {
		t.Fatalf("unexpected orphan clean: %d %s", cleanRes.Code, cleanRes.Body.String())
	}

	// Telemetry overview returns real probed stack + matched Prometheus metric.
	telRes := doJSON(t, h, http.MethodGet, "/api/v1/telemetry/overview", tok.Token, nil)
	if telRes.Code != http.StatusOK {
		t.Fatalf("telemetry overview: %d %s", telRes.Code, telRes.Body.String())
	}
	telBody := telRes.Body.String()
	if !strings.Contains(telBody, `"serviceName":"prometheus"`) || !strings.Contains(telBody, `"gpuUtilizationPct":55.5`) || !strings.Contains(telBody, `"status":"not_found"`) {
		t.Fatalf("expected live probed stack and Prometheus GPU metric in overview: %s", telBody)
	}

	// Deleting deployment releases Lease cleanly and keeps pool namespace intact.
	delRes := doJSON(t, h, http.MethodDelete, "/api/v1/deployments/"+dep.ID, tok.Token, nil)
	if delRes.Code != http.StatusOK || !strings.Contains(delRes.Body.String(), `"deleted":true`) {
		t.Fatalf("delete pooled deployment: %d %s", delRes.Code, delRes.Body.String())
	}
	if _, err := typed.CoreV1().Namespaces().Get(ctx, "gpuvortex-run-pool-01", metav1.GetOptions{}); err != nil {
		t.Fatalf("expected pooled namespace preserved after release: %v", err)
	}

	// Verify async 202 Accepted on slow delete via StubClient through router.
	stub := k8s.NewStubClient()
	stub.SetDeleteDelay(1150 * time.Millisecond)
	stubStore := store.NewMemoryStore()
	stubRouter := NewRouter(cfg, authSvc, stubStore, stub, nil)
	stubClsRes := doJSON(t, stubRouter, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{"name": "stub-slow"})
	var stubCls store.ClusterRecord
	_ = json.Unmarshal(stubClsRes.Body.Bytes(), &stubCls)
	stubDepRes := doJSON(t, stubRouter, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":      "slow-router-dep",
		"clusterId": stubCls.ID,
		"model":     "Qwen/Qwen3-8B",
	})
	var stubDep store.DeploymentRecord
	_ = json.Unmarshal(stubDepRes.Body.Bytes(), &stubDep)
	slowDel := doJSON(t, stubRouter, http.MethodDelete, "/api/v1/deployments/"+stubDep.ID, tok.Token, nil)
	if slowDel.Code != http.StatusAccepted || !strings.Contains(slowDel.Body.String(), `"status":"deleting"`) {
		t.Fatalf("expected 202 Accepted on slow router delete, got %d: %s", slowDel.Code, slowDel.Body.String())
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if _, found, _ := stubStore.GetDeployment(ctx, stubDep.ID); !found {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if _, found, _ := stubStore.GetDeployment(ctx, stubDep.ID); found {
		t.Fatal("expected async router delete to finish in background")
	}
}

func TestEstimateEndpointsAuthAndSQLitePersistence(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "estimate-router.db")

	cfg := config.Config{
		AdminUsername:            "admin",
		AdminPassword:            "secret",
		SessionSecret:            []byte("estimate-router-secret"),
		NamespacePrefix:          "gpuvortex-run-",
		StorageNamespace:         "gpuvortex-storage",
		AISimulateMode:           config.AISimulateModeStub,
		AISimulateMaxConcurrency: 2,
		AISimulateTimeoutSeconds: 30,
	}
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)

	// Boot 1: verify auth enforcement, stub happy paths, validation, and SQLite writes.
	st1, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore boot1: %v", err)
	}
	h1 := NewRouter(cfg, authSvc, st1, k8s.NewStubClient(), nil)

	// All estimate routes require admin auth.
	for _, tc := range []struct{ method, path string }{
		{http.MethodGet, "/api/v1/estimate/status"},
		{http.MethodPost, "/api/v1/estimate/support"},
		{http.MethodPost, "/api/v1/estimate/replay"},
		{http.MethodPost, "/api/v1/estimate/recommend"},
		{http.MethodGet, "/api/v1/estimate/runs"},
		{http.MethodGet, "/api/v1/estimate/runs/est-123"},
	} {
		unauth := doJSON(t, h1, tc.method, tc.path, "", nil)
		if unauth.Code != http.StatusUnauthorized {
			t.Fatalf("%s %s: expected 401 without token, got %d", tc.method, tc.path, unauth.Code)
		}
	}

	login := doJSON(t, h1, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
		"username": "admin",
		"password": "secret",
	})
	var tok struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &tok)

	statusRes := doJSON(t, h1, http.MethodGet, "/api/v1/estimate/status", tok.Token, nil)
	if statusRes.Code != http.StatusOK || !strings.Contains(statusRes.Body.String(), `"available":true`) || !strings.Contains(statusRes.Body.String(), `"aisimulate-engine-replay-v1"`) {
		t.Fatalf("unexpected /estimate/status: %d %s", statusRes.Code, statusRes.Body.String())
	}

	supRes := doJSON(t, h1, http.MethodPost, "/api/v1/estimate/support", tok.Token, map[string]any{
		"model":  "Qwen/Qwen3-8B",
		"gpuSku": "H100-80GB",
		"engine": "vllm",
	})
	if supRes.Code != http.StatusOK || !strings.Contains(supRes.Body.String(), `"supported":true`) {
		t.Fatalf("unexpected /estimate/support: %d %s", supRes.Code, supRes.Body.String())
	}

	replayRes := doJSON(t, h1, http.MethodPost, "/api/v1/estimate/replay", tok.Token, map[string]any{
		"model":  "Qwen/Qwen3-8B",
		"preset": "dynamo-disagg",
		"engine": "vllm",
		"workload": map[string]any{
			"inputTokens":       512,
			"outputTokens":      128,
			"targetConcurrency": 12,
		},
	})
	if replayRes.Code != http.StatusOK {
		t.Fatalf("unexpected /estimate/replay: %d %s", replayRes.Code, replayRes.Body.String())
	}
	var replayPayload struct {
		RunID          string `json:"runId"`
		RuntimeProfile string `json:"runtimeProfile"`
	}
	_ = json.Unmarshal(replayRes.Body.Bytes(), &replayPayload)
	if replayPayload.RunID == "" || replayPayload.RuntimeProfile != "aisimulate-engine-replay-v1" {
		t.Fatalf("unexpected replay payload: %+v", replayPayload)
	}

	recRes := doJSON(t, h1, http.MethodPost, "/api/v1/estimate/recommend", tok.Token, map[string]any{
		"model":     "Qwen/Qwen3-8B",
		"objective": "find_configuration",
		"strategy":  "pareto",
		"workload": map[string]any{
			"inputTokens":       512,
			"outputTokens":      128,
			"targetConcurrency": 16,
		},
		"searchSpace": map[string]any{
			"maxTotalGpus": 8,
		},
	})
	if recRes.Code != http.StatusOK || !strings.Contains(recRes.Body.String(), `"candidates"`) {
		t.Fatalf("unexpected /estimate/recommend: %d %s", recRes.Code, recRes.Body.String())
	}

	badWorkload := doJSON(t, h1, http.MethodPost, "/api/v1/estimate/replay", tok.Token, map[string]any{
		"model": "Qwen/Qwen3-8B",
		"workload": map[string]any{
			"targetConcurrency": 8,
			"targetRequestRate": 1.5,
		},
	})
	if badWorkload.Code != http.StatusBadRequest || !strings.Contains(badWorkload.Body.String(), "invalid_workload") {
		t.Fatalf("expected 400 invalid_workload, got %d: %s", badWorkload.Code, badWorkload.Body.String())
	}

	badOffload := doJSON(t, h1, http.MethodPost, "/api/v1/estimate/replay", tok.Token, map[string]any{
		"model":  "Qwen/Qwen3-8B",
		"engine": "sglang",
		"offload": map[string]any{
			"enabled":              true,
			"prefixCachingEnabled": true,
			"cpuKvCacheGiB":        16,
		},
	})
	if badOffload.Code != http.StatusUnprocessableEntity || !strings.Contains(badOffload.Body.String(), "invalid_offload_config") {
		t.Fatalf("expected 422 invalid_offload_config, got %d: %s", badOffload.Code, badOffload.Body.String())
	}

	if err := st1.Close(); err != nil {
		t.Fatalf("close st1: %v", err)
	}

	// Boot 2: verify runs survived SQLite restart.
	st2, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore boot2: %v", err)
	}
	defer st2.Close()
	h2 := NewRouter(cfg, authSvc, st2, k8s.NewStubClient(), nil)

	listRes := doJSON(t, h2, http.MethodGet, "/api/v1/estimate/runs", tok.Token, nil)
	if listRes.Code != http.StatusOK {
		t.Fatalf("list runs after restart: %d %s", listRes.Code, listRes.Body.String())
	}
	var listPayload struct {
		Items []store.EstimateRun `json:"items"`
	}
	if err := json.Unmarshal(listRes.Body.Bytes(), &listPayload); err != nil {
		t.Fatalf("unmarshal runs: %v", err)
	}
	if len(listPayload.Items) != 3 {
		t.Fatalf("expected 3 persisted estimate runs after restart, got %d: %+v", len(listPayload.Items), listPayload.Items)
	}

	getRes := doJSON(t, h2, http.MethodGet, "/api/v1/estimate/runs/"+replayPayload.RunID, tok.Token, nil)
	if getRes.Code != http.StatusOK || !strings.Contains(getRes.Body.String(), replayPayload.RunID) {
		t.Fatalf("get replay run after restart: %d %s", getRes.Code, getRes.Body.String())
	}

	// Unavailable external provider modes report available=false and return 503 with zero fallback.
	for _, mode := range []string{config.AISimulateModeHTTP, config.AISimulateModeSubprocess} {
		uCfg := cfg
		uCfg.AISimulateMode = mode
		uRouter := NewRouter(uCfg, authSvc, store.NewMemoryStore(), k8s.NewStubClient(), nil)

		uStatus := doJSON(t, uRouter, http.MethodGet, "/api/v1/estimate/status", tok.Token, nil)
		if uStatus.Code != http.StatusOK || !strings.Contains(uStatus.Body.String(), `"available":false`) {
			t.Fatalf("mode %s: expected available=false on status, got %d: %s", mode, uStatus.Code, uStatus.Body.String())
		}

		uReplay := doJSON(t, uRouter, http.MethodPost, "/api/v1/estimate/replay", tok.Token, map[string]any{
			"model": "Qwen/Qwen3-8B",
		})
		if uReplay.Code != http.StatusServiceUnavailable || !strings.Contains(uReplay.Body.String(), "estimate_provider_unavailable") {
			t.Fatalf("mode %s: expected 503 estimate_provider_unavailable, got %d: %s", mode, uReplay.Code, uReplay.Body.String())
		}
		if strings.Contains(uReplay.Body.String(), "ttftMs") {
			t.Fatalf("mode %s: unexpected fallback metrics in 503 body: %s", mode, uReplay.Body.String())
		}
	}
}

func TestEstimateHTTPAndSubprocessProvidersEndToEnd(t *testing.T) {
	const sidecarToken = "router-sidecar-token"
	sidecar := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","available":true,"provider":"aisimulate-bridge","runtimeProfile":"aisimulate-engine-replay-v1"}`))
		case "/v1/replay":
			if r.Header.Get("Authorization") != "Bearer "+sidecarToken {
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"status":"error","error":"unauthorized"}`))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"runtimeProfile":"aisimulate-engine-replay-v1","model":"Qwen/Qwen3-8B","gpuSku":"H100-80GB","preset":"dynamo-agg","engine":"vllm","engineVersion":"0.8.4","quantization":"bf16","totalGpus":1,"ttftMs":19.5,"tpotMs":7.2,"itlMs":7.5,"e2eMs":935.0,"throughputTokensPerSec":1600.0,"requestRateRps":12.5,"prefixCacheReusedRatio":0.4,"warnings":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer sidecar.Close()

	pythonBin, err := exec.LookPath("python3")
	if err != nil {
		t.Fatalf("python3 not found in PATH: %v", err)
	}
	tmpDir := t.TempDir()
	pyPath := filepath.Join(tmpDir, "bridge_stdio.py")
	pyBody := `import json, sys
req = json.loads(sys.stdin.read())
if req.get("action") == "health":
    out = {"ok": True, "data": {"status": "ok", "available": True, "provider": "aisimulate-stdio-test", "runtimeProfile": "aisimulate-engine-replay-v1"}, "error": "", "code": ""}
else:
    out = {"ok": True, "data": {"runtimeProfile": "aisimulate-engine-replay-v1", "model": "Qwen/Qwen3-8B", "gpuSku": "H100-80GB", "preset": "dynamo-agg", "engine": "vllm", "engineVersion": "0.8.4", "quantization": "bf16", "totalGpus": 2, "ttftMs": 27.0, "tpotMs": 8.5, "itlMs": 8.8, "e2eMs": 1106.5, "throughputTokensPerSec": 1800.0, "requestRateRps": 14.0, "prefixCacheReusedRatio": 0.55, "warnings": []}, "error": "", "code": ""}
sys.stdout.write(json.dumps(out) + "\n")
`
	if err := os.WriteFile(pyPath, []byte(pyBody), 0o644); err != nil {
		t.Fatalf("write fake bridge script: %v", err)
	}
	scriptPath := filepath.Join(tmpDir, "bridge_stdio.sh")
	wrapperBody := fmt.Sprintf("#!/bin/sh\nexec %q %q \"$@\"\n", pythonBin, pyPath)
	if err := os.WriteFile(scriptPath, []byte(wrapperBody), 0o755); err != nil {
		t.Fatalf("write fake bridge wrapper: %v", err)
	}

	for _, tc := range []struct {
		name     string
		cfg      config.Config
		wantTTFT string
	}{
		{
			name: "http sidecar with bearer auth",
			cfg: config.Config{
				AdminUsername:            "admin",
				AdminPassword:            "secret",
				SessionSecret:            []byte("estimate-http-secret"),
				NamespacePrefix:          "gpuvortex-run-",
				StorageNamespace:         "gpuvortex-storage",
				AISimulateMode:           config.AISimulateModeHTTP,
				AISimulateURL:            sidecar.URL,
				AISimulateToken:          sidecarToken,
				AISimulateMaxConcurrency: 2,
				AISimulateTimeoutSeconds: 10,
			},
			wantTTFT: `"ttftMs":19.5`,
		},
		{
			name: "subprocess stdio",
			cfg: config.Config{
				AdminUsername:            "admin",
				AdminPassword:            "secret",
				SessionSecret:            []byte("estimate-sub-secret"),
				NamespacePrefix:          "gpuvortex-run-",
				StorageNamespace:         "gpuvortex-storage",
				AISimulateMode:           config.AISimulateModeSubprocess,
				AISimulateBin:            scriptPath,
				AISimulateMaxConcurrency: 2,
				AISimulateTimeoutSeconds: 10,
			},
			wantTTFT: `"ttftMs":27`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			st := store.NewMemoryStore()
			authSvc := auth.NewService(tc.cfg.AdminUsername, tc.cfg.AdminPassword, tc.cfg.SessionSecret)
			h := NewRouter(tc.cfg, authSvc, st, k8s.NewStubClient(), nil)

			login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
				"username": "admin",
				"password": "secret",
			})
			var tok struct {
				Token string `json:"token"`
			}
			_ = json.Unmarshal(login.Body.Bytes(), &tok)

			statusRes := doJSON(t, h, http.MethodGet, "/api/v1/estimate/status", tok.Token, nil)
			if statusRes.Code != http.StatusOK || !strings.Contains(statusRes.Body.String(), `"available":true`) {
				t.Fatalf("expected available=true on /estimate/status, got %d: %s", statusRes.Code, statusRes.Body.String())
			}

			replayRes := doJSON(t, h, http.MethodPost, "/api/v1/estimate/replay", tok.Token, map[string]any{
				"model": "Qwen/Qwen3-8B",
			})
			if replayRes.Code != http.StatusOK || !strings.Contains(replayRes.Body.String(), tc.wantTTFT) {
				t.Fatalf("expected 200 with %s, got %d: %s", tc.wantTTFT, replayRes.Code, replayRes.Body.String())
			}

			runs, err := st.ListEstimateRuns(context.Background())
			if err != nil || len(runs) != 1 || runs[0].Status != "succeeded" {
				t.Fatalf("expected 1 persisted succeeded run, got runs=%+v err=%v", runs, err)
			}
		})
	}
}

func TestSimulationRoutesAuthAutoscalingGateAndPersistence(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "sim-router.db")
	simDir := filepath.Join(t.TempDir(), "sims")

	cfg := config.Config{
		AdminUsername:                   "admin",
		AdminPassword:                   "secret",
		SessionSecret:                   []byte("sim-router-secret"),
		NamespacePrefix:                 "gpuvortex-run-",
		StorageNamespace:                "gpuvortex-storage",
		SimulationMode:                  config.SimulationModeStub,
		SimulationStartupTimeoutSeconds: 60,
		SimulationDataDir:               simDir,
	}
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)

	st1, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore boot1: %v", err)
	}
	h1 := NewRouter(cfg, authSvc, st1, k8s.NewStubClient(), nil)

	// 1. All 6 endpoints enforce RequireAdmin (401 without token).
	for _, ep := range []struct{ method, path string }{
		{http.MethodGet, "/api/v1/traces"},
		{http.MethodPost, "/api/v1/simulations"},
		{http.MethodGet, "/api/v1/simulations"},
		{http.MethodGet, "/api/v1/simulations/sim-x"},
		{http.MethodPost, "/api/v1/simulations/sim-x/stop"},
		{http.MethodDelete, "/api/v1/simulations/sim-x"},
	} {
		rec := doJSON(t, h1, ep.method, ep.path, "", nil)
		if rec.Code != http.StatusUnauthorized {
			t.Fatalf("expected 401 for anonymous %s %s, got %d", ep.method, ep.path, rec.Code)
		}
	}

	login := doJSON(t, h1, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
		"username": "admin",
		"password": "secret",
	})
	var tok struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &tok)

	// 2. GET /api/v1/traces returns the 4 built-in datasets.
	tracesRes := doJSON(t, h1, http.MethodGet, "/api/v1/traces", tok.Token, nil)
	if tracesRes.Code != http.StatusOK {
		t.Fatalf("GET /api/v1/traces: %d %s", tracesRes.Code, tracesRes.Body.String())
	}
	var tracePayload struct {
		Items []struct {
			ID string `json:"id"`
		} `json:"items"`
	}
	_ = json.Unmarshal(tracesRes.Body.Bytes(), &tracePayload)
	if len(tracePayload.Items) != 4 {
		t.Fatalf("expected 4 traces, got %+v", tracePayload.Items)
	}

	// 3. Register cluster + fixed-replica deployment + autoscaling-enabled deployment.
	clsRes := doJSON(t, h1, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{"name": "eval-cluster"})
	var cls store.ClusterRecord
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)

	fixedDepRes := doJSON(t, h1, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":               "qwen-fixed",
		"clusterId":          cls.ID,
		"model":              "Qwen/Qwen3-8B",
		"preset":             "dynamo-disagg",
		"engine":             "vllm",
		"replicas":           2,
		"tensorParallelSize": 2,
	})
	if fixedDepRes.Code != http.StatusCreated {
		t.Fatalf("create fixed deployment: %d %s", fixedDepRes.Code, fixedDepRes.Body.String())
	}
	var fixedDep store.DeploymentRecord
	_ = json.Unmarshal(fixedDepRes.Body.Bytes(), &fixedDep)

	autoDepRes := doJSON(t, h1, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":        "qwen-auto",
		"clusterId":   cls.ID,
		"model":       "Qwen/Qwen3-8B",
		"autoscaling": map[string]any{"enabled": true, "minReplicas": 1, "maxReplicas": 4},
	})
	if autoDepRes.Code != http.StatusCreated {
		t.Fatalf("create autoscaling deployment: %d %s", autoDepRes.Code, autoDepRes.Body.String())
	}
	var autoDep store.DeploymentRecord
	_ = json.Unmarshal(autoDepRes.Body.Bytes(), &autoDep)

	// 4. Evaluation autoscaling gate rejects autoscaling-enabled deployment with 422 and persists 0 runs.
	gateRes := doJSON(t, h1, http.MethodPost, "/api/v1/simulations", tok.Token, map[string]any{
		"deploymentId": autoDep.ID,
		"traceId":      "chat-short-1k",
	})
	if gateRes.Code != http.StatusUnprocessableEntity || !strings.Contains(gateRes.Body.String(), "autoscaling_disabled_for_evaluation") {
		t.Fatalf("expected 422 autoscaling_disabled_for_evaluation, got %d: %s", gateRes.Code, gateRes.Body.String())
	}
	if runs, _ := st1.ListSimulationRuns(ctx); len(runs) != 0 {
		t.Fatalf("expected 0 simulation runs after 422 gate rejection, got %d", len(runs))
	}

	// 5. Stub-mode simulation resolves default Dynamo frontend URL and completes with deterministic clientMetrics.
	createRes := doJSON(t, h1, http.MethodPost, "/api/v1/simulations", tok.Token, map[string]any{
		"deploymentId": fixedDep.ID,
		"traceId":      "rag-shared-prefix-4k",
		"concurrency":  8,
		"requestCount": 64,
	})
	if createRes.Code != http.StatusCreated {
		t.Fatalf("POST /api/v1/simulations: %d %s", createRes.Code, createRes.Body.String())
	}
	var created store.SimulationRun
	_ = json.Unmarshal(createRes.Body.Bytes(), &created)
	wantURL := "http://dynamo-frontend." + fixedDep.Namespace + ".svc.cluster.local:8000"
	if created.Config.TargetURL != wantURL {
		t.Fatalf("expected default Dynamo frontend targetUrl %q, got %q", wantURL, created.Config.TargetURL)
	}

	deadline := time.Now().Add(2 * time.Second)
	var doneRun store.SimulationRun
	for time.Now().Before(deadline) {
		getRes := doJSON(t, h1, http.MethodGet, "/api/v1/simulations/"+created.ID, tok.Token, nil)
		_ = json.Unmarshal(getRes.Body.Bytes(), &doneRun)
		if doneRun.Status == "succeeded" {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if doneRun.Status != "succeeded" || doneRun.ClientMetrics == nil || doneRun.ClientMetrics.TTFTAvgMs <= 0 {
		t.Fatalf("expected succeeded stub simulation with clientMetrics, got %+v", doneRun)
	}

	// 6. Restart SQLite and verify simulation persistence, list filtering, idempotent stop, and delete.
	_ = st1.Close()
	st2, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore boot2: %v", err)
	}
	defer st2.Close()
	h2 := NewRouter(cfg, authSvc, st2, k8s.NewStubClient(), nil)

	listRes := doJSON(t, h2, http.MethodGet, "/api/v1/simulations?deploymentId="+fixedDep.ID, tok.Token, nil)
	if listRes.Code != http.StatusOK || !strings.Contains(listRes.Body.String(), created.ID) {
		t.Fatalf("expected persisted simulation in filtered list, got %d: %s", listRes.Code, listRes.Body.String())
	}
	stopRes := doJSON(t, h2, http.MethodPost, "/api/v1/simulations/"+created.ID+"/stop", tok.Token, nil)
	if stopRes.Code != http.StatusOK || !strings.Contains(stopRes.Body.String(), `"status":"succeeded"`) {
		t.Fatalf("expected idempotent 200 on stopping terminal run, got %d: %s", stopRes.Code, stopRes.Body.String())
	}
	delRes := doJSON(t, h2, http.MethodDelete, "/api/v1/simulations/"+created.ID, tok.Token, nil)
	if delRes.Code != http.StatusOK {
		t.Fatalf("DELETE /api/v1/simulations/%s: %d %s", created.ID, delRes.Code, delRes.Body.String())
	}
	if missing := doJSON(t, h2, http.MethodGet, "/api/v1/simulations/"+created.ID, tok.Token, nil); missing.Code != http.StatusNotFound {
		t.Fatalf("expected 404 after delete, got %d", missing.Code)
	}

	// 7. In-cluster mode through router with StubClient: success + ImagePullBackOff failure (no artifact copy, guaranteed DeletePod, redacted).
	inCfg := cfg
	inCfg.SimulationMode = config.SimulationModeInCluster
	inCfg.AIPerfImage = config.DefaultAIPerfImage
	inCfg.SimulationDataDir = filepath.Join(t.TempDir(), "incluster-sims")
	inStub := k8s.NewStubClient()
	inStore := store.NewMemoryStore()
	hIn := NewRouter(inCfg, authSvc, inStore, inStub, nil)

	inClsRes := doJSON(t, hIn, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{"name": "incluster-sim"})
	var inCls store.ClusterRecord
	_ = json.Unmarshal(inClsRes.Body.Bytes(), &inCls)
	inDepRes := doJSON(t, hIn, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":      "qwen-incluster",
		"clusterId": inCls.ID,
		"model":     "Qwen/Qwen3-8B",
	})
	var inDep store.DeploymentRecord
	_ = json.Unmarshal(inDepRes.Body.Bytes(), &inDep)

	// 7a. Success.
	okSimRes := doJSON(t, hIn, http.MethodPost, "/api/v1/simulations", tok.Token, map[string]any{
		"deploymentId": inDep.ID,
		"traceId":      "code-gen-8k",
	})
	if okSimRes.Code != http.StatusCreated {
		t.Fatalf("incluster POST /api/v1/simulations success: %d %s", okSimRes.Code, okSimRes.Body.String())
	}
	var okSim store.SimulationRun
	_ = json.Unmarshal(okSimRes.Body.Bytes(), &okSim)
	deadline = time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		r := doJSON(t, hIn, http.MethodGet, "/api/v1/simulations/"+okSim.ID, tok.Token, nil)
		_ = json.Unmarshal(r.Body.Bytes(), &okSim)
		if okSim.Status == "succeeded" || okSim.Status == "failed" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if okSim.Status != "succeeded" || okSim.ClientMetrics == nil || len(inStub.RecordedCopiedArtifactPods()) != 1 || len(inStub.RecordedDeletedPods()) != 1 {
		t.Fatalf("unexpected incluster success: sim=%+v copied=%v deleted=%v", okSim, inStub.RecordedCopiedArtifactPods(), inStub.RecordedDeletedPods())
	}

	// 7b. ImagePullBackOff skips CopyPodArtifacts, redacts credentials, and guarantees DeletePod.
	inStub.InjectRunnerImagePullBackOff(inDep.Namespace, "", "pull error Authorization: Bearer router-pull-secret", []k8s.ClusterEvent{
		{Type: "Warning", Reason: "Failed", Message: "HF_TOKEN=hf_routersecret999999", LastSeen: time.Now().UTC()},
	})
	failSimRes := doJSON(t, hIn, http.MethodPost, "/api/v1/simulations", tok.Token, map[string]any{
		"deploymentId": inDep.ID,
		"traceId":      "chat-short-1k",
	})
	if failSimRes.Code != http.StatusCreated {
		t.Fatalf("incluster POST /api/v1/simulations fail: %d %s", failSimRes.Code, failSimRes.Body.String())
	}
	var failSim store.SimulationRun
	_ = json.Unmarshal(failSimRes.Body.Bytes(), &failSim)
	deadline = time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		r := doJSON(t, hIn, http.MethodGet, "/api/v1/simulations/"+failSim.ID, tok.Token, nil)
		_ = json.Unmarshal(r.Body.Bytes(), &failSim)
		if failSim.Status == "succeeded" || failSim.Status == "failed" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if failSim.Status != "failed" || !strings.Contains(failSim.FailureDetail, "ImagePullBackOff") || redact.ContainsPlaintextSecret(failSim.FailureDetail) {
		t.Fatalf("unexpected incluster ImagePullBackOff result: %+v", failSim)
	}
	if len(inStub.RecordedCopiedArtifactPods()) != 1 {
		t.Fatalf("CopyPodArtifacts MUST NOT run for ImagePullBackOff pod, got %v", inStub.RecordedCopiedArtifactPods())
	}
	if len(inStub.RecordedDeletedPods()) != 2 {
		t.Fatalf("expected guaranteed DeletePod for failed incluster pod, got %v", inStub.RecordedDeletedPods())
	}
}

func TestSimulationTelemetryRoutesAuthDRAAndClockSkew(t *testing.T) {
	ctx := context.Background()
	remoteNow := time.Now().UTC().Add(25 * time.Second)
	var mu sync.Mutex
	var lastEnd float64

	promSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		q := r.URL.Query().Get("query")
		switch r.URL.Path {
		case "/api/v1/query":
			if q == "time()" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"scalar","result":[%d,"%d"]}}`, remoteNow.Unix(), remoteNow.Unix())))
				return
			}
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[]}}`))
		case "/api/v1/query_range":
			if eVal, err := strconv.ParseFloat(r.URL.Query().Get("end"), 64); err == nil {
				mu.Lock()
				lastEnd = eVal
				mu.Unlock()
			}
			ts := remoteNow.Unix()
			switch {
			case strings.Contains(q, "DCGM_FI_DEV_GPU_UTIL"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"instance":"h100-node-0:9400","exported_pod":"dynamo-prefill-0"},"values":[[%d,"85"]]},
					{"metric":{"instance":"h100-node-0:9400","exported_pod":"dynamo-decode-0"},"values":[[%d,"67"]]}
				]}}`, ts, ts)))
			case strings.Contains(q, "generation_tokens_total"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"pod":"dynamo-decode-0"},"values":[[%d,"740"]]}
				]}}`, ts)))
			default:
				_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"matrix","result":[]}}`))
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer promSrv.Close()

	// 1. Auth gates and 404 handling on stub router (zero-GPU mode, no Prometheus URL).
	stubCfg := config.Config{
		AdminUsername:                   "admin",
		AdminPassword:                   "secret",
		SessionSecret:                   []byte("sim-tel-secret"),
		NamespacePrefix:                 "gpuvortex-run-",
		StorageNamespace:                "gpuvortex-storage",
		SimulationMode:                  config.SimulationModeStub,
		SimulationStartupTimeoutSeconds: 30,
	}
	authSvc := auth.NewService(stubCfg.AdminUsername, stubCfg.AdminPassword, stubCfg.SessionSecret)
	stubStore := store.NewMemoryStore()
	stubRouter := NewRouter(stubCfg, authSvc, stubStore, k8s.NewStubClient(), nil)

	for _, p := range []string{"/api/v1/simulations/sim-x/telemetry/live", "/api/v1/simulations/sim-x/telemetry/post"} {
		if rec := doJSON(t, stubRouter, http.MethodGet, p, "", nil); rec.Code != http.StatusUnauthorized {
			t.Fatalf("expected 401 on anonymous GET %s, got %d", p, rec.Code)
		}
	}
	login := doJSON(t, stubRouter, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var tok struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &tok)

	if rec := doJSON(t, stubRouter, http.MethodGet, "/api/v1/simulations/missing/telemetry/live", tok.Token, nil); rec.Code != http.StatusNotFound {
		t.Fatalf("expected 404 for missing simulation live telemetry, got %d", rec.Code)
	}
	if rec := doJSON(t, stubRouter, http.MethodGet, "/api/v1/simulations/missing/telemetry/post", tok.Token, nil); rec.Code != http.StatusNotFound {
		t.Fatalf("expected 404 for missing simulation post telemetry, got %d", rec.Code)
	}

	// Stub mode disaggregated deployment returns 200 OK with differentiated prefill/decode telemetry.
	clsRes := doJSON(t, stubRouter, http.MethodPost, "/api/v1/clusters", tok.Token, map[string]string{"name": "stub-tel"})
	var cls store.ClusterRecord
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)
	depRes := doJSON(t, stubRouter, http.MethodPost, "/api/v1/deployments", tok.Token, map[string]any{
		"name":      "pd-stub",
		"clusterId": cls.ID,
		"model":     "Qwen/Qwen3-8B",
		"preset":    "dynamo-disagg",
		"engine":    "vllm",
		"replicas":  1,
		"tensorParallelSize": 2,
	})
	var dep store.DeploymentRecord
	_ = json.Unmarshal(depRes.Body.Bytes(), &dep)
	simRes := doJSON(t, stubRouter, http.MethodPost, "/api/v1/simulations", tok.Token, map[string]any{
		"deploymentId": dep.ID,
		"traceId":      "rag-shared-prefix-4k",
	})
	var sim store.SimulationRun
	_ = json.Unmarshal(simRes.Body.Bytes(), &sim)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		r := doJSON(t, stubRouter, http.MethodGet, "/api/v1/simulations/"+sim.ID, tok.Token, nil)
		_ = json.Unmarshal(r.Body.Bytes(), &sim)
		if sim.Status == "succeeded" {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	stubLive := doJSON(t, stubRouter, http.MethodGet, "/api/v1/simulations/"+sim.ID+"/telemetry/live", tok.Token, nil)
	stubPost := doJSON(t, stubRouter, http.MethodGet, "/api/v1/simulations/"+sim.ID+"/telemetry/post", tok.Token, nil)
	if stubLive.Code != http.StatusOK || stubPost.Code != http.StatusOK {
		t.Fatalf("expected 200 on stub live/post telemetry, got live=%d post=%d", stubLive.Code, stubPost.Code)
	}
	if !strings.Contains(stubLive.Body.String(), `"prefill"`) || !strings.Contains(stubLive.Body.String(), `"decode"`) || !strings.Contains(stubLive.Body.String(), `"scope":"graph"`) {
		t.Fatalf("unexpected stub live body: %s", stubLive.Body.String())
	}

	// 2. Live Prometheus (+25s skew) + fake KubeClient shared-node prefill/decode with DRA v1 and 403 degradation.
	ns := "gpuvortex-run-dra-router"
	pfClaim := "prefill-claim"
	dcClaim := "decode-claim"
	typed := kubefake.NewSimpleClientset(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name:   "h100-node-0",
				Labels: map[string]string{"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("8")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("8")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "dynamo-prefill-0", Namespace: ns, Labels: map[string]string{"nvidia.com/dynamo-component-type": "prefill"}},
			Spec: corev1.PodSpec{
				NodeName:       "h100-node-0",
				Containers:     []corev1.Container{{Name: "main", Resources: corev1.ResourceRequirements{Requests: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("2")}}}},
				ResourceClaims: []corev1.PodResourceClaim{{Name: "pf", ResourceClaimName: &pfClaim}},
			},
			Status: corev1.PodStatus{Phase: corev1.PodRunning},
		},
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "dynamo-decode-0", Namespace: ns, Labels: map[string]string{"nvidia.com/dynamo-component-type": "decode"}},
			Spec: corev1.PodSpec{
				NodeName:       "h100-node-0",
				ResourceClaims: []corev1.PodResourceClaim{{Name: "dc", ResourceClaimName: &dcClaim}},
			},
			Status: corev1.PodStatus{Phase: corev1.PodRunning},
		},
	)
	if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
		fd.FakedServerVersion = &version.Info{GitVersion: "v1.32.0"}
	}
	dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
		k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
		k8s.ResourceClaimV1GVR:       "ResourceClaimList",
		k8s.ResourceClaimV1Beta1GVR:  "ResourceClaimList",
	})
	_, _ = dyn.Resource(k8s.ResourceClaimV1GVR).Namespace(ns).Create(ctx, &unstructured.Unstructured{
		Object: map[string]any{
			"apiVersion": "resource.k8s.io/v1",
			"kind":       "ResourceClaim",
			"metadata":   map[string]any{"name": pfClaim, "namespace": ns},
			"status": map[string]any{
				"allocation": map[string]any{
					"devices": map[string]any{
						"results": []any{
							map[string]any{"request": "gpu", "driver": "gpu.nvidia.com", "pool": "node-0", "device": "gpu-0"},
						},
					},
				},
			},
		},
	}, metav1.CreateOptions{})
	_, _ = dyn.Resource(k8s.ResourceClaimV1GVR).Namespace(ns).Create(ctx, &unstructured.Unstructured{
		Object: map[string]any{
			"apiVersion": "resource.k8s.io/v1",
			"kind":       "ResourceClaim",
			"metadata":   map[string]any{"name": dcClaim, "namespace": ns},
			"status": map[string]any{
				"allocation": map[string]any{
					"devices": map[string]any{
						"results": []any{
							map[string]any{"request": "gpu", "driver": "gpu.nvidia.com", "pool": "node-0", "device": "gpu-1"},
							map[string]any{"request": "gpu", "driver": "gpu.nvidia.com", "pool": "node-0", "device": "gpu-2"},
						},
					},
				},
			},
		},
	}, metav1.CreateOptions{})

	kc := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
		return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
	})
	liveCfg := stubCfg
	liveCfg.PrometheusURL = promSrv.URL
	liveCfg.SimulationMode = config.SimulationModeInCluster
	liveStore := store.NewMemoryStore()
	_ = liveStore.SaveCluster(ctx, store.ClusterRecord{ID: "cls-live", Name: "live-h100", Ready: true, CreatedAt: time.Now().UTC()})
	_ = liveStore.SaveDeployment(ctx, store.DeploymentRecord{ID: "dep-live", ClusterID: "cls-live", Namespace: ns, Preset: "dynamo-disagg", Engine: "vllm", Replicas: 1, TensorPar: 2, CreatedAt: time.Now().UTC()})
	_ = liveStore.CreateSimulationRun(ctx, store.SimulationRun{
		ID:           "sim-live-1",
		DeploymentID: "dep-live",
		ClusterID:    "cls-live",
		Namespace:    ns,
		Status:       "succeeded",
		StartedAt:    time.Now().UTC().Add(-3 * time.Minute).Format(time.RFC3339),
		FinishedAt:   time.Now().UTC().Format(time.RFC3339),
		ClientMetrics: &store.ClientMetrics{
			TTFTAvgMs:              30.0,
			TTFTP95Ms:              44.0,
			TTFTP99Ms:              58.0,
			OutputThroughputTokSec: 750.0,
		},
		Artifacts: []string{},
		CreatedAt: time.Now().UTC().Add(-3 * time.Minute),
	})

	liveRouter := NewRouter(liveCfg, authSvc, liveStore, kc, nil)
	resLive := doJSON(t, liveRouter, http.MethodGet, "/api/v1/simulations/sim-live-1/telemetry/live", tok.Token, nil)
	if resLive.Code != http.StatusOK {
		t.Fatalf("live telemetry: %d %s", resLive.Code, resLive.Body.String())
	}
	liveBody := resLive.Body.String()
	if !strings.Contains(liveBody, `"clockSkewWarning"`) || !strings.Contains(liveBody, `"acceleratorDisplay":"3"`) || !strings.Contains(liveBody, `"acceleratorDisplay":"2"`) || !strings.Contains(liveBody, `"draStatus":"verified"`) {
		t.Fatalf("expected clock skew warning and verified isolated DRA counts (prefill=3, decode=2), got: %s", liveBody)
	}
	mu.Lock()
	gotLastEnd := lastEnd
	mu.Unlock()
	if gotLastEnd < float64(remoteNow.Add(-5*time.Second).Unix()) {
		t.Fatalf("expected PromQL query_range end shifted toward remote clock %d, got %f", remoteNow.Unix(), gotLastEnd)
	}

	// Inject 403 Forbidden on resourceclaims and verify graceful >=2 / - degradation on /telemetry/post.
	dyn.PrependReactor("list", "resourceclaims", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Group: "resource.k8s.io", Resource: "resourceclaims"}, "", errors.New("denied"))
	})
	resPost := doJSON(t, liveRouter, http.MethodGet, "/api/v1/simulations/sim-live-1/telemetry/post", tok.Token, nil)
	if resPost.Code != http.StatusOK {
		t.Fatalf("post telemetry 403 degradation: %d %s", resPost.Code, resPost.Body.String())
	}
	var postResp simulation.SimulationTelemetryResponse
	if err := json.Unmarshal(resPost.Body.Bytes(), &postResp); err != nil {
		t.Fatalf("unmarshal post telemetry: %v", err)
	}
	byRole := make(map[string]simulation.RoleHardwareAllocation, len(postResp.HardwareAllocation))
	for _, a := range postResp.HardwareAllocation {
		byRole[a.Role] = a
	}
	pfAlloc := byRole["prefill"]
	dcAlloc := byRole["decode"]
	if pfAlloc.DRAStatus != "unverified" || pfAlloc.ExactAccelerators != nil || pfAlloc.AcceleratorDisplay != ">=2" || len(pfAlloc.Warnings) == 0 {
		t.Fatalf("expected prefill 403 DRA degradation (>=2 with warning), got %+v", pfAlloc)
	}
	if dcAlloc.DRAStatus != "unverified" || dcAlloc.ExactAccelerators != nil || dcAlloc.AcceleratorDisplay != "-" || len(dcAlloc.Warnings) == 0 {
		t.Fatalf("expected decode 403 DRA degradation (- with warning), got %+v", dcAlloc)
	}
	if !strings.Contains(strings.Join(postResp.Warnings, " "), "403 Forbidden") {
		t.Fatalf("expected 403 Forbidden warning in post response, got %v", postResp.Warnings)
	}
}

func TestForensicsCompareAndOfflineReportRoutes(t *testing.T) {
	ctx := context.Background()
	remoteNow := time.Now().UTC().Add(20 * time.Second)
	promSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		q := r.URL.Query().Get("query")
		switch r.URL.Path {
		case "/api/v1/query":
			if q == "time()" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"scalar","result":[%d,"%d"]}}`, remoteNow.Unix(), remoteNow.Unix())))
				return
			}
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[]}}`))
		case "/api/v1/query_range":
			ts := remoteNow.Unix()
			switch {
			case strings.Contains(q, "DCGM_FI_DEV_GPU_UTIL"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"instance":"h100-node-0:9400","exported_pod":"dynamo-prefill-0"},"values":[[%d,"93"]]},
					{"metric":{"instance":"h100-node-0:9400","exported_pod":"dynamo-prefill-1"},"values":[[%d,"45"]]},
					{"metric":{"instance":"h100-node-1:9400","exported_pod":"dynamo-decode-0"},"values":[[%d,"68"]]}
				]}}`, ts, ts, ts)))
			case strings.Contains(q, "kv_transfer_duration"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{},"values":[[%d,"112"]]}
				]}}`, ts)))
			case strings.Contains(q, "num_requests_waiting"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"pod":"dynamo-decode-0"},"values":[[%d,"5"]]}
				]}}`, ts)))
			case strings.Contains(q, "kv_cache_usage_perc"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"pod":"dynamo-decode-0"},"values":[[%d,"86"]]}
				]}}`, ts)))
			default:
				_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"matrix","result":[]}}`))
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer promSrv.Close()

	cfg := config.Config{
		AdminUsername:                   "admin",
		AdminPassword:                   "secret",
		SessionSecret:                   []byte("p33-router-secret"),
		NamespacePrefix:                 "gpuvortex-run-",
		StorageNamespace:                "gpuvortex-storage",
		SimulationMode:                  config.SimulationModeStub,
		SimulationStartupTimeoutSeconds: 30,
		PrometheusURL:                   promSrv.URL,
	}
	st := store.NewMemoryStore()
	stub := k8s.NewStubClient()
	ns := "gpuvortex-run-p33"
	stub.SetStubPods(ns, []k8s.PodDiagnostic{
		{Name: "dynamo-frontend-0", Namespace: ns, Role: "frontend", Phase: "Running", NodeName: "h100-node-0"},
		{Name: "dynamo-prefill-0", Namespace: ns, Role: "prefill", Phase: "Running", NodeName: "h100-node-0", RequestedGPUs: 2},
		{Name: "dynamo-prefill-1", Namespace: ns, Role: "prefill", Phase: "Running", NodeName: "h100-node-0", RequestedGPUs: 2},
		{Name: "dynamo-decode-0", Namespace: ns, Role: "decode", Phase: "Running", NodeName: "h100-node-1", RequestedGPUs: 2},
	})
	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)
	router := NewRouter(cfg, authSvc, st, stub, nil)

	// 1. Auth gates (401) across all 3 new routes.
	if rec := doJSON(t, router, http.MethodGet, "/api/v1/simulations/sim-x/forensics", "", nil); rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 on /forensics, got %d", rec.Code)
	}
	if rec := doJSON(t, router, http.MethodGet, "/api/v1/simulations/sim-x/report.html", "", nil); rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 on /report.html, got %d", rec.Code)
	}
	if rec := doJSON(t, router, http.MethodPost, "/api/v1/evaluations/compare", "", map[string]any{"simulationIds": []string{"sim-x"}}); rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 on /evaluations/compare, got %d", rec.Code)
	}

	login := doJSON(t, router, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var tok struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &tok)

	// 2. 404 on unknown simulation IDs.
	if rec := doJSON(t, router, http.MethodGet, "/api/v1/simulations/missing/forensics", tok.Token, nil); rec.Code != http.StatusNotFound {
		t.Fatalf("expected 404 on unknown /forensics, got %d", rec.Code)
	}
	if rec := doJSON(t, router, http.MethodGet, "/api/v1/simulations/missing/report.html", tok.Token, nil); rec.Code != http.StatusNotFound {
		t.Fatalf("expected 404 on unknown /report.html, got %d", rec.Code)
	}
	if rec := doJSON(t, router, http.MethodPost, "/api/v1/evaluations/compare", tok.Token, map[string]any{"simulationIds": []string{"missing"}}); rec.Code != http.StatusNotFound {
		t.Fatalf("expected 404 on unknown /evaluations/compare, got %d", rec.Code)
	}

	// Seed cluster, deployment, and two simulation runs representing a load sweep.
	_ = st.SaveCluster(ctx, store.ClusterRecord{ID: "cls-p33", Name: "p33-h100", Ready: true, CreatedAt: time.Now().UTC()})
	_ = st.SaveDeployment(ctx, store.DeploymentRecord{
		ID:        "dep-p33",
		Name:      "qwen3-pd",
		ClusterID: "cls-p33",
		Namespace: ns,
		Model:     "Qwen/Qwen3-8B",
		Preset:    "dynamo-disagg",
		Engine:    "vllm",
		Replicas:  1,
		TensorPar: 2,
		Roles: &store.DeploymentRoles{
			Prefill: &store.RoleConfig{Replicas: 2, TensorParallelSize: 2},
			Decode:  &store.RoleConfig{Replicas: 1, TensorParallelSize: 2},
		},
		CreatedAt: time.Now().UTC(),
	})
	start := time.Now().UTC().Add(-3 * time.Minute)
	end := time.Now().UTC()
	_ = st.CreateSimulationRun(ctx, store.SimulationRun{
		ID:           "sim-p33-low",
		DeploymentID: "dep-p33",
		ClusterID:    "cls-p33",
		Namespace:    ns,
		Status:       "succeeded",
		Config:       store.SimulationConfig{TraceID: "rag-shared-prefix-4k", Concurrency: 4, RequestCount: 32, InputTokens: 4096, OutputTokens: 256},
		ClientMetrics: &store.ClientMetrics{
			TTFTAvgMs:              55,
			TTFTP95Ms:              80,
			TTFTP99Ms:              98,
			TPOTAvgMs:              12,
			TPOTP95Ms:              16,
			TPOTP99Ms:              20,
			E2EAvgMs:               650,
			E2EP95Ms:               850,
			E2EP99Ms:               990,
			OutputThroughputTokSec: 520,
			RequestRateRps:         2.5,
			ErrorRate:              0,
		},
		StartedAt:  start.Format(time.RFC3339),
		FinishedAt: end.Format(time.RFC3339),
		CreatedAt:  start,
	})
	_ = st.CreateSimulationRun(ctx, store.SimulationRun{
		ID:           "sim-p33-high",
		DeploymentID: "dep-p33",
		ClusterID:    "cls-p33",
		Namespace:    ns,
		Status:       "succeeded",
		Config:       store.SimulationConfig{TraceID: "rag-shared-prefix-4k", Concurrency: 16, RequestCount: 64, InputTokens: 4096, OutputTokens: 256},
		ClientMetrics: &store.ClientMetrics{
			TTFTAvgMs:              140,
			TTFTP95Ms:              210,
			TTFTP99Ms:              260,
			TPOTAvgMs:              19,
			TPOTP95Ms:              26,
			TPOTP99Ms:              33,
			E2EAvgMs:               1150,
			E2EP95Ms:               1500,
			E2EP99Ms:               1750,
			OutputThroughputTokSec: 940,
			RequestRateRps:         4.6,
			ErrorRate:              0.02,
		},
		StartedAt:  start.Format(time.RFC3339),
		FinishedAt: end.Format(time.RFC3339),
		CreatedAt:  start,
	})

	// 3. GET /forensics integrates Prometheus pod samples, KV transfer duration, and clock-skew finding.
	frRes := doJSON(t, router, http.MethodGet, "/api/v1/simulations/sim-p33-high/forensics", tok.Token, nil)
	if frRes.Code != http.StatusOK {
		t.Fatalf("GET /forensics failed: %d %s", frRes.Code, frRes.Body.String())
	}
	var fr simulation.ForensicsReport
	if err := json.Unmarshal(frRes.Body.Bytes(), &fr); err != nil {
		t.Fatalf("decode forensics: %v", err)
	}
	if !fr.KVTransferSaturated || fr.PodSkewRatio == nil || *fr.PodSkewRatio <= 1.3 || fr.Scope != "graph" {
		t.Fatalf("unexpected forensics report from live prom router: %+v", fr)
	}

	// 4. GET /report.html enforces CSP, nosniff, offline rules, whole-graph scope, inline SVG, and ?download=1.
	repRes := doJSON(t, router, http.MethodGet, "/api/v1/simulations/sim-p33-high/report.html?download=1&p95TtftMs=150", tok.Token, nil)
	if repRes.Code != http.StatusOK {
		t.Fatalf("GET /report.html failed: %d %s", repRes.Code, repRes.Body.String())
	}
	if repRes.Header().Get("Content-Security-Policy") != simulation.ReportContentSecurityPolicy {
		t.Fatalf("unexpected CSP header: %q", repRes.Header().Get("Content-Security-Policy"))
	}
	if repRes.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("unexpected nosniff header: %q", repRes.Header().Get("X-Content-Type-Options"))
	}
	if !strings.HasPrefix(repRes.Header().Get("Content-Disposition"), "attachment;") {
		t.Fatalf("expected attachment disposition, got %q", repRes.Header().Get("Content-Disposition"))
	}
	repHTML := repRes.Body.String()
	if strings.Contains(strings.ToLower(repHTML), "<script") || !strings.Contains(repHTML, "<svg") || !strings.Contains(repHTML, "Overview (Whole-Graph Scope)") {
		t.Fatalf("report HTML missing required offline SVG / whole-graph scope markers")
	}

	// 5. POST /evaluations/compare locates SLO knee boundary, computes deltas, and reports clock skew warning.
	cmpRes := doJSON(t, router, http.MethodPost, "/api/v1/evaluations/compare", tok.Token, map[string]any{
		"simulationIds": []string{"sim-p33-high", "sim-p33-low"},
		"baselineId":    "sim-p33-low",
		"sloTargets": map[string]any{
			"p95TtftMs": 120,
			"p95TpotMs": 22,
		},
	})
	if cmpRes.Code != http.StatusOK {
		t.Fatalf("POST /evaluations/compare failed: %d %s", cmpRes.Code, cmpRes.Body.String())
	}
	var cmp evaluation.CompareResponse
	if err := json.Unmarshal(cmpRes.Body.Bytes(), &cmp); err != nil {
		t.Fatalf("decode compare response: %v", err)
	}
	if cmp.BaselineID != "sim-p33-low" || !cmp.OperatingPoints.SLOBoundaryLocated || cmp.OperatingPoints.SLOMetLoad == nil || *cmp.OperatingPoints.SLOMetLoad != 4 {
		t.Fatalf("unexpected compare operating points: %+v", cmp.OperatingPoints)
	}
	if cmp.Runs[0].DeltaVsBaseline == nil || cmp.Runs[0].DeltaVsBaseline.TTFTP95Ms == nil || cmp.Runs[0].DeltaVsBaseline.TTFTP95Ms.Absolute != 130 {
		t.Fatalf("unexpected compare deltas: %+v", cmp.Runs[0].DeltaVsBaseline)
	}
	if !strings.Contains(strings.Join(cmp.Warnings, " "), "clock skew detected") {
		t.Fatalf("expected clock skew warning in compare response, got %v", cmp.Warnings)
	}
}

func TestAPITokensAndMCPEndpointIntegration(t *testing.T) {
	st := store.NewMemoryStore()
	cfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("mcp-router-test-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
		MCPProfiles:      []string{"core"},
	}
	authSvc := auth.NewServiceWithStore(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret, st)
	mcpSrv := mcp.NewServer(mcp.Options{
		Store:    st,
		K8s:      k8s.NewStubClient(),
		Profiles: cfg.MCPProfiles,
		BuildInfo: mcp.BuildInfo{
			Version: "0.9.0-rc1",
			Commit:  "deadbeef",
		},
	})
	if err := mcpSrv.Registry().Register(mcp.ToolDefinition{
		Profile: mcp.ProfileStorage,
		Spec:    mcp.ToolSpec{Name: "storage_probe", Description: "gated storage tool"},
		Handler: func(_ context.Context, _ json.RawMessage) (mcp.CallToolResult, error) {
			return mcp.ToolResultJSON(map[string]bool{"ok": true}), nil
		},
	}); err != nil {
		t.Fatalf("register storage_probe: %v", err)
	}
	h := NewRouterWithOptions(cfg, authSvc, st, k8s.NewStubClient(), nil, RouterOptions{
		Version:   "0.9.0-rc1",
		Commit:    "deadbeef",
		MCPServer: mcpSrv,
	})

	// 1. Login yields interactive session token.
	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
		"username": "admin",
		"password": "secret",
	})
	if login.Code != http.StatusOK {
		t.Fatalf("login: %d %s", login.Code, login.Body.String())
	}
	var loginPayload struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &loginPayload)

	// 2. Unauthenticated MCP call is rejected with 401.
	unauthMCP := doJSON(t, h, http.MethodPost, "/api/mcp", "", map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "ping",
	})
	if unauthMCP.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 on unauth /api/mcp, got %d", unauthMCP.Code)
	}

	// 3. Create revocable API token using session token.
	createTok := doJSON(t, h, http.MethodPost, "/api/v1/auth/tokens", loginPayload.Token, map[string]any{
		"name":          "ci-agent",
		"expiresInDays": 30,
	})
	if createTok.Code != http.StatusCreated {
		t.Fatalf("create api token: %d %s", createTok.Code, createTok.Body.String())
	}
	var created struct {
		ID         string `json:"id"`
		Prefix     string `json:"prefix"`
		Token      string `json:"token"`
		LastUsedAt any    `json:"lastUsedAt"`
	}
	if err := json.Unmarshal(createTok.Body.Bytes(), &created); err != nil {
		t.Fatalf("unmarshal created token: %v", err)
	}
	if !strings.HasPrefix(created.Token, auth.APITokenPrefix+created.ID+".") {
		t.Fatalf("unexpected api token format: %q", created.Token)
	}

	// 4. List tokens returns metadata only (no plaintext or hash).
	listTok := doJSON(t, h, http.MethodGet, "/api/v1/auth/tokens", loginPayload.Token, nil)
	if listTok.Code != http.StatusOK {
		t.Fatalf("list tokens: %d %s", listTok.Code, listTok.Body.String())
	}
	if strings.Contains(listTok.Body.String(), created.Token) || strings.Contains(listTok.Body.String(), "secretHash") {
		t.Fatalf("list tokens leaked secret material: %s", listTok.Body.String())
	}

	// 5. API token can call regular admin APIs and updates lastUsedAt.
	clsList := doJSON(t, h, http.MethodGet, "/api/v1/clusters", created.Token, nil)
	if clsList.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/v1/clusters with api token, got %d %s", clsList.Code, clsList.Body.String())
	}
	meta, ok, err := st.GetAPIToken(context.Background(), created.ID)
	if err != nil || !ok || meta.LastUsedAt == nil {
		t.Fatalf("expected lastUsedAt populated after api token use, ok=%v err=%v meta=%+v", ok, err, meta)
	}

	// 6. API token CANNOT manage API tokens (403 session_required).
	for _, tc := range []struct {
		method string
		path   string
		body   any
	}{
		{http.MethodGet, "/api/v1/auth/tokens", nil},
		{http.MethodPost, "/api/v1/auth/tokens", map[string]any{"name": "escalation"}},
		{http.MethodDelete, "/api/v1/auth/tokens/" + created.ID, nil},
	} {
		res := doJSON(t, h, tc.method, tc.path, created.Token, tc.body)
		if res.Code != http.StatusForbidden || !strings.Contains(res.Body.String(), "session_required") {
			t.Fatalf("%s %s with api token: expected 403 session_required, got %d %s", tc.method, tc.path, res.Code, res.Body.String())
		}
	}

	// 7. Authenticated GET and DELETE /api/mcp return 405.
	for _, method := range []string{http.MethodGet, http.MethodDelete} {
		res := doJSON(t, h, method, "/api/mcp", created.Token, nil)
		if res.Code != http.StatusMethodNotAllowed {
			t.Fatalf("%s /api/mcp: expected 405, got %d %s", method, res.Code, res.Body.String())
		}
	}

	// 8. POST /api/mcp works with both session token and API token.
	initRes := doJSON(t, h, http.MethodPost, "/api/mcp", created.Token, map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "initialize",
		"params":  map[string]any{"protocolVersion": "2025-03-26"},
	})
	if initRes.Code != http.StatusOK || !strings.Contains(initRes.Body.String(), `"0.9.0-rc1"`) {
		t.Fatalf("mcp initialize: %d %s", initRes.Code, initRes.Body.String())
	}
	notifRes := doJSON(t, h, http.MethodPost, "/api/mcp", created.Token, map[string]any{
		"jsonrpc": "2.0",
		"method":  "notifications/initialized",
	})
	if notifRes.Code != http.StatusNoContent {
		t.Fatalf("mcp notifications/initialized: expected 204, got %d", notifRes.Code)
	}
	pingRes := doJSON(t, h, http.MethodPost, "/api/mcp", loginPayload.Token, map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "ping",
	})
	if pingRes.Code != http.StatusOK {
		t.Fatalf("mcp ping with session token: %d %s", pingRes.Code, pingRes.Body.String())
	}
	callRes := doJSON(t, h, http.MethodPost, "/api/mcp", created.Token, map[string]any{
		"jsonrpc": "2.0",
		"id":      3,
		"method":  "tools/call",
		"params":  map[string]any{"name": "server_info", "arguments": map[string]any{}},
	})
	if callRes.Code != http.StatusOK || !strings.Contains(callRes.Body.String(), "deadbeef") || !strings.Contains(callRes.Body.String(), "gpuvortex") {
		t.Fatalf("mcp server_info: %d %s", callRes.Code, callRes.Body.String())
	}

	// Secret in argument is blocked; disabled profile tool returns scope_required.
	secretRes := doJSON(t, h, http.MethodPost, "/api/mcp", created.Token, map[string]any{
		"jsonrpc": "2.0",
		"id":      4,
		"method":  "tools/call",
		"params":  map[string]any{"name": "server_info", "arguments": map[string]any{"hfToken": "hf_1234567890abcdef"}},
	})
	if secretRes.Code != http.StatusOK || !strings.Contains(secretRes.Body.String(), mcp.ErrCodeSecretInArgument) {
		t.Fatalf("expected secret_in_argument, got %d %s", secretRes.Code, secretRes.Body.String())
	}
	scopeRes := doJSON(t, h, http.MethodPost, "/api/mcp", created.Token, map[string]any{
		"jsonrpc": "2.0",
		"id":      5,
		"method":  "tools/call",
		"params":  map[string]any{"name": "storage_probe", "arguments": map[string]any{}},
	})
	if scopeRes.Code != http.StatusOK || !strings.Contains(scopeRes.Body.String(), mcp.ErrCodeScopeRequired) {
		t.Fatalf("expected scope_required, got %d %s", scopeRes.Code, scopeRes.Body.String())
	}

	// 9. Revoking API token invalidates it immediately on both REST and MCP endpoints.
	delTok := doJSON(t, h, http.MethodDelete, "/api/v1/auth/tokens/"+created.ID, loginPayload.Token, nil)
	if delTok.Code != http.StatusOK {
		t.Fatalf("revoke api token: %d %s", delTok.Code, delTok.Body.String())
	}
	if res := doJSON(t, h, http.MethodGet, "/api/v1/clusters", created.Token, nil); res.Code != http.StatusUnauthorized {
		t.Fatalf("expected revoked token 401 on /api/v1/clusters, got %d", res.Code)
	}
	if res := doJSON(t, h, http.MethodPost, "/api/mcp", created.Token, map[string]any{"jsonrpc": "2.0", "id": 6, "method": "ping"}); res.Code != http.StatusUnauthorized {
		t.Fatalf("expected revoked token 401 on /api/mcp, got %d", res.Code)
	}
}

func TestCORSAllowlistEnforcement(t *testing.T) {
	// Empty allowlist preserves existing wildcard dev behavior.
	devCfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("cors-dev-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
	}
	devHandler := NewRouter(devCfg, auth.NewService(devCfg.AdminUsername, devCfg.AdminPassword, devCfg.SessionSecret), store.NewMemoryStore(), k8s.NewStubClient(), nil)
	req := httptest.NewRequest(http.MethodGet, "/api/v1/health", nil)
	req.Header.Set("Origin", "https://dev.local")
	rec := httptest.NewRecorder()
	devHandler.ServeHTTP(rec, req)
	if rec.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Fatalf("expected wildcard CORS when unconfigured, got %q", rec.Header().Get("Access-Control-Allow-Origin"))
	}

	// Configured allowlist enforces exact Origin match and rejects disallowed preflight with 403.
	prodCfg := devCfg
	prodCfg.CORSOrigins = []string{"https://console.example.com", "https://ops.example.com"}
	prodHandler := NewRouter(prodCfg, auth.NewService(prodCfg.AdminUsername, prodCfg.AdminPassword, prodCfg.SessionSecret), store.NewMemoryStore(), k8s.NewStubClient(), nil)

	req = httptest.NewRequest(http.MethodGet, "/api/v1/health", nil)
	req.Header.Set("Origin", "https://console.example.com")
	rec = httptest.NewRecorder()
	prodHandler.ServeHTTP(rec, req)
	if rec.Header().Get("Access-Control-Allow-Origin") != "https://console.example.com" || rec.Header().Get("Vary") != "Origin" {
		t.Fatalf("expected exact allowed origin and Vary: Origin, got acao=%q vary=%q", rec.Header().Get("Access-Control-Allow-Origin"), rec.Header().Get("Vary"))
	}

	req = httptest.NewRequest(http.MethodGet, "/api/v1/health", nil)
	req.Header.Set("Origin", "https://evil.example.com")
	rec = httptest.NewRecorder()
	prodHandler.ServeHTTP(rec, req)
	if acao := rec.Header().Get("Access-Control-Allow-Origin"); acao != "" {
		t.Fatalf("disallowed origin must not receive ACAO header, got %q", acao)
	}

	req = httptest.NewRequest(http.MethodOptions, "/api/mcp", nil)
	req.Header.Set("Origin", "https://evil.example.com")
	rec = httptest.NewRecorder()
	prodHandler.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden || rec.Header().Get("Access-Control-Allow-Origin") != "" {
		t.Fatalf("expected 403 without ACAO on disallowed preflight, got %d acao=%q", rec.Code, rec.Header().Get("Access-Control-Allow-Origin"))
	}

	req = httptest.NewRequest(http.MethodOptions, "/api/mcp", nil)
	req.Header.Set("Origin", "https://ops.example.com")
	rec = httptest.NewRecorder()
	prodHandler.ServeHTTP(rec, req)
	if rec.Code != http.StatusNoContent || rec.Header().Get("Access-Control-Allow-Origin") != "https://ops.example.com" {
		t.Fatalf("expected 204 with exact ACAO on allowed preflight, got %d acao=%q", rec.Code, rec.Header().Get("Access-Control-Allow-Origin"))
	}
}

func callMCPHTTP(t *testing.T, h http.Handler, token, toolName string, args map[string]any) (mcp.CallToolResult, map[string]any) {
	t.Helper()
	res := doJSON(t, h, http.MethodPost, "/api/mcp", token, map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      toolName,
			"arguments": args,
		},
	})
	if res.Code != http.StatusOK {
		t.Fatalf("POST /api/mcp %s: expected 200, got %d: %s", toolName, res.Code, res.Body.String())
	}
	var rpc struct {
		Result mcp.CallToolResult `json:"result"`
		Error  *mcp.RPCError      `json:"error"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &rpc); err != nil {
		t.Fatalf("unmarshal /api/mcp %s response: %v (%s)", toolName, err, res.Body.String())
	}
	if rpc.Error != nil {
		t.Fatalf("unexpected JSON-RPC error on %s: %+v", toolName, rpc.Error)
	}
	if len(rpc.Result.Content) != 1 {
		t.Fatalf("expected 1 content block for %s, got %+v", toolName, rpc.Result)
	}
	var payload map[string]any
	if err := json.Unmarshal([]byte(rpc.Result.Content[0].Text), &payload); err != nil {
		t.Fatalf("unmarshal %s payload JSON %q: %v", toolName, rpc.Result.Content[0].Text, err)
	}
	return rpc.Result, payload
}

func TestMCPAgentFullChainOverHTTP(t *testing.T) {
	ctx := context.Background()

	// Core-only router enforces scope_required on storage tools over HTTP with gv-tok-* token.
	coreStore := store.NewMemoryStore()
	coreCfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("mcp-core-chain-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
		MCPProfiles:      []string{"core"},
	}
	coreAuth := auth.NewServiceWithStore(coreCfg.AdminUsername, coreCfg.AdminPassword, coreCfg.SessionSecret, coreStore)
	coreRouter := NewRouterWithOptions(coreCfg, coreAuth, coreStore, k8s.NewStubClient(), nil, RouterOptions{Version: "0.4.2", Commit: "abc0001"})
	coreLogin := doJSON(t, coreRouter, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var coreSess struct{ Token string `json:"token"` }
	_ = json.Unmarshal(coreLogin.Body.Bytes(), &coreSess)
	coreTokRes := doJSON(t, coreRouter, http.MethodPost, "/api/v1/auth/tokens", coreSess.Token, map[string]any{"name": "core-agent"})
	var coreAPITok struct{ Token string `json:"token"` }
	_ = json.Unmarshal(coreTokRes.Body.Bytes(), &coreAPITok)

	scopeRes, scopePayload := callMCPHTTP(t, coreRouter, coreAPITok.Token, "storage_volume_list", map[string]any{})
	if !scopeRes.IsError || scopePayload["code"] != mcp.ErrCodeScopeRequired {
		t.Fatalf("expected scope_required for core-only router, got: %+v", scopePayload)
	}

	// Full core+storage router exercises the full Agent chain over POST /api/mcp with gv-tok-* token.
	st := store.NewMemoryStore()
	stub := k8s.NewStubClient()
	cfg := config.Config{
		AdminUsername:            "admin",
		AdminPassword:            "secret",
		SessionSecret:            []byte("mcp-full-chain-secret"),
		NamespacePrefix:          "gpuvortex-run-",
		StorageNamespace:         "gpuvortex-storage",
		DeleteSyncTimeoutSeconds: 1,
		MCPProfiles:              []string{"core", "storage"},
		MCPStoragePathPrefixes:   []string{"/mnt/models"},
	}
	authSvc := auth.NewServiceWithStore(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret, st)
	h := NewRouterWithOptions(cfg, authSvc, st, stub, nil, RouterOptions{Version: "0.4.2", Commit: "def0002"})

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var sess struct{ Token string `json:"token"` }
	_ = json.Unmarshal(login.Body.Bytes(), &sess)
	tokRes := doJSON(t, h, http.MethodPost, "/api/v1/auth/tokens", sess.Token, map[string]any{"name": "full-agent", "expiresInDays": 7})
	var apiTok struct{ Token string `json:"token"` }
	_ = json.Unmarshal(tokRes.Body.Bytes(), &apiTok)
	if !strings.HasPrefix(apiTok.Token, auth.APITokenPrefix) {
		t.Fatalf("expected gv-tok-* API token, got %q", apiTok.Token)
	}

	clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", sess.Token, map[string]string{"name": "mcp-http-h100"})
	var cls store.ClusterRecord
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)

	listRes, listPayload := callMCPHTTP(t, h, apiTok.Token, "cluster_list", map[string]any{})
	if listRes.IsError || listPayload["count"] != float64(1) {
		t.Fatalf("cluster_list: %+v", listPayload)
	}
	srvMeta := listPayload["server"].(map[string]any)
	if srvMeta["product"] != "gpuvortex" || srvMeta["version"] != "0.4.2" || srvMeta["commit"] != "def0002" {
		t.Fatalf("unexpected server metadata: %+v", srvMeta)
	}

	probeRes, probePayload := callMCPHTTP(t, h, apiTok.Token, "placement_probe", map[string]any{"cluster_id": cls.ID, "replicas": 2, "tensor_parallel_size": 2})
	if probeRes.IsError || probePayload["fits_now"] != true {
		t.Fatalf("placement_probe: %+v", probePayload)
	}

	// plan_required before planning dynamo-disagg.
	reqRes, reqPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_create", map[string]any{
		"name": "http-pd", "cluster_id": cls.ID, "model": "Qwen/Qwen3-8B", "preset": "dynamo-disagg",
	})
	if !reqRes.IsError || reqPayload["code"] != "plan_required" {
		t.Fatalf("expected plan_required, got: %+v", reqPayload)
	}

	planRes, planPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_plan", map[string]any{
		"name": "http-pd", "cluster_id": cls.ID, "model": "Qwen/Qwen3-8B", "preset": "dynamo-disagg",
		"roles": map[string]any{
			"prefill": map[string]any{"replicas": 1, "tensor_parallel_size": 2},
			"decode":  map[string]any{"replicas": 1, "tensor_parallel_size": 2},
		},
	})
	if planRes.IsError {
		t.Fatalf("deployment_plan: %+v", planPayload)
	}
	planID := planPayload["plan_id"].(string)
	planDigest := planPayload["plan_digest"].(string)

	// plan_stale on mismatched digest.
	staleRes, stalePayload := callMCPHTTP(t, h, apiTok.Token, "deployment_create", map[string]any{
		"cluster_id": cls.ID, "plan_id": planID, "expected_digest": "sha256:mismatch",
	})
	if !staleRes.IsError || stalePayload["code"] != "plan_stale" {
		t.Fatalf("expected plan_stale, got: %+v", stalePayload)
	}

	createRes, createPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_create", map[string]any{
		"cluster_id": cls.ID, "plan_id": planID, "expected_digest": planDigest,
	})
	if createRes.IsError {
		t.Fatalf("deployment_create: %+v", createPayload)
	}
	depID := createPayload["id"].(string)

	dupRes, dupPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_create", map[string]any{
		"name": "http-pd", "cluster_id": cls.ID, "model": "Qwen/Qwen3-8B", "preset": "dynamo-agg",
	})
	if !dupRes.IsError || dupPayload["code"] != "duplicate_deployment_name" {
		t.Fatalf("expected duplicate_deployment_name, got: %+v", dupPayload)
	}
	if cs, ok := dupPayload["conflict_state"].(map[string]any); !ok || cs["id"] != depID {
		t.Fatalf("expected conflict_state.id=%s, got: %+v", depID, dupPayload)
	}

	trimRes, trimPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_get", map[string]any{"deployment_id": depID})
	if trimRes.IsError {
		t.Fatalf("deployment_get trimmed: %+v", trimPayload)
	}
	if _, hasManifest := trimPayload["manifest"]; hasManifest {
		t.Fatal("trimmed deployment_get must omit manifest")
	}

	fullGetRes, fullGetPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_get", map[string]any{
		"deployment_id": depID,
		"include":       []string{"configuration", "pods", "events"},
	})
	if fullGetRes.IsError || fullGetPayload["manifest"] == nil || fullGetPayload["pods"] == nil || fullGetPayload["events"] == nil {
		t.Fatalf("deployment_get full include failed: %+v", fullGetPayload)
	}

	diagRes, diagPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_diagnose", map[string]any{"deployment_id": depID})
	if diagRes.IsError || diagPayload["untrustedText"] != true {
		t.Fatalf("deployment_diagnose: %+v", diagPayload)
	}

	logsRes, logsPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_logs", map[string]any{"deployment_id": depID})
	if logsRes.IsError || logsPayload["untrustedText"] != true || strings.Contains(logsRes.Content[0].Text, "hf_stubexample1234567890") {
		t.Fatalf("deployment_logs: %+v", logsPayload)
	}

	dryRes, dryPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_runtime_config_patch", map[string]any{
		"deployment_id": depID,
		"components":    map[string]any{"decode": map[string]any{"env": map[string]string{"VLLM_LOGGING_LEVEL": "INFO"}}},
	})
	if dryRes.IsError || dryPayload["dry_run"] != true || dryPayload["applied"] != false {
		t.Fatalf("patch dry_run default failed: %+v", dryPayload)
	}

	applyRes, applyPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_runtime_config_patch", map[string]any{
		"deployment_id": depID,
		"dry_run":       false,
		"components":    map[string]any{"decode": map[string]any{"env": map[string]string{"VLLM_LOGGING_LEVEL": "INFO"}}},
	})
	if applyRes.IsError || applyPayload["applied"] != true {
		t.Fatalf("patch apply failed: %+v", applyPayload)
	}

	protRes, protPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_runtime_config_patch", map[string]any{
		"deployment_id": depID,
		"components":    map[string]any{"decode": map[string]any{"unset_env": []string{"HF_TOKEN"}}},
	})
	if !protRes.IsError || protPayload["code"] != "protected_env_immutable" {
		t.Fatalf("expected protected_env_immutable, got: %+v", protPayload)
	}

	// Sync delete -> deleted.
	delRes, delPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_delete", map[string]any{"deployment_id": depID})
	if delRes.IsError || delPayload["status"] != "deleted" {
		t.Fatalf("deployment_delete sync: %+v", delPayload)
	}

	// Async delete -> deleting then removed in background.
	stub.SetDeleteDelay(1150 * time.Millisecond)
	slowCreateRes, slowCreate := callMCPHTTP(t, h, apiTok.Token, "deployment_create", map[string]any{
		"name": "http-slow", "cluster_id": cls.ID, "model": "Qwen/Qwen3-8B",
	})
	if slowCreateRes.IsError {
		t.Fatalf("create http-slow: %+v", slowCreate)
	}
	slowID := slowCreate["id"].(string)
	slowDelRes, slowDel := callMCPHTTP(t, h, apiTok.Token, "deployment_delete", map[string]any{"deployment_id": slowID})
	if slowDelRes.IsError || slowDel["status"] != "deleting" {
		t.Fatalf("expected status=deleting on slow HTTP MCP delete, got: %+v", slowDel)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if _, found, _ := st.GetDeployment(ctx, slowID); !found {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if _, found, _ := st.GetDeployment(ctx, slowID); found {
		t.Fatal("expected async HTTP MCP delete to finish in background")
	}

	// Storage chain: unallowed local-disk blocked; allowed local-disk + scan + model cache create/delete succeed.
	denyVolRes, denyVol := callMCPHTTP(t, h, apiTok.Token, "storage_volume_create", map[string]any{
		"cluster_id": cls.ID, "name": "blocked", "kind": "local-disk", "path": "/etc/blocked",
	})
	if !denyVolRes.IsError || denyVol["code"] != "storage_path_not_allowed" {
		t.Fatalf("expected storage_path_not_allowed, got: %+v", denyVol)
	}

	volRes, vol := callMCPHTTP(t, h, apiTok.Token, "storage_volume_create", map[string]any{
		"cluster_id": cls.ID, "name": "http-nfs", "kind": "nfs", "capacity": "200Gi",
	})
	if volRes.IsError {
		t.Fatalf("storage_volume_create nfs: %+v", vol)
	}
	volID := vol["id"].(string)

	mcRes, mc := callMCPHTTP(t, h, apiTok.Token, "model_cache_create", map[string]any{
		"cluster_id": cls.ID, "volume_id": volID, "repo_id": "Qwen/Qwen3-8B", "revision": "main",
	})
	if mcRes.IsError || mc["status"] != "ready" {
		t.Fatalf("model_cache_create: %+v", mc)
	}

	scanRes, scan := callMCPHTTP(t, h, apiTok.Token, "storage_volume_scan", map[string]any{"volume_id": volID})
	if scanRes.IsError || scan["volume"] == nil {
		t.Fatalf("storage_volume_scan: %+v", scan)
	}

	mcDelRes, mcDel := callMCPHTTP(t, h, apiTok.Token, "model_cache_delete", map[string]any{"model_cache_id": mc["id"]})
	if mcDelRes.IsError || mcDel["deleted"] != true {
		t.Fatalf("model_cache_delete: %+v", mcDel)
	}
	if _, stillOK, _ := st.GetVolume(ctx, volID); !stillOK {
		t.Fatal("model_cache_delete must not delete backing volume")
	}
}

func TestMCPEstimateAndSimulationOverHTTP(t *testing.T) {
	ctx := context.Background()

	// Core-only router rejects estimate and simulation tools with scope_required.
	coreStore := store.NewMemoryStore()
	coreCfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("mcp-p43-core-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
		MCPProfiles:      []string{"core"},
	}
	coreAuth := auth.NewServiceWithStore(coreCfg.AdminUsername, coreCfg.AdminPassword, coreCfg.SessionSecret, coreStore)
	coreRouter := NewRouterWithOptions(coreCfg, coreAuth, coreStore, k8s.NewStubClient(), nil, RouterOptions{Version: "0.4.3", Commit: "p43core"})
	coreLogin := doJSON(t, coreRouter, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var coreSess struct{ Token string `json:"token"` }
	_ = json.Unmarshal(coreLogin.Body.Bytes(), &coreSess)
	coreTokRes := doJSON(t, coreRouter, http.MethodPost, "/api/v1/auth/tokens", coreSess.Token, map[string]any{"name": "core-only-p43"})
	var coreAPITok struct{ Token string `json:"token"` }
	_ = json.Unmarshal(coreTokRes.Body.Bytes(), &coreAPITok)

	for _, tool := range []string{"estimate_support", "trace_list"} {
		res, payload := callMCPHTTP(t, coreRouter, coreAPITok.Token, tool, map[string]any{})
		if !res.IsError || payload["code"] != mcp.ErrCodeScopeRequired {
			t.Fatalf("expected scope_required for %s on core-only router, got %+v", tool, payload)
		}
	}

	// Unconfigured HTTP AISimulate mode returns unavailable with zero heuristic fallback.
	unavailStore := store.NewMemoryStore()
	unavailCfg := config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("mcp-p43-unavail-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
		AISimulateMode:   config.AISimulateModeHTTP,
		AISimulateURL:    "",
		MCPProfiles:      []string{"core", "estimate"},
	}
	unavailAuth := auth.NewServiceWithStore(unavailCfg.AdminUsername, unavailCfg.AdminPassword, unavailCfg.SessionSecret, unavailStore)
	unavailRouter := NewRouterWithOptions(unavailCfg, unavailAuth, unavailStore, k8s.NewStubClient(), nil, RouterOptions{Version: "0.4.3", Commit: "p43unav"})
	uLogin := doJSON(t, unavailRouter, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var uSess struct{ Token string `json:"token"` }
	_ = json.Unmarshal(uLogin.Body.Bytes(), &uSess)
	uTokRes := doJSON(t, unavailRouter, http.MethodPost, "/api/v1/auth/tokens", uSess.Token, map[string]any{"name": "unavail-agent"})
	var uAPITok struct{ Token string `json:"token"` }
	_ = json.Unmarshal(uTokRes.Body.Bytes(), &uAPITok)

	uRes, uPayload := callMCPHTTP(t, unavailRouter, uAPITok.Token, "estimate_replay", map[string]any{"model": "Qwen/Qwen3-8B"})
	if !uRes.IsError || uPayload["code"] != "unavailable" {
		t.Fatalf("expected unavailable when AISimulate HTTP URL unset, got %+v", uPayload)
	}

	// Full 4-profile router over SQLite-backed store with gv-tok-* auth.
	dbPath := filepath.Join(t.TempDir(), "mcp-p43.db")
	st, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore: %v", err)
	}
	defer func() { _ = st.Close() }()

	cfg := config.Config{
		AdminUsername:            "admin",
		AdminPassword:            "secret",
		SessionSecret:            []byte("mcp-p43-full-secret"),
		NamespacePrefix:          "gpuvortex-run-",
		StorageNamespace:         "gpuvortex-storage",
		DeleteSyncTimeoutSeconds: 1,
		AISimulateMode:           config.AISimulateModeStub,
		SimulationMode:           config.SimulationModeStub,
		MCPProfiles:              []string{"core", "storage", "estimate", "simulation"},
	}
	authSvc := auth.NewServiceWithStore(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret, st)
	h := NewRouterWithOptions(cfg, authSvc, st, k8s.NewStubClient(), nil, RouterOptions{Version: "0.4.3", Commit: "p43full"})

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var sess struct{ Token string `json:"token"` }
	_ = json.Unmarshal(login.Body.Bytes(), &sess)
	tokRes := doJSON(t, h, http.MethodPost, "/api/v1/auth/tokens", sess.Token, map[string]any{"name": "p43-agent", "expiresInDays": 7})
	var apiTok struct{ Token string `json:"token"` }
	_ = json.Unmarshal(tokRes.Body.Bytes(), &apiTok)

	// tools/list advertises all 30 tools.
	listReq := httptest.NewRequest(http.MethodPost, "/api/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"tools/list"}`))
	listReq.Header.Set("Authorization", "Bearer "+apiTok.Token)
	listRR := httptest.NewRecorder()
	h.ServeHTTP(listRR, listReq)
	if listRR.Code != http.StatusOK {
		t.Fatalf("tools/list HTTP status %d: %s", listRR.Code, listRR.Body.String())
	}
	var listResp struct {
		Result mcp.ListToolsResult `json:"result"`
	}
	if err := json.Unmarshal(listRR.Body.Bytes(), &listResp); err != nil {
		t.Fatalf("unmarshal tools/list: %v", err)
	}
	if len(listResp.Result.Tools) != 30 {
		t.Fatalf("expected 30 tools across 4 profiles over HTTP, got %d", len(listResp.Result.Tools))
	}

	// Estimate chain: support -> replay -> recommend.
	supRes, sup := callMCPHTTP(t, h, apiTok.Token, "estimate_support", map[string]any{"model": "Qwen/Qwen3-8B", "gpu_sku": "H100-80GB"})
	if supRes.IsError || sup["supported"] != true {
		t.Fatalf("estimate_support HTTP: %+v", sup)
	}
	repRes, rep := callMCPHTTP(t, h, apiTok.Token, "estimate_replay", map[string]any{"model": "Qwen/Qwen3-8B", "preset": "dynamo-agg", "engine": "vllm", "replicas": 2})
	if repRes.IsError || rep["runId"] == nil {
		t.Fatalf("estimate_replay HTTP: %+v", rep)
	}
	recRes, rec := callMCPHTTP(t, h, apiTok.Token, "estimate_recommend", map[string]any{"model": "Qwen/Qwen3-8B", "objective": "find_configuration", "max_candidates": 2})
	if recRes.IsError || rec["candidates"] == nil {
		t.Fatalf("estimate_recommend HTTP: %+v", rec)
	}

	// Seed cluster + fixed & autoscaled deployments.
	clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", sess.Token, map[string]string{"name": "sim-http-h100"})
	var cls store.ClusterRecord
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)
	depRes, depPayload := callMCPHTTP(t, h, apiTok.Token, "deployment_create", map[string]any{
		"name": "sim-http-fixed", "cluster_id": cls.ID, "model": "Qwen/Qwen3-8B", "preset": "dynamo-agg", "replicas": 1, "tensor_parallel_size": 2,
	})
	if depRes.IsError {
		t.Fatalf("deployment_create fixed: %+v", depPayload)
	}
	fixedDepID := depPayload["id"].(string)
	autoDep := store.DeploymentRecord{
		ID:          "dep-http-auto",
		Name:        "sim-http-auto",
		ClusterID:   cls.ID,
		Namespace:   "gpuvortex-run-sim-http-auto",
		Model:       "Qwen/Qwen3-8B",
		Preset:      "dynamo-agg",
		Engine:      "vllm",
		Replicas:    1,
		TensorPar:   1,
		Autoscaling: &store.AutoscalingConfig{Enabled: true, MinReplicas: 1, MaxReplicas: 3, TargetMetric: "gpu_cache_usage_perc", TargetValue: 0.75},
		Status:      "ready",
		CreatedAt:   time.Now().UTC(),
	}
	if err := st.SaveDeployment(ctx, autoDep); err != nil {
		t.Fatalf("seed autoscaled deployment: %v", err)
	}

	// Simulation chain: trace_list -> autoscaling gate -> start (x2) -> get (compact + expanded) -> compare -> stop.
	trRes, tr := callMCPHTTP(t, h, apiTok.Token, "trace_list", map[string]any{})
	if trRes.IsError || tr["count"].(float64) < 1 {
		t.Fatalf("trace_list HTTP: %+v", tr)
	}
	gateRes, gate := callMCPHTTP(t, h, apiTok.Token, "simulation_start", map[string]any{"deployment_id": autoDep.ID, "trace_id": "chat-short-1k"})
	if !gateRes.IsError || gate["code"] != "autoscaling_disabled_for_evaluation" {
		t.Fatalf("expected autoscaling_disabled_for_evaluation over HTTP, got %+v", gate)
	}
	s1Res, s1 := callMCPHTTP(t, h, apiTok.Token, "simulation_start", map[string]any{"deployment_id": fixedDepID, "trace_id": "chat-short-1k", "concurrency": 4})
	if s1Res.IsError {
		t.Fatalf("simulation_start 1 HTTP: %+v", s1)
	}
	s1ID := s1["id"].(string)
	s2Res, s2 := callMCPHTTP(t, h, apiTok.Token, "simulation_start", map[string]any{"deployment_id": fixedDepID, "trace_id": "chat-short-1k", "concurrency": 16})
	if s2Res.IsError {
		t.Fatalf("simulation_start 2 HTTP: %+v", s2)
	}
	s2ID := s2["id"].(string)

	for _, id := range []string{s1ID, s2ID} {
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			gRes, g := callMCPHTTP(t, h, apiTok.Token, "simulation_get", map[string]any{"simulation_id": id})
			if !gRes.IsError && g["status"] == "succeeded" {
				break
			}
			time.Sleep(15 * time.Millisecond)
		}
	}

	compactRes, compact := callMCPHTTP(t, h, apiTok.Token, "simulation_get", map[string]any{"simulation_id": s1ID})
	if compactRes.IsError || compact["status"] != "succeeded" || compact["telemetry_post"] != nil {
		t.Fatalf("compact simulation_get HTTP: %+v", compact)
	}
	expRes, exp := callMCPHTTP(t, h, apiTok.Token, "simulation_get", map[string]any{"simulation_id": s1ID, "include": []string{"telemetry_post", "forensics"}})
	if expRes.IsError || exp["telemetry_post"] == nil || exp["forensics"] == nil {
		t.Fatalf("expanded simulation_get HTTP: %+v", exp)
	}
	cmpRes, cmp := callMCPHTTP(t, h, apiTok.Token, "evaluation_compare", map[string]any{"simulation_ids": []string{s1ID, s2ID}, "baseline_id": s1ID})
	if cmpRes.IsError || cmp["scope"] != "graph" {
		t.Fatalf("evaluation_compare HTTP: %+v", cmp)
	}
	stopRes, stopPayload := callMCPHTTP(t, h, apiTok.Token, "simulation_stop", map[string]any{"simulation_id": s1ID})
	if stopRes.IsError || stopPayload["status"] != "succeeded" {
		t.Fatalf("idempotent simulation_stop HTTP: %+v", stopPayload)
	}
}

func TestSPAHandlerServesFaviconSVG(t *testing.T) {
	staticDir := t.TempDir()
	const canonicalSVG = `<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg"><circle cx="16.2" cy="16.2" r="2" fill="#1E8E8E" /></svg>`
	const indexHTML = `<!doctype html><html><head><link rel="icon" type="image/svg+xml" href="/favicon.svg" /></head><body>spa</body></html>`
	if err := os.WriteFile(filepath.Join(staticDir, "favicon.svg"), []byte(canonicalSVG), 0o644); err != nil {
		t.Fatalf("write favicon.svg: %v", err)
	}
	if err := os.WriteFile(filepath.Join(staticDir, "index.html"), []byte(indexHTML), 0o644); err != nil {
		t.Fatalf("write index.html: %v", err)
	}

	st := store.NewMemoryStore()
	authSvc := auth.NewService("admin", "secret", []byte("favicon-test-secret"))
	h := NewRouter(config.Config{
		AdminUsername:    "admin",
		AdminPassword:    "secret",
		SessionSecret:    []byte("favicon-test-secret"),
		NamespacePrefix:  "gpuvortex-run-",
		StorageNamespace: "gpuvortex-storage",
		StaticDir:        staticDir,
	}, authSvc, st, k8s.NewStubClient(), nil)

	req := httptest.NewRequest(http.MethodGet, "/favicon.svg", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /favicon.svg status=%d, want 200", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); !strings.Contains(ct, "image/svg+xml") {
		t.Fatalf("GET /favicon.svg Content-Type=%q, want image/svg+xml", ct)
	}
	if got := rec.Body.String(); got != canonicalSVG {
		t.Fatalf("GET /favicon.svg body=%q, want canonical SVG", got)
	}

	fallbackReq := httptest.NewRequest(http.MethodGet, "/clusters/unknown-route", nil)
	fallbackRec := httptest.NewRecorder()
	h.ServeHTTP(fallbackRec, fallbackReq)
	if fallbackRec.Code != http.StatusOK {
		t.Fatalf("GET /clusters/unknown-route status=%d, want 200", fallbackRec.Code)
	}
	if got := fallbackRec.Body.String(); got != indexHTML {
		t.Fatalf("GET /clusters/unknown-route body=%q, want SPA index.html", got)
	}
}

func TestSavedDeploymentPlansHTTPAndRestartRecovery(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "saved-plans.db")
	st, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore: %v", err)
	}
	cfg := config.Config{
		AdminUsername:            "admin",
		AdminPassword:            "secret",
		SessionSecret:            []byte("saved-plans-http-secret"),
		NamespacePrefix:          "gpuvortex-run-",
		StorageNamespace:         "gpuvortex-storage",
		DeleteSyncTimeoutSeconds: 2,
	}
	kc := k8s.NewStubClient()
	authSvc := auth.NewServiceWithStore(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret, st)
	h := NewRouter(cfg, authSvc, st, kc, nil)

	// Auth guard: unauthenticated requests rejected with 401.
	for _, path := range []string{"/api/v1/deployments/plans", "/api/v1/deployments/plans/pln-any"} {
		unauth := httptest.NewRecorder()
		h.ServeHTTP(unauth, httptest.NewRequest(http.MethodGet, path, nil))
		if unauth.Code != http.StatusUnauthorized {
			t.Fatalf("expected 401 for unauthenticated GET %s, got %d", path, unauth.Code)
		}
	}

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{"username": "admin", "password": "secret"})
	var sess struct{ Token string `json:"token"` }
	_ = json.Unmarshal(login.Body.Bytes(), &sess)
	if sess.Token == "" {
		t.Fatalf("expected session token, got %d %s", login.Code, login.Body.String())
	}

	clsRes := doJSON(t, h, http.MethodPost, "/api/v1/clusters", sess.Token, map[string]string{"name": "plans-h100"})
	if clsRes.Code != http.StatusCreated {
		t.Fatalf("create cluster: %d %s", clsRes.Code, clsRes.Body.String())
	}
	var cls store.ClusterRecord
	_ = json.Unmarshal(clsRes.Body.Bytes(), &cls)
	cls2Res := doJSON(t, h, http.MethodPost, "/api/v1/clusters", sess.Token, map[string]string{"name": "plans-other"})
	var cls2 store.ClusterRecord
	_ = json.Unmarshal(cls2Res.Body.Bytes(), &cls2)

	// Create saved plan with optional estimate metadata.
	planPayload := map[string]any{
		"name":                "http-saved-plan",
		"clusterId":           cls.ID,
		"model":               "Qwen/Qwen3-8B",
		"preset":              "dynamo-disagg",
		"engine":              "vllm",
		"estimateRunId":       "est-http-1",
		"workload":            map[string]any{"inputTokens": 512, "outputTokens": 256},
		"candidates":          []map[string]any{{"id": "cand-http-1", "preset": "dynamo-disagg"}},
		"selectedCandidateId": "cand-http-1",
		"roles": map[string]any{
			"prefill": map[string]any{"replicas": 1, "tensorParallelSize": 2},
			"decode":  map[string]any{"replicas": 1, "tensorParallelSize": 2},
		},
	}
	planRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments/plan", sess.Token, planPayload)
	if planRes.Code != http.StatusOK {
		t.Fatalf("POST /api/v1/deployments/plan: %d %s", planRes.Code, planRes.Body.String())
	}
	var plan struct {
		PlanID     string `json:"planId"`
		PlanDigest string `json:"planDigest"`
		Manifest   string `json:"manifest"`
		Status     string `json:"status"`
	}
	_ = json.Unmarshal(planRes.Body.Bytes(), &plan)
	if plan.PlanID == "" || plan.PlanDigest == "" || plan.Status != "planned" {
		t.Fatalf("unexpected plan response: %+v", plan)
	}

	// Seed an expired plan on second cluster.
	_ = st.CreateDeploymentPlan(ctx, store.DeploymentPlan{
		ID:        "pln-http-expired",
		ClusterID: cls2.ID,
		Name:      "expired-http-plan",
		Digest:    "sha256:httpexp",
		Manifest:  `{"kind":"DynamoGraphDeployment","expired":true}`,
		CreatedAt: time.Now().UTC().Add(-2 * time.Hour),
		ExpiresAt: time.Now().UTC().Add(-1 * time.Hour),
	})

	// List validates limit, filters by clusterId, omits manifest.
	badLimit := doJSON(t, h, http.MethodGet, "/api/v1/deployments/plans?limit=-1", sess.Token, nil)
	if badLimit.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for negative limit, got %d %s", badLimit.Code, badLimit.Body.String())
	}
	listRes := doJSON(t, h, http.MethodGet, "/api/v1/deployments/plans?clusterId="+cls.ID+"&limit=10", sess.Token, nil)
	if listRes.Code != http.StatusOK {
		t.Fatalf("GET /api/v1/deployments/plans: %d %s", listRes.Code, listRes.Body.String())
	}
	if strings.Contains(listRes.Body.String(), `"manifest"`) {
		t.Fatalf("list plans must omit manifest: %s", listRes.Body.String())
	}
	var listBody struct {
		Items []map[string]any `json:"items"`
	}
	_ = json.Unmarshal(listRes.Body.Bytes(), &listBody)
	if len(listBody.Items) != 1 || listBody.Items[0]["id"] != plan.PlanID || listBody.Items[0]["status"] != "planned" {
		t.Fatalf("unexpected filtered plan list: %+v", listBody.Items)
	}

	// 404 on unknown plan ID; 200 full snapshot on known plan ID.
	missRes := doJSON(t, h, http.MethodGet, "/api/v1/deployments/plans/pln-missing", sess.Token, nil)
	if missRes.Code != http.StatusNotFound {
		t.Fatalf("expected 404 for unknown plan ID, got %d %s", missRes.Code, missRes.Body.String())
	}
	getRes := doJSON(t, h, http.MethodGet, "/api/v1/deployments/plans/"+plan.PlanID, sess.Token, nil)
	if getRes.Code != http.StatusOK {
		t.Fatalf("GET /api/v1/deployments/plans/{id}: %d %s", getRes.Code, getRes.Body.String())
	}
	var detail map[string]any
	_ = json.Unmarshal(getRes.Body.Bytes(), &detail)
	if detail["manifest"] != plan.Manifest || detail["digest"] != plan.PlanDigest || detail["estimateRunId"] != "est-http-1" || detail["selectedCandidateId"] != "cand-http-1" {
		t.Fatalf("unexpected plan detail: %+v", detail)
	}

	// Consume plan -> plan GET projects succeeded/ready while preserving frozen snapshot.
	createPayload := map[string]any{
		"clusterId":      cls.ID,
		"planId":         plan.PlanID,
		"expectedDigest": plan.PlanDigest,
	}
	depRes := doJSON(t, h, http.MethodPost, "/api/v1/deployments", sess.Token, createPayload)
	if depRes.Code != http.StatusCreated {
		t.Fatalf("POST /api/v1/deployments from plan: %d %s", depRes.Code, depRes.Body.String())
	}
	var dep store.DeploymentRecord
	_ = json.Unmarshal(depRes.Body.Bytes(), &dep)

	// Confirm /api/v1/deployments/{id}/status route still works without mux conflict.
	statusRes := doJSON(t, h, http.MethodGet, "/api/v1/deployments/"+dep.ID+"/status", sess.Token, nil)
	if statusRes.Code != http.StatusOK {
		t.Fatalf("GET /api/v1/deployments/{id}/status: %d %s", statusRes.Code, statusRes.Body.String())
	}

	afterDeploy := doJSON(t, h, http.MethodGet, "/api/v1/deployments/plans/"+plan.PlanID, sess.Token, nil)
	if afterDeploy.Code != http.StatusOK {
		t.Fatalf("GET plan after deploy: %d %s", afterDeploy.Code, afterDeploy.Body.String())
	}
	var afterDetail map[string]any
	_ = json.Unmarshal(afterDeploy.Body.Bytes(), &afterDetail)
	if afterDetail["status"] != "succeeded" || afterDetail["deploymentStatus"] != "ready" || afterDetail["deploymentId"] != dep.ID || afterDetail["isTerminal"] != true {
		t.Fatalf("unexpected projected status after deploy: %+v", afterDetail)
	}
	if afterDetail["manifest"] != plan.Manifest || afterDetail["digest"] != plan.PlanDigest {
		t.Fatalf("frozen snapshot mutated after deploy")
	}

	// Simulate server restart by closing and reopening the same SQLite DB file.
	if err := st.Close(); err != nil {
		t.Fatalf("close sqlite before restart: %v", err)
	}
	reopened, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen sqlite after restart: %v", err)
	}
	defer reopened.Close()
	authSvc2 := auth.NewServiceWithStore(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret, reopened)
	h2 := NewRouter(cfg, authSvc2, reopened, kc, nil)

	restartList := doJSON(t, h2, http.MethodGet, "/api/v1/deployments/plans", sess.Token, nil)
	if restartList.Code != http.StatusOK {
		t.Fatalf("GET plans after restart: %d %s", restartList.Code, restartList.Body.String())
	}
	var rList struct {
		Items []map[string]any `json:"items"`
	}
	_ = json.Unmarshal(restartList.Body.Bytes(), &rList)
	if len(rList.Items) != 2 {
		t.Fatalf("expected 2 saved plans after restart, got %+v", rList.Items)
	}
	restartDetailRes := doJSON(t, h2, http.MethodGet, "/api/v1/deployments/plans/"+plan.PlanID, sess.Token, nil)
	var restartDetail map[string]any
	_ = json.Unmarshal(restartDetailRes.Body.Bytes(), &restartDetail)
	if restartDetail["status"] != "succeeded" || restartDetail["manifest"] != plan.Manifest || restartDetail["digest"] != plan.PlanDigest {
		t.Fatalf("unexpected plan detail after restart: %+v", restartDetail)
	}

	// Expired plan remains readable via GET after restart, but still returns 409 plan_stale on deploy.
	expGet := doJSON(t, h2, http.MethodGet, "/api/v1/deployments/plans/pln-http-expired", sess.Token, nil)
	if expGet.Code != http.StatusOK {
		t.Fatalf("GET expired plan after restart: %d %s", expGet.Code, expGet.Body.String())
	}
	var expDetail map[string]any
	_ = json.Unmarshal(expGet.Body.Bytes(), &expDetail)
	if expDetail["status"] != "expired" || expDetail["isTerminal"] != true {
		t.Fatalf("unexpected expired plan projection: %+v", expDetail)
	}
	staleCreate := doJSON(t, h2, http.MethodPost, "/api/v1/deployments", sess.Token, map[string]any{
		"clusterId":      cls2.ID,
		"planId":         "pln-http-expired",
		"expectedDigest": "sha256:httpexp",
	})
	if staleCreate.Code != http.StatusConflict || !strings.Contains(staleCreate.Body.String(), "plan_stale") {
		t.Fatalf("expected 409 plan_stale on expired plan after restart, got %d %s", staleCreate.Code, staleCreate.Body.String())
	}

	// Deleting linked deployment projects deleted terminal state on the saved plan.
	delRes := doJSON(t, h2, http.MethodDelete, "/api/v1/deployments/"+dep.ID, sess.Token, nil)
	if delRes.Code != http.StatusOK {
		t.Fatalf("DELETE deployment: %d %s", delRes.Code, delRes.Body.String())
	}
	afterDel := doJSON(t, h2, http.MethodGet, "/api/v1/deployments/plans/"+plan.PlanID, sess.Token, nil)
	var afterDelDetail map[string]any
	_ = json.Unmarshal(afterDel.Body.Bytes(), &afterDelDetail)
	if afterDelDetail["status"] != "deleted" || afterDelDetail["isTerminal"] != true {
		t.Fatalf("expected deleted terminal projection after deployment delete, got %+v", afterDelDetail)
	}
}

func TestCatalogRoutesAuthCRUDAndCapacityEstimate(t *testing.T) {
	h := newTestHandler()

	// Unauthenticated requests are rejected.
	for _, tc := range []struct {
		method string
		path   string
	}{
		{http.MethodGet, "/api/v1/catalog/models"},
		{http.MethodPost, "/api/v1/catalog/models"},
		{http.MethodPut, "/api/v1/catalog/models/cat-1"},
		{http.MethodDelete, "/api/v1/catalog/models/cat-1"},
	} {
		rr := doJSON(t, h, tc.method, tc.path, "", nil)
		if rr.Code != http.StatusUnauthorized {
			t.Fatalf("%s %s expected 401 without auth, got %d", tc.method, tc.path, rr.Code)
		}
	}

	login := doJSON(t, h, http.MethodPost, "/api/v1/auth/login", "", map[string]string{
		"username": "admin",
		"password": "secret",
	})
	var sess struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(login.Body.Bytes(), &sess)

	// Invalid maxOutputTokens > contextLength -> 400.
	badRes := doJSON(t, h, http.MethodPost, "/api/v1/catalog/models", sess.Token, map[string]any{
		"name":            "Bad Output",
		"repoId":          "acme/bad-out",
		"contextLength":   4096,
		"maxOutputTokens": 8192,
		"parametersB":     24,
		"inputTypes":      []string{"text"},
		"outputTypes":     []string{"text"},
	})
	if badRes.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 invalid maxOutputTokens, got %d: %s", badRes.Code, badRes.Body.String())
	}

	// Create custom model -> 201.
	createRes := doJSON(t, h, http.MethodPost, "/api/v1/catalog/models", sess.Token, map[string]any{
		"name":            "Acme Custom 24B",
		"repoId":          "acme/custom-titan",
		"publisher":       "Acme AI",
		"task":            "Text Generation",
		"dtype":           "bf16",
		"weightGiB":       48,
		"contextLength":   32768,
		"maxOutputTokens": 4096,
		"parametersB":     24,
		"inputTypes":      []string{"text"},
		"outputTypes":     []string{"text"},
		"defaultEngine":   "sglang",
		"defaultPreset":   "dynamo-disagg",
	})
	if createRes.Code != http.StatusCreated {
		t.Fatalf("expected 201 creating custom model, got %d: %s", createRes.Code, createRes.Body.String())
	}
	var created store.ModelCatalogEntry
	_ = json.Unmarshal(createRes.Body.Bytes(), &created)

	// Duplicate repoId -> 409.
	dupRes := doJSON(t, h, http.MethodPost, "/api/v1/catalog/models", sess.Token, map[string]any{
		"name":            "Dup",
		"repoId":          "acme/custom-titan",
		"contextLength":   8192,
		"maxOutputTokens": 2048,
		"parametersB":     24,
		"inputTypes":      []string{"text"},
		"outputTypes":     []string{"text"},
	})
	if dupRes.Code != http.StatusConflict {
		t.Fatalf("expected 409 duplicate repoId, got %d: %s", dupRes.Code, dupRes.Body.String())
	}

	// Capacity estimate picks up custom parametersB when omitted.
	capRes := doJSON(t, h, http.MethodPost, "/api/v1/capacity/estimate", sess.Token, map[string]any{
		"model":        "acme/custom-titan",
		"quantization": "bf16",
		"gpuMemoryGiB": 80,
	})
	if capRes.Code != http.StatusOK {
		t.Fatalf("expected 200 capacity estimate, got %d: %s", capRes.Code, capRes.Body.String())
	}
	var capBody struct {
		InferredParamsBillions float64 `json:"inferredParamsBillions"`
	}
	_ = json.Unmarshal(capRes.Body.Bytes(), &capBody)
	if capBody.InferredParamsBillions != 24 {
		t.Fatalf("expected catalog parametersB=24 in capacity estimate, got %v", capBody.InferredParamsBillions)
	}

	// Update custom model -> 200 and capacity estimate reflects updated parametersB.
	updRes := doJSON(t, h, http.MethodPut, "/api/v1/catalog/models/"+created.ID, sess.Token, map[string]any{
		"name":            "Acme Custom 30B",
		"repoId":          "acme/custom-titan",
		"publisher":       "Acme AI",
		"task":            "Text Generation",
		"dtype":           "bf16",
		"weightGiB":       60,
		"contextLength":   32768,
		"maxOutputTokens": 4096,
		"parametersB":     30,
		"inputTypes":      []string{"text"},
		"outputTypes":     []string{"text"},
		"defaultEngine":   "sglang",
		"defaultPreset":   "dynamo-disagg",
	})
	if updRes.Code != http.StatusOK {
		t.Fatalf("expected 200 update, got %d: %s", updRes.Code, updRes.Body.String())
	}
	capRes2 := doJSON(t, h, http.MethodPost, "/api/v1/capacity/estimate", sess.Token, map[string]any{
		"model":        "acme/custom-titan",
		"quantization": "bf16",
		"gpuMemoryGiB": 80,
	})
	_ = json.Unmarshal(capRes2.Body.Bytes(), &capBody)
	if capBody.InferredParamsBillions != 30 {
		t.Fatalf("expected updated catalog parametersB=30, got %v", capBody.InferredParamsBillions)
	}

	// Delete custom model -> capacity estimate reverts to regex fallback (8B).
	delRes := doJSON(t, h, http.MethodDelete, "/api/v1/catalog/models/"+created.ID, sess.Token, nil)
	if delRes.Code != http.StatusOK {
		t.Fatalf("expected 200 delete, got %d: %s", delRes.Code, delRes.Body.String())
	}
	capRes3 := doJSON(t, h, http.MethodPost, "/api/v1/capacity/estimate", sess.Token, map[string]any{
		"model":        "acme/custom-titan",
		"quantization": "bf16",
		"gpuMemoryGiB": 80,
	})
	_ = json.Unmarshal(capRes3.Body.Bytes(), &capBody)
	if capBody.InferredParamsBillions != 8 {
		t.Fatalf("expected fallback 8B after delete, got %v", capBody.InferredParamsBillions)
	}
}

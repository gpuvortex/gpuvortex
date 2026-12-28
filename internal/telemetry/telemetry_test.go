// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	kubefake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

func TestNormalizeAndMatchPrometheusNode(t *testing.T) {
	if got := NormalizeNodeName("  GPU-Node-01.Prod.Cluster.Local:9400  "); got != "gpu-node-01.prod.cluster.local" {
		t.Fatalf("unexpected NormalizeNodeName: %q", got)
	}
	if got := NormalizeNodeName("[2001:db8::1]:9400"); got != "2001:db8::1" {
		t.Fatalf("unexpected IPv6 NormalizeNodeName: %q", got)
	}
	if got := NormalizeNodeName("2001:db8::1"); got != "2001:db8::1" {
		t.Fatalf("bare IPv6 should remain intact, got %q", got)
	}

	positive := [][2]string{
		{"GPU-Node-01", "gpu-node-01"},
		{"gpu-node-01.prod.cluster.local", "gpu-node-01"},
		{"gpu-node-01", "GPU-NODE-01.prod.local:9400"},
		{"gpu-node-01:9100", "gpu-node-01.prod.local:9400"},
		{"10.0.0.5", "10.0.0.5:9400"},
	}
	for _, tc := range positive {
		if !MatchPrometheusNode(tc[0], tc[1]) {
			t.Errorf("expected MatchPrometheusNode(%q, %q) == true", tc[0], tc[1])
		}
	}

	negative := [][2]string{
		{"gpu-node-01.zone-a.local", "gpu-node-01.zone-b.local"},
		{"gpu-node-01", "gpu-node-02"},
		{"10.0.0.5", "10.0.0.6"},
		{"10.0.0.5", "10"},
		{"", "gpu-node-01"},
		{"gpu-node-01", ""},
	}
	for _, tc := range negative {
		if MatchPrometheusNode(tc[0], tc[1]) {
			t.Errorf("expected MatchPrometheusNode(%q, %q) == false", tc[0], tc[1])
		}
	}
}

func TestPrometheusClientQueryAndNodeMatching(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/query" {
			http.NotFound(w, r)
			return
		}
		q := r.URL.Query().Get("query")
		w.Header().Set("Content-Type", "application/json")
		switch {
		case q == "1":
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"scalar","result":[1700000000,"1"]}}`))
		case strings.Contains(q, "DCGM_FI_DEV_GPU_UTIL"):
			_, _ = w.Write([]byte(`{
				"status": "success",
				"data": {
					"resultType": "vector",
					"result": [
						{"metric": {"instance": "GPU-NODE-1.prod.cluster.local:9400"}, "value": [1700000000, "72.46"]},
						{"metric": {"Hostname": "gpu-node-2"}, "value": [1700000000, "NaN"]}
					]
				}
			}`))
		case strings.Contains(q, "DCGM_FI_DEV_FB_USED"):
			_, _ = w.Write([]byte(`{
				"status": "success",
				"data": {
					"resultType": "vector",
					"result": [
						{"metric": {"node": "gpu-node-1"}, "value": [1700000000, "32768.25"]}
					]
				}
			}`))
		case strings.Contains(q, "DCGM_FI_DEV_FB_FREE"):
			_, _ = w.Write([]byte(`{
				"status": "success",
				"data": {
					"resultType": "vector",
					"result": [
						{"metric": {"instance": "gpu-node-1.prod.cluster.local:9400"}, "value": [1700000000, "49152"]}
					]
				}
			}`))
		default:
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"status":"error","error":"bad query Bearer secret-prom-tok"}`))
		}
	}))
	defer srv.Close()

	client := NewPrometheusClient(srv.URL, 2*time.Second)
	res, err := client.QueryNodeGPUMetrics(context.Background(), []ClusterNodeRef{
		{ClusterID: "cls-1", ClusterName: "prod", NodeName: "gpu-node-1"},
		{ClusterID: "cls-1", ClusterName: "prod", NodeName: "GPU-NODE-2.prod.cluster.local"},
	})
	if err != nil {
		t.Fatalf("QueryNodeGPUMetrics: %v", err)
	}
	if !res.Reachable || len(res.Metrics) != 1 {
		t.Fatalf("expected 1 matched metric node (NaN skipped), got %+v", res)
	}
	m := res.Metrics[0]
	if m.NodeName != "gpu-node-1" || m.GPUUtilizationPct == nil || *m.GPUUtilizationPct != 72.5 {
		t.Fatalf("unexpected GPU utilization match: %+v", m)
	}
	if m.MemoryUsedMiB == nil || *m.MemoryUsedMiB != 32768.3 || m.MemoryFreeMiB == nil || *m.MemoryFreeMiB != 49152 {
		t.Fatalf("unexpected GPU memory match: %+v", m)
	}

	// Query error sanitizes credentials.
	_, err = client.Query(context.Background(), "invalid_metric")
	if err == nil || strings.Contains(err.Error(), "secret-prom-tok") || !strings.Contains(err.Error(), "[REDACTED]") {
		t.Fatalf("expected redacted Prometheus error, got %v", err)
	}
}

func TestTelemetryOverviewLiveProbingAndGracefulDegradation(t *testing.T) {
	ctx := context.Background()
	var oneReplica int32 = 1

	promSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query().Get("query")
		w.Header().Set("Content-Type", "application/json")
		switch {
		case q == "1":
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"scalar","result":[1700000000,"1"]}}`))
		case strings.Contains(q, "DCGM_FI_DEV_GPU_UTIL"):
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[{"metric":{"instance":"H100-NODE-0.cluster.local:9400"},"value":[1700000000,"64.2"]}]}}`))
		default:
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[]}}`))
		}
	}))
	defer promSrv.Close()

	typed := kubefake.NewSimpleClientset(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "h100-node-0"},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("8")},
				Allocatable: corev1.ResourceList{corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("8")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Service{
			ObjectMeta: metav1.ObjectMeta{Name: "prometheus-server", Namespace: "monitoring", Labels: map[string]string{"app.kubernetes.io/name": "prometheus"}},
			Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Port: 9090}}},
		},
		&appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{Name: "grafana", Namespace: "monitoring", Labels: map[string]string{"app.kubernetes.io/name": "grafana"}},
			Spec:       appsv1.DeploymentSpec{Replicas: &oneReplica},
			Status:     appsv1.DeploymentStatus{AvailableReplicas: 1, ReadyReplicas: 1},
		},
	)
	dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), map[schema.GroupVersionResource]string{
		k8s.DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
	})
	kc := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
		return k8s.ClientBundle{Typed: typed, Dynamic: dyn}, nil
	})
	st := store.NewMemoryStore()
	_ = st.SaveCluster(ctx, store.ClusterRecord{
		ID:        "cls-1",
		Name:      "h100-prod",
		Ready:     true,
		GPUs:      []k8s.GPUGroup{{Vendor: "nvidia", ResourceName: "nvidia.com/gpu", NodeCount: 1, TotalGPUs: 8, AllocatableGPUs: 8}},
		CreatedAt: time.Now().UTC(),
	})

	// 1. Live monitoring stack + reachable Prometheus.
	h := NewHandler(st, kc, promSrv.URL)
	rec := httptest.NewRecorder()
	h.Overview(rec, httptest.NewRequest(http.MethodGet, "/api/v1/telemetry/overview", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 overview, got %d: %s", rec.Code, rec.Body.String())
	}
	var ov OverviewResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &ov); err != nil {
		t.Fatalf("unmarshal overview: %v", err)
	}
	byComp := make(map[string]StackComponent, len(ov.StackComponents))
	for _, c := range ov.StackComponents {
		byComp[c.Name] = c
	}
	if !byComp["prometheus"].Detected || byComp["prometheus"].Status != "ready" || byComp["prometheus"].ServiceName != "prometheus-server" {
		t.Fatalf("unexpected prometheus component: %+v", byComp["prometheus"])
	}
	if byComp["dcgm-exporter"].Detected || byComp["dcgm-exporter"].Status != "not_found" {
		t.Fatalf("expected dcgm-exporter not_found, got %+v", byComp["dcgm-exporter"])
	}
	if !byComp["grafana"].Detected || byComp["grafana"].Status != "ready" {
		t.Fatalf("unexpected grafana component: %+v", byComp["grafana"])
	}
	if ov.Prometheus == nil || !ov.Prometheus.Reachable || ov.Prometheus.Status != "ready" || len(ov.Prometheus.NodeMetrics) != 1 {
		t.Fatalf("unexpected live prometheus status: %+v", ov.Prometheus)
	}
	if *ov.Prometheus.NodeMetrics[0].GPUUtilizationPct != 64.2 {
		t.Fatalf("unexpected matched node metric: %+v", ov.Prometheus.NodeMetrics[0])
	}

	// 2. Unreachable Prometheus degrades gracefully (200 OK with warning).
	deadSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	deadURL := deadSrv.URL
	deadSrv.Close()

	degradedHandler := NewHandler(st, kc, deadURL)
	rec2 := httptest.NewRecorder()
	degradedHandler.Overview(rec2, httptest.NewRequest(http.MethodGet, "/api/v1/telemetry/overview", nil))
	if rec2.Code != http.StatusOK {
		t.Fatalf("expected 200 on unreachable Prometheus, got %d", rec2.Code)
	}
	var ov2 OverviewResponse
	_ = json.Unmarshal(rec2.Body.Bytes(), &ov2)
	if ov2.Prometheus == nil || ov2.Prometheus.Reachable || ov2.Prometheus.Status != "degraded" || len(ov2.Warnings) == 0 {
		t.Fatalf("expected degraded prometheus with warnings, got %+v", ov2)
	}

	// 3. 403 Forbidden on monitoring resources marks components unverified with warnings.
	rbTyped := kubefake.NewSimpleClientset()
	rbTyped.PrependReactor("list", "services", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "services"}, "", errors.New("denied"))
	})
	rbTyped.PrependReactor("list", "deployments", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Group: "apps", Resource: "deployments"}, "", errors.New("denied"))
	})
	rbKC := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
		return k8s.ClientBundle{Typed: rbTyped, Dynamic: dyn}, nil
	})
	rbHandler := NewHandler(st, rbKC, "")
	rec3 := httptest.NewRecorder()
	rbHandler.Overview(rec3, httptest.NewRequest(http.MethodGet, "/api/v1/telemetry/overview", nil))
	if rec3.Code != http.StatusOK {
		t.Fatalf("expected 200 on 403 overview, got %d", rec3.Code)
	}
	var ov3 OverviewResponse
	_ = json.Unmarshal(rec3.Body.Bytes(), &ov3)
	for _, c := range ov3.StackComponents {
		if c.Status != "unverified" || c.Detected {
			t.Fatalf("expected unverified component on 403, got %+v", c)
		}
	}
	if len(ov3.Warnings) == 0 {
		t.Fatal("expected RBAC warnings on 403 overview")
	}
}

func TestProbeClusterMonitoring(t *testing.T) {
	ctx := context.Background()
	promSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"scalar","result":[1700000000,"1"]}}`))
	}))
	defer promSrv.Close()

	// Reachable Prometheus with empty cluster (all components not_found).
	emptyKC := k8s.NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (k8s.ClientBundle, error) {
		return k8s.ClientBundle{
			Typed:   kubefake.NewSimpleClientset(),
			Dynamic: dynamicfake.NewSimpleDynamicClient(runtime.NewScheme()),
		}, nil
	})
	status := ProbeClusterMonitoring(ctx, emptyKC, "", promSrv.URL)
	if status.Prometheus == nil || !status.Prometheus.Reachable || status.Prometheus.Status != "ready" {
		t.Fatalf("expected ready Prometheus, got %+v", status.Prometheus)
	}
	for _, comp := range status.StackComponents {
		if comp.Status != "not_found" || comp.Detected {
			t.Fatalf("expected not_found component on empty cluster, got %+v", comp)
		}
	}

	// Unreachable Prometheus with URL credentials must redact credentials from endpoint/detail/warnings.
	deadSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
	}))
	deadURL := strings.Replace(deadSrv.URL, "http://", "http://promuser:supersecretpass@", 1)
	deadSrv.Close()

	degraded := ProbeClusterMonitoring(ctx, k8s.NewStubClient(), "", deadURL)
	if degraded.Prometheus == nil || degraded.Prometheus.Reachable || degraded.Prometheus.Status != "degraded" {
		t.Fatalf("expected degraded Prometheus, got %+v", degraded.Prometheus)
	}
	raw, _ := json.Marshal(degraded)
	if strings.Contains(string(raw), "supersecretpass") || strings.Contains(string(raw), "promuser") {
		t.Fatalf("ProbeClusterMonitoring leaked Prometheus URL credentials: %s", string(raw))
	}
}

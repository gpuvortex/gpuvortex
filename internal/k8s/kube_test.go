// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package k8s

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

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

func newFakeKubeClient(objects ...runtime.Object) (*KubeClient, *kubefake.Clientset, *dynamicfake.FakeDynamicClient) {
	typed := kubefake.NewSimpleClientset(objects...)
	if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
		fd.FakedServerVersion = &version.Info{GitVersion: "v1.31.2"}
	}
	scheme := runtime.NewScheme()
	dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(scheme, map[schema.GroupVersionResource]string{
		DynamoGraphDeploymentGVR: "DynamoGraphDeploymentList",
	})
	client := NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (ClientBundle, error) {
		return ClientBundle{Typed: typed, Dynamic: dyn}, nil
	})
	return client, typed, dyn
}

func TestKubeClientConnectivityAndGPUDiscovery(t *testing.T) {
	ctx := context.Background()
	nodes := []runtime.Object{
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-node-1"},
			Status: corev1.NodeStatus{
				Capacity: corev1.ResourceList{
					nvidiaGPUResource: resource.MustParse("8"),
				},
				Allocatable: corev1.ResourceList{
					nvidiaGPUResource: resource.MustParse("8"),
				},
				Conditions: []corev1.NodeCondition{
					{Type: corev1.NodeReady, Status: corev1.ConditionTrue},
				},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-node-2"},
			Status: corev1.NodeStatus{
				Capacity: corev1.ResourceList{
					nvidiaGPUResource: resource.MustParse("4"),
				},
				Allocatable: corev1.ResourceList{
					nvidiaGPUResource: resource.MustParse("2"),
				},
				Conditions: []corev1.NodeCondition{
					{Type: corev1.NodeReady, Status: corev1.ConditionFalse},
				},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "cpu-node-1"},
			Status: corev1.NodeStatus{
				Conditions: []corev1.NodeCondition{
					{Type: corev1.NodeReady, Status: corev1.ConditionTrue},
				},
			},
		},
	}

	client, _, _ := newFakeKubeClient(nodes...)
	health, err := client.CheckConnectivity(ctx, "")
	if err != nil {
		t.Fatalf("CheckConnectivity: %v", err)
	}
	if !health.Healthy || health.Version != "v1.31.2" || health.NodeCount != 3 || health.ReadyNodes != 2 {
		t.Fatalf("unexpected cluster health: %+v", health)
	}

	gpus, err := client.DiscoverGPUs(ctx, ClusterTarget{ID: "cls-1"})
	if err != nil {
		t.Fatalf("DiscoverGPUs: %v", err)
	}
	if len(gpus) != 1 {
		t.Fatalf("expected 1 GPU group, got %+v", gpus)
	}
	if gpus[0].NodeCount != 2 || gpus[0].TotalGPUs != 12 || gpus[0].AllocatableGPUs != 10 {
		t.Fatalf("unexpected GPU summary: %+v", gpus[0])
	}

	emptyClient, _, _ := newFakeKubeClient()
	emptyGPUs, err := emptyClient.DiscoverGPUs(ctx, ClusterTarget{ID: "cls-empty"})
	if err != nil {
		t.Fatalf("DiscoverGPUs empty: %v", err)
	}
	if len(emptyGPUs) != 0 {
		t.Fatalf("expected 0 GPU groups for CPU-only cluster, got %+v", emptyGPUs)
	}
}

func TestKubeClientDynamoPlatformStatus(t *testing.T) {
	ctx := context.Background()

	// Missing dynamo-system namespace.
	clientMissing, _, _ := newFakeKubeClient()
	st, err := clientMissing.GetDynamoPlatformStatus(ctx, ClusterTarget{ID: "cls-1"})
	if err != nil {
		t.Fatalf("GetDynamoPlatformStatus missing: %v", err)
	}
	if st.Installed {
		t.Fatalf("expected Installed=false when dynamo-system missing: %+v", st)
	}

	// Installed dynamo-system with operator, grove, and CRD.
	replicas := int32(1)
	clientReady, typed, _ := newFakeKubeClient(
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "dynamo-system"}},
		&appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{Name: "dynamo-platform-operator", Namespace: "dynamo-system"},
			Spec: appsv1.DeploymentSpec{
				Replicas: &replicas,
				Template: corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{
							{Name: "operator", Image: "nvcr.io/nvidia/ai-dynamo/dynamo-operator:0.3.2"},
						},
					},
				},
			},
			Status: appsv1.DeploymentStatus{AvailableReplicas: 1, ReadyReplicas: 1},
		},
		&appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{Name: "grove-operator", Namespace: "dynamo-system"},
			Status:     appsv1.DeploymentStatus{AvailableReplicas: 1, ReadyReplicas: 1},
		},
	)
	if fd, ok := typed.Discovery().(*fakediscovery.FakeDiscovery); ok {
		fd.Resources = []*metav1.APIResourceList{
			{
				GroupVersion: "nvidia.com/v1beta1",
				APIResources: []metav1.APIResource{
					{Name: "dynamographdeployments", Kind: "DynamoGraphDeployment", Namespaced: true},
				},
			},
		}
	}

	st, err = clientReady.GetDynamoPlatformStatus(ctx, ClusterTarget{ID: "cls-1"})
	if err != nil {
		t.Fatalf("GetDynamoPlatformStatus ready: %v", err)
	}
	if !st.Installed || !st.GroveReady || st.Version != "v0.3.2" {
		t.Fatalf("unexpected ready platform status: %+v", st)
	}
}

func TestKubeClientDynamoCRLifecycleAndWatch(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	client, typed, dyn := newFakeKubeClient()
	ns := "gpuvortex-run-qwen3"
	manifest := `{
		"apiVersion": "nvidia.com/v1beta1",
		"kind": "DynamoGraphDeployment",
		"metadata": {"name": "dynamo", "namespace": "gpuvortex-run-qwen3"},
		"spec": {"backendFramework": "vllm"}
	}`

	// Apply creates namespace and CR.
	if err := client.ApplyManifest(ctx, ClusterTarget{ID: "cls-1"}, ns, manifest); err != nil {
		t.Fatalf("ApplyManifest create: %v", err)
	}
	if _, err := typed.CoreV1().Namespaces().Get(ctx, ns, metav1.GetOptions{}); err != nil {
		t.Fatalf("expected namespace %s created: %v", ns, err)
	}

	// Idempotent update works cleanly.
	if err := client.ApplyManifest(ctx, ClusterTarget{ID: "cls-1"}, ns, manifest); err != nil {
		t.Fatalf("ApplyManifest update: %v", err)
	}

	// Read status.
	st, err := client.GetDynamoDeployment(ctx, ClusterTarget{ID: "cls-1"}, ns, "dynamo")
	if err != nil {
		t.Fatalf("GetDynamoDeployment: %v", err)
	}
	if st.Phase != "provisioning" || st.Ready {
		t.Fatalf("expected initial provisioning status, got %+v", st)
	}

	// Watch status transitions.
	watchCh, err := client.WatchDynamoDeployment(ctx, ClusterTarget{ID: "cls-1"}, ns, "dynamo")
	if err != nil {
		t.Fatalf("WatchDynamoDeployment: %v", err)
	}

	cr, err := dyn.Resource(DynamoGraphDeploymentGVR).Namespace(ns).Get(ctx, "dynamo", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("dynamic get CR: %v", err)
	}
	_ = unstructured.SetNestedField(cr.Object, "Ready", "status", "phase")
	_ = unstructured.SetNestedSlice(cr.Object, []any{
		map[string]any{"type": "Ready", "status": "True", "message": "all workers healthy"},
	}, "status", "conditions")
	if _, err := dyn.Resource(DynamoGraphDeploymentGVR).Namespace(ns).UpdateStatus(ctx, cr, metav1.UpdateOptions{}); err != nil {
		// Fake dynamic client updates status via Update if UpdateStatus isn't enabled; fallback to Update.
		if _, err2 := dyn.Resource(DynamoGraphDeploymentGVR).Namespace(ns).Update(ctx, cr, metav1.UpdateOptions{}); err2 != nil {
			t.Fatalf("update CR status: %v / %v", err, err2)
		}
	}

	var gotReady bool
	deadline := time.After(2 * time.Second)
	for !gotReady {
		select {
		case ev, ok := <-watchCh:
			if !ok {
				t.Fatal("watch channel closed before ready event")
			}
			if ev.Ready && ev.Phase == "ready" {
				gotReady = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for ready status event")
		}
	}

	// Delete CR and namespace.
	if err := client.DeleteDynamoDeployment(ctx, ClusterTarget{ID: "cls-1"}, ns, "dynamo"); err != nil {
		t.Fatalf("DeleteDynamoDeployment: %v", err)
	}
	if err := client.DeleteNamespace(ctx, ClusterTarget{ID: "cls-1"}, ns); err != nil {
		t.Fatalf("DeleteNamespace: %v", err)
	}
}

func TestKubeClientNamespaceIsolationAndPVC(t *testing.T) {
	ctx := context.Background()
	client, typed, _ := newFakeKubeClient()

	// Protected namespaces must never be deleted or targeted for inference manifests.
	for _, badNS := range []string{"gpuvortex-storage", "gpuvortex-system", "kube-system", "default", "other-ns"} {
		if err := client.DeleteNamespace(ctx, ClusterTarget{ID: "cls-1"}, badNS); err == nil {
			t.Fatalf("expected DeleteNamespace(%q) to be rejected", badNS)
		}
		if err := client.ApplyManifest(ctx, ClusterTarget{ID: "cls-1"}, badNS, `{"apiVersion":"nvidia.com/v1beta1","kind":"DynamoGraphDeployment"}`); err == nil {
			t.Fatalf("expected ApplyManifest(%q) to be rejected", badNS)
		}
	}

	// EnsurePVC creates gpuvortex-storage namespace and PVC.
	err := client.EnsurePVC(ctx, ClusterTarget{ID: "cls-1"}, PVCRequest{
		Name:      "weights-cache",
		Namespace: "gpuvortex-storage",
		Capacity:  "250Gi",
		Kind:      "nfs",
	})
	if err != nil {
		t.Fatalf("EnsurePVC: %v", err)
	}
	if _, err := typed.CoreV1().Namespaces().Get(ctx, "gpuvortex-storage", metav1.GetOptions{}); err != nil {
		t.Fatalf("expected gpuvortex-storage namespace created: %v", err)
	}
	pvc, err := typed.CoreV1().PersistentVolumeClaims("gpuvortex-storage").Get(ctx, "weights-cache", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("expected PVC created: %v", err)
	}
	if pvc.Spec.AccessModes[0] != corev1.ReadWriteMany {
		t.Fatalf("expected ReadWriteMany for nfs PVC, got %v", pvc.Spec.AccessModes)
	}
	if qty := pvc.Spec.Resources.Requests[corev1.ResourceStorage]; qty.String() != "250Gi" {
		t.Fatalf("expected 250Gi storage request, got %s", qty.String())
	}

	// Idempotent EnsurePVC.
	if err := client.EnsurePVC(ctx, ClusterTarget{ID: "cls-1"}, PVCRequest{
		Name:      "weights-cache",
		Namespace: "gpuvortex-storage",
		Capacity:  "250Gi",
		Kind:      "nfs",
	}); err != nil {
		t.Fatalf("EnsurePVC idempotent: %v", err)
	}

	// DeletePVC removes PVC without touching gpuvortex-storage namespace.
	if err := client.DeletePVC(ctx, ClusterTarget{ID: "cls-1"}, "gpuvortex-storage", "weights-cache"); err != nil {
		t.Fatalf("DeletePVC: %v", err)
	}
	if _, err := typed.CoreV1().Namespaces().Get(ctx, "gpuvortex-storage", metav1.GetOptions{}); err != nil {
		t.Fatalf("gpuvortex-storage namespace must remain after DeletePVC: %v", err)
	}
}

func TestKubeClientInvalidKubeconfig(t *testing.T) {
	ctx := context.Background()
	client := NewKubeClient("", "gpuvortex-run-", "gpuvortex-storage")
	_, err := client.CheckConnectivity(ctx, "not: [valid: yaml")
	if err == nil || !strings.Contains(err.Error(), "parse inline kubeconfig") {
		t.Fatalf("expected inline kubeconfig parse error, got %v", err)
	}
}

func TestIsForbiddenError(t *testing.T) {
	gr := schema.GroupResource{Resource: "nodes"}
	if IsForbiddenError(nil) {
		t.Fatal("nil error must not be forbidden")
	}
	if !IsForbiddenError(ErrForbidden) {
		t.Fatal("ErrForbidden must be detected")
	}
	if !IsForbiddenError(fmt.Errorf("wrap: %w", apierrors.NewForbidden(gr, "", errors.New("denied")))) {
		t.Fatal("wrapped apierrors.Forbidden must be detected")
	}
	if IsForbiddenError(apierrors.NewUnauthorized("bad token")) {
		t.Fatal("401 Unauthorized must not be treated as 403 Forbidden")
	}
	if IsForbiddenError(errors.New("dial tcp: connection refused")) {
		t.Fatal("connectivity error must not be treated as 403 Forbidden")
	}
}

func TestKubeClientInspectNodesAndTaintClassification(t *testing.T) {
	ctx := context.Background()
	client, _, _ := newFakeKubeClient(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name:   "gpu-1",
				Labels: map[string]string{"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"},
			},
			Spec: corev1.NodeSpec{
				Taints: []corev1.Taint{
					{Key: "nvidia.com/gpu", Value: "present", Effect: corev1.TaintEffectNoSchedule},
					{Key: "rack", Value: "a", Effect: corev1.TaintEffectPreferNoSchedule},
				},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name:   "gpu-2",
				Labels: map[string]string{"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"},
			},
			Spec: corev1.NodeSpec{
				Taints: []corev1.Taint{
					{Key: "nvidia.com/gpu", Value: "present", Effect: corev1.TaintEffectNoSchedule},
				},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-pressured"},
			Spec: corev1.NodeSpec{
				Taints: []corev1.Taint{
					{Key: "node.kubernetes.io/disk-pressure", Effect: corev1.TaintEffectNoSchedule},
				},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Conditions: []corev1.NodeCondition{
					{Type: corev1.NodeReady, Status: corev1.ConditionTrue},
					{Type: corev1.NodeDiskPressure, Status: corev1.ConditionTrue},
				},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-cordoned"},
			Spec:       corev1.NodeSpec{Unschedulable: true},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-noexec"},
			Spec: corev1.NodeSpec{
				Taints: []corev1.Taint{
					{Key: "maintenance", Value: "drain", Effect: corev1.TaintEffectNoExecute},
				},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "cp-cpu"},
			Spec: corev1.NodeSpec{
				Taints: []corev1.Taint{
					{Key: "node-role.kubernetes.io/control-plane", Effect: corev1.TaintEffectNoSchedule},
				},
			},
			Status: corev1.NodeStatus{
				Conditions: []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&nodev1.RuntimeClass{ObjectMeta: metav1.ObjectMeta{Name: "nvidia"}},
	)

	nodes, summary, err := client.InspectNodes(ctx, "")
	if err != nil {
		t.Fatalf("InspectNodes: %v", err)
	}
	if len(nodes) != 6 || summary.TotalNodes != 6 || summary.GPUNodes != 5 || summary.PressuredNodes != 1 || summary.ReadyNodes != 6 || summary.SchedulableNodes != 3 {
		t.Fatalf("unexpected summary: %+v", summary)
	}
	if summary.RuntimeClassStatus != InventoryVerified || len(summary.RuntimeClasses) != 1 || summary.RuntimeClasses[0] != "nvidia" {
		t.Fatalf("unexpected runtime classes: status=%q list=%v", summary.RuntimeClassStatus, summary.RuntimeClasses)
	}
	// Only the static taint common to all healthy schedulable GPU nodes (gpu-1, gpu-2) must be included.
	if len(summary.CommonStaticTaints) != 1 || summary.CommonStaticTaints[0].Key != "nvidia.com/gpu" || summary.CommonStaticTaints[0].Effect != "NoSchedule" {
		t.Fatalf("unexpected CommonStaticTaints: %+v", summary.CommonStaticTaints)
	}

	byName := make(map[string]NodeInfo, len(nodes))
	for _, n := range nodes {
		byName[n.Name] = n
	}
	if byName["gpu-1"].GPUSku != "NVIDIA-H100-80GB-HBM3" || !byName["gpu-1"].Schedulable {
		t.Fatalf("unexpected gpu-1: %+v", byName["gpu-1"])
	}
	if byName["gpu-pressured"].Schedulable || len(byName["gpu-pressured"].PressureConditions) != 1 || byName["gpu-pressured"].PressureConditions[0] != "DiskPressure" {
		t.Fatalf("unexpected gpu-pressured: %+v", byName["gpu-pressured"])
	}
	if len(byName["gpu-pressured"].ConditionTaints) != 1 || len(byName["gpu-pressured"].BlockingTaints) != 1 {
		t.Fatalf("expected condition taint classified as blocking on gpu-pressured: %+v", byName["gpu-pressured"])
	}
	if byName["gpu-cordoned"].Schedulable {
		t.Fatalf("expected gpu-cordoned unschedulable: %+v", byName["gpu-cordoned"])
	}
	if byName["gpu-noexec"].Schedulable || len(byName["gpu-noexec"].BlockingTaints) != 1 || len(byName["gpu-noexec"].StaticTaints) != 0 {
		t.Fatalf("expected NoExecute taint classified as blocking only: %+v", byName["gpu-noexec"])
	}
}

func TestKubeClientControlPlaneTaintOnGPUControlPlaneNode(t *testing.T) {
	ctx := context.Background()
	client, _, _ := newFakeKubeClient(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "single-cp-gpu"},
			Spec: corev1.NodeSpec{
				Taints: []corev1.Taint{
					{Key: "node-role.kubernetes.io/control-plane", Effect: corev1.TaintEffectNoSchedule},
					{Key: "node-role.kubernetes.io/master", Effect: corev1.TaintEffectNoSchedule},
				},
			},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("2")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("2")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
	)
	_, summary, err := client.InspectNodes(ctx, "")
	if err != nil {
		t.Fatalf("InspectNodes: %v", err)
	}
	if len(summary.CommonStaticTaints) != 2 {
		t.Fatalf("expected both control-plane and master taints on healthy single GPU control-plane node, got %+v", summary.CommonStaticTaints)
	}
}

func TestKubeClientNeverAutoToleratesConditionOrNoExecuteTaints(t *testing.T) {
	in := []NodeTaint{
		{Key: "node.kubernetes.io/not-ready", Effect: "NoSchedule"},
		{Key: "node.kubernetes.io/unreachable", Effect: "NoSchedule"},
		{Key: "node.kubernetes.io/memory-pressure", Effect: "NoSchedule"},
		{Key: "node.kubernetes.io/disk-pressure", Effect: "NoSchedule"},
		{Key: "node.kubernetes.io/pid-pressure", Effect: "NoSchedule"},
		{Key: "node.kubernetes.io/network-unavailable", Effect: "NoSchedule"},
		{Key: "node.kubernetes.io/unschedulable", Effect: "NoSchedule"},
		{Key: "node.kubernetes.io/out-of-service", Effect: "NoSchedule"},
		{Key: "node.cloudprovider.kubernetes.io/uninitialized", Effect: "NoSchedule"},
		{Key: "custom.io/drain", Effect: "NoExecute"},
		{Key: "nvidia.com/gpu", Value: "present", Effect: "NoSchedule"},
		{Key: "nvidia.com/gpu", Value: "present", Effect: "NoSchedule"},
		{Key: "tier", Value: "gpu", Effect: "PreferNoSchedule"},
	}
	out := FilterSafeStaticTolerations(in)
	if len(out) != 2 {
		t.Fatalf("expected only 2 safe static taints, got %+v", out)
	}
	if out[0].Key != "nvidia.com/gpu" || out[1].Key != "tier" {
		t.Fatalf("unexpected sorted safe static taints: %+v", out)
	}
}

func TestKubeClientForbiddenDegradationAndUnauthorized(t *testing.T) {
	ctx := context.Background()

	// 403 Forbidden on nodes and runtimeclasses degrades cleanly.
	forbiddenClient, typed, _ := newFakeKubeClient()
	typed.PrependReactor("list", "nodes", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "nodes"}, "", errors.New("forbidden"))
	})
	typed.PrependReactor("list", "runtimeclasses", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Group: "node.k8s.io", Resource: "runtimeclasses"}, "", errors.New("forbidden"))
	})

	health, err := forbiddenClient.CheckConnectivity(ctx, "")
	if err != nil {
		t.Fatalf("expected CheckConnectivity to degrade on 403, got %v", err)
	}
	if !health.Healthy || health.Version != "v1.31.2" {
		t.Fatalf("unexpected degraded health: %+v", health)
	}

	_, _, err = forbiddenClient.InspectNodes(ctx, "")
	if !IsForbiddenError(err) {
		t.Fatalf("expected ErrForbidden from InspectNodes, got %v", err)
	}

	preflight, err := forbiddenClient.CheckPlacementPreflight(ctx, "", PlacementPreflightRequest{
		Replicas:           1,
		TensorParallelSize: 1,
		RequireGPU:         true,
		RuntimeClassName:   "auto",
	})
	if err != nil {
		t.Fatalf("expected CheckPlacementPreflight to degrade on 403, got %v", err)
	}
	if preflight.InventoryLevel != InventoryUnverified || preflight.FitsNow != nil || preflight.AggregateCapacityFits != nil {
		t.Fatalf("unexpected unverified preflight: %+v", preflight)
	}
	if preflight.ResolvedRuntimeClass != "nvidia" {
		t.Fatalf("expected auto runtime class to resolve to nvidia on 403, got %q", preflight.ResolvedRuntimeClass)
	}
	raw, _ := json.Marshal(preflight)
	if !strings.Contains(string(raw), `"fitsNow":null`) || !strings.Contains(string(raw), `"aggregateCapacityFits":null`) {
		t.Fatalf("expected explicit null tri-state fields in JSON, got %s", string(raw))
	}

	// 401 Unauthorized must remain a fatal connectivity error.
	unauthClient, unauthTyped, _ := newFakeKubeClient()
	unauthTyped.PrependReactor("list", "nodes", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewUnauthorized("invalid bearer token")
	})
	if _, err := unauthClient.CheckConnectivity(ctx, ""); err == nil || IsForbiddenError(err) {
		t.Fatalf("expected non-forbidden error on 401 Unauthorized, got %v", err)
	}
}

func TestKubeClientRuntimeClassResolution(t *testing.T) {
	if got, warns := resolveRuntimeClass("auto", []string{"nvidia", "kata"}, InventoryVerified); got != "nvidia" || len(warns) != 0 {
		t.Fatalf("expected nvidia without warning, got %q %v", got, warns)
	}
	if got, warns := resolveRuntimeClass("auto", []string{"kata"}, InventoryVerified); got != "" || len(warns) == 0 {
		t.Fatalf("expected empty with warning when nvidia missing, got %q %v", got, warns)
	}
	if got, warns := resolveRuntimeClass("auto", []string{}, InventoryUnverified); got != "nvidia" || len(warns) == 0 {
		t.Fatalf("expected nvidia fallback with warning on unverified, got %q %v", got, warns)
	}
	if got, warns := resolveRuntimeClass("custom-gpu", []string{"nvidia"}, InventoryVerified); got != "custom-gpu" || len(warns) == 0 {
		t.Fatalf("expected explicit runtimeClass preserved with warning, got %q %v", got, warns)
	}
	if got, warns := resolveRuntimeClass("", []string{"nvidia"}, InventoryVerified); got != "" || len(warns) != 0 {
		t.Fatalf("expected empty runtimeClass omitted cleanly, got %q %v", got, warns)
	}
}

func TestKubeClientPlacementPreflightGating(t *testing.T) {
	ctx := context.Background()

	// All GPU nodes unhealthy / pressured / unschedulable -> FitsNow=false.
	unhealthyClient, _, _ := newFakeKubeClient(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-notready"},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionFalse}},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "gpu-disk"},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("4")},
				Conditions: []corev1.NodeCondition{
					{Type: corev1.NodeReady, Status: corev1.ConditionTrue},
					{Type: corev1.NodeDiskPressure, Status: corev1.ConditionTrue},
				},
			},
		},
	)
	res, err := unhealthyClient.CheckPlacementPreflight(ctx, "", PlacementPreflightRequest{
		Replicas:           1,
		TensorParallelSize: 1,
		RequireGPU:         true,
	})
	if err != nil {
		t.Fatalf("CheckPlacementPreflight unhealthy: %v", err)
	}
	if res.FitsNow == nil || *res.FitsNow || !strings.Contains(res.FitReason, "gpu-notready") || !strings.Contains(res.FitReason, "gpu-disk") {
		t.Fatalf("expected FitsNow=false with per-node reasons, got %+v", res)
	}

	// Fragmented capacity: 2 nodes x 2 GPUs = 4 total, TP=4 x 1 replica -> Aggregate=true, FitsNow=false.
	fragClient, _, _ := newFakeKubeClient(
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "frag-1"},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("2")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("2")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "frag-2"},
			Status: corev1.NodeStatus{
				Capacity:    corev1.ResourceList{nvidiaGPUResource: resource.MustParse("2")},
				Allocatable: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("2")},
				Conditions:  []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			},
		},
	)
	fragRes, err := fragClient.CheckPlacementPreflight(ctx, "", PlacementPreflightRequest{
		Replicas:           1,
		TensorParallelSize: 4,
		RequireGPU:         true,
	})
	if err != nil {
		t.Fatalf("CheckPlacementPreflight fragmented: %v", err)
	}
	if fragRes.AggregateCapacityFits == nil || !*fragRes.AggregateCapacityFits || fragRes.FitsNow == nil || *fragRes.FitsNow {
		t.Fatalf("expected Aggregate=true and FitsNow=false for fragmented TP=4, got %+v", fragRes)
	}

	// Insufficient aggregate capacity: 2 nodes x 2 GPUs = 4 total, need 6 -> Aggregate=false, FitsNow=false.
	shortRes, err := fragClient.CheckPlacementPreflight(ctx, "", PlacementPreflightRequest{
		Replicas:           3,
		TensorParallelSize: 2,
		RequireGPU:         true,
	})
	if err != nil {
		t.Fatalf("CheckPlacementPreflight insufficient: %v", err)
	}
	if shortRes.AggregateCapacityFits == nil || *shortRes.AggregateCapacityFits || shortRes.FitsNow == nil || *shortRes.FitsNow {
		t.Fatalf("expected Aggregate=false and FitsNow=false, got %+v", shortRes)
	}

	// Sufficient capacity: 2 nodes x 2 GPUs, 2 replicas x TP=2 -> Aggregate=true, FitsNow=true.
	okRes, err := fragClient.CheckPlacementPreflight(ctx, "", PlacementPreflightRequest{
		Replicas:           2,
		TensorParallelSize: 2,
		RequireGPU:         true,
	})
	if err != nil {
		t.Fatalf("CheckPlacementPreflight fit: %v", err)
	}
	if okRes.AggregateCapacityFits == nil || !*okRes.AggregateCapacityFits || okRes.FitsNow == nil || !*okRes.FitsNow {
		t.Fatalf("expected Aggregate=true and FitsNow=true, got %+v", okRes)
	}
}

func TestStubClientParity(t *testing.T) {
	ctx := context.Background()
	stub := NewStubClient()

	nodes, summary, err := stub.InspectNodes(ctx, "")
	if err != nil {
		t.Fatalf("stub InspectNodes: %v", err)
	}
	if len(nodes) != 2 || summary.GPUNodes != 2 || summary.SchedulableNodes != 2 || summary.PressuredNodes != 0 || summary.TaintedNodes != 2 {
		t.Fatalf("unexpected stub nodes/summary: nodes=%d summary=%+v", len(nodes), summary)
	}
	if len(summary.CommonStaticTaints) != 1 || summary.CommonStaticTaints[0].Key != "nvidia.com/gpu" {
		t.Fatalf("expected stub common static taint, got %+v", summary.CommonStaticTaints)
	}
	rcs, err := stub.ListRuntimeClasses(ctx, "")
	if err != nil || len(rcs) != 1 || rcs[0] != "nvidia" {
		t.Fatalf("unexpected stub runtime classes: %v %v", rcs, err)
	}

	fitRes, err := stub.CheckPlacementPreflight(ctx, "", PlacementPreflightRequest{
		Replicas:           2,
		TensorParallelSize: 2,
		RequireGPU:         true,
		RuntimeClassName:   "auto",
	})
	if err != nil || fitRes.FitsNow == nil || !*fitRes.FitsNow || fitRes.ResolvedRuntimeClass != "nvidia" {
		t.Fatalf("expected stub preflight fit with nvidia runtimeClass, got %+v err=%v", fitRes, err)
	}

	tooBig, err := stub.CheckPlacementPreflight(ctx, "", PlacementPreflightRequest{
		Replicas:           3,
		TensorParallelSize: 4,
		RequireGPU:         true,
	})
	if err != nil || tooBig.FitsNow == nil || *tooBig.FitsNow {
		t.Fatalf("expected stub preflight reject for 3xTP=4, got %+v err=%v", tooBig, err)
	}

	// PatchDynamoDeployment, GetDynamoDeployment, ListPods, ListEvents, and GetPodLogs parity.
	ns := "gpuvortex-run-stub-ops"
	initial := `{
		"apiVersion": "nvidia.com/v1beta1",
		"kind": "DynamoGraphDeployment",
		"metadata": {"name": "dynamo", "namespace": "` + ns + `"},
		"spec": {
			"backendFramework": "vllm",
			"components": [
				{"name": "Frontend", "type": "frontend", "replicas": 1},
				{"name": "prefill", "type": "prefill", "replicas": 1},
				{"name": "decode", "type": "decode", "replicas": 2}
			]
		}
	}`
	if err := stub.ApplyManifest(ctx, ClusterTarget{}, ns, initial); err != nil {
		t.Fatalf("stub ApplyManifest: %v", err)
	}
	patched, err := stub.PatchDynamoDeployment(ctx, "", ns, "dynamo", []byte(initial))
	if err != nil || !strings.Contains(patched, `"type": "decode"`) {
		t.Fatalf("stub PatchDynamoDeployment: %v\n%s", err, patched)
	}
	st, err := stub.GetDynamoDeployment(ctx, ClusterTarget{}, ns, "dynamo")
	if err != nil || st.Manifest == "" || !strings.Contains(st.Manifest, `"replicas": 2`) {
		t.Fatalf("stub GetDynamoDeployment manifest missing: err=%v st=%+v", err, st)
	}
	pods, err := stub.ListPods(ctx, "", ns)
	if err != nil || len(pods) != 3 {
		t.Fatalf("expected 3 disaggregated stub pods, got %d err=%v", len(pods), err)
	}
	events, err := stub.ListEvents(ctx, "", ns)
	if err != nil || len(events) < 2 {
		t.Fatalf("expected stub events, got %+v err=%v", events, err)
	}
	foundWarning := false
	for _, ev := range events {
		if ev.Type == "Warning" {
			foundWarning = true
			if strings.Contains(ev.Message, "stubpass") || !strings.Contains(ev.Message, "[REDACTED]") {
				t.Fatalf("expected stub warning event message redacted, got %q", ev.Message)
			}
		}
	}
	if !foundWarning {
		t.Fatalf("expected Warning event in stub events: %+v", events)
	}
	logs, err := stub.GetPodLogs(ctx, "", ns, "dynamo-decode-0", "main", 200, 999999)
	if err != nil {
		t.Fatalf("stub GetPodLogs: %v", err)
	}
	if !logs.UntrustedText || logs.Bytes > int(MaxPodLogBytes) || !strings.Contains(logs.Content, "[REDACTED_HF_TOKEN]") || !strings.Contains(logs.Content, "Bearer [REDACTED]") || strings.Contains(logs.Content, "hf_stubexample") {
		t.Fatalf("unexpected stub logs: %+v", logs)
	}
	tailLogs, err := stub.GetPodLogs(ctx, "", ns, "dynamo-decode-0", "main", 2, 1024)
	if err != nil {
		t.Fatalf("stub GetPodLogs tail=2: %v", err)
	}
	if gotLines := len(strings.Split(strings.TrimSuffix(tailLogs.Content, "\n"), "\n")); gotLines != 2 {
		t.Fatalf("expected 2 tailed lines, got %d: %q", gotLines, tailLogs.Content)
	}
}

func TestKubeClientPatchDynamoDeployment(t *testing.T) {
	ctx := context.Background()
	ns := "gpuvortex-run-patch"
	client, _, dyn := newFakeKubeClient()

	initial := `{
		"apiVersion": "nvidia.com/v1beta1",
		"kind": "DynamoGraphDeployment",
		"metadata": {"name": "dynamo", "namespace": "` + ns + `"},
		"spec": {
			"backendFramework": "vllm",
			"components": [{"name": "worker", "type": "worker", "replicas": 1}]
		}
	}`
	if err := client.ApplyManifest(ctx, ClusterTarget{ID: "cls-1"}, ns, initial); err != nil {
		t.Fatalf("ApplyManifest: %v", err)
	}

	updated := `{
		"apiVersion": "nvidia.com/v1beta1",
		"kind": "DynamoGraphDeployment",
		"metadata": {"name": "dynamo", "namespace": "` + ns + `"},
		"spec": {
			"backendFramework": "vllm",
			"components": [{"name": "worker", "type": "worker", "replicas": 3}]
		}
	}`
	got, err := client.PatchDynamoDeployment(ctx, "", ns, "dynamo", []byte(updated))
	if err != nil {
		t.Fatalf("PatchDynamoDeployment: %v", err)
	}
	if !strings.Contains(got, `"replicas": 3`) {
		t.Fatalf("expected patched manifest to contain replicas=3, got:\n%s", got)
	}

	// Protected namespace rejected.
	if _, err := client.PatchDynamoDeployment(ctx, "", "kube-system", "dynamo", []byte(updated)); err == nil {
		t.Fatal("expected PatchDynamoDeployment to reject kube-system")
	}

	// 403 Forbidden mapped to ErrForbidden.
	dyn.PrependReactor("patch", "dynamographdeployments", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Group: "nvidia.com", Resource: "dynamographdeployments"}, "dynamo", errors.New("denied"))
	})
	if _, err := client.PatchDynamoDeployment(ctx, "", ns, "dynamo", []byte(updated)); !IsForbiddenError(err) {
		t.Fatalf("expected ErrForbidden on patch 403, got %v", err)
	}
}

func TestKubeClientListPodsAndEvents(t *testing.T) {
	ctx := context.Background()
	ns := "gpuvortex-run-diag"
	now := time.Now().UTC().Truncate(time.Second)

	client, typed, _ := newFakeKubeClient(
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:              "dynamo-decode-0",
				Namespace:         ns,
				CreationTimestamp: metav1.NewTime(now.Add(-5 * time.Minute)),
				Labels:            map[string]string{"nvidia.com/dynamo-component-type": "decode"},
			},
			Spec: corev1.PodSpec{NodeName: "gpu-node-0"},
			Status: corev1.PodStatus{
				Phase: corev1.PodRunning,
				Conditions: []corev1.PodCondition{
					{Type: corev1.PodReady, Status: corev1.ConditionFalse, Reason: "ContainersNotReady", Message: "token=secret123"},
				},
				ContainerStatuses: []corev1.ContainerStatus{
					{
						Name:         "main",
						Ready:        false,
						RestartCount: 3,
						State: corev1.ContainerState{
							Waiting: &corev1.ContainerStateWaiting{
								Reason:  "CrashLoopBackOff",
								Message: "back-off Bearer secret-bearer-value",
							},
						},
						LastTerminationState: corev1.ContainerState{
							Terminated: &corev1.ContainerStateTerminated{
								Reason:   "OOMKilled",
								ExitCode: 137,
							},
						},
					},
				},
			},
		},
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:              "dynamo-prefill-pending",
				Namespace:         ns,
				CreationTimestamp: metav1.NewTime(now.Add(-2 * time.Minute)),
			},
			Status: corev1.PodStatus{
				Phase: corev1.PodPending,
				Conditions: []corev1.PodCondition{
					{Type: corev1.PodScheduled, Status: corev1.ConditionFalse, Reason: "Unschedulable", Message: "0/2 nodes available: insufficient nvidia.com/gpu"},
				},
			},
		},
		&corev1.Event{
			ObjectMeta:     metav1.ObjectMeta{Name: "ev-normal", Namespace: ns},
			Type:           "Normal",
			Reason:         "Scheduled",
			Message:        "Successfully assigned",
			InvolvedObject: corev1.ObjectReference{Kind: "Pod", Name: "dynamo-decode-0"},
			Count:          1,
			FirstTimestamp: metav1.NewTime(now.Add(-5 * time.Minute)),
			LastTimestamp:  metav1.NewTime(now.Add(-5 * time.Minute)),
		},
		&corev1.Event{
			ObjectMeta:     metav1.ObjectMeta{Name: "ev-warn", Namespace: ns},
			Type:           "Warning",
			Reason:         "FailedMount",
			Message:        "MountVolume failed pulling https://user:pass123@storage.internal/weights hf_secretvalue12345",
			InvolvedObject: corev1.ObjectReference{Kind: "Pod", Name: "dynamo-decode-0"},
			Count:          4,
			FirstTimestamp: metav1.NewTime(now.Add(-3 * time.Minute)),
			LastTimestamp:  metav1.NewTime(now.Add(-1 * time.Minute)),
		},
	)

	pods, err := client.ListPods(ctx, "", ns)
	if err != nil {
		t.Fatalf("ListPods: %v", err)
	}
	if len(pods) != 2 {
		t.Fatalf("expected 2 pods, got %d", len(pods))
	}
	decodePod := pods[0]
	if decodePod.Role != "decode" || decodePod.Ready || decodePod.RestartCount != 3 || decodePod.Containers[0].Reason != "CrashLoopBackOff" {
		t.Fatalf("unexpected decode pod diagnostic: %+v", decodePod)
	}
	if !strings.Contains(decodePod.Containers[0].Message, "OOMKilled") || strings.Contains(decodePod.Containers[0].Message, "secret-bearer-value") {
		t.Fatalf("expected OOMKilled preserved and Bearer redacted in container message: %q", decodePod.Containers[0].Message)
	}
	if strings.Contains(decodePod.Conditions[0].Message, "secret123") || !strings.Contains(decodePod.Conditions[0].Message, "[REDACTED]") {
		t.Fatalf("expected pod condition message redacted: %q", decodePod.Conditions[0].Message)
	}
	if pods[1].Role != "prefill" || pods[1].Phase != "Pending" {
		t.Fatalf("expected inferred prefill role on pending pod, got %+v", pods[1])
	}

	events, err := client.ListEvents(ctx, "", ns)
	if err != nil {
		t.Fatalf("ListEvents: %v", err)
	}
	if len(events) != 2 || events[0].Reason != "FailedMount" || events[0].Count != 4 {
		t.Fatalf("expected FailedMount sorted newest first, got %+v", events)
	}
	if strings.Contains(events[0].Message, "pass123") || strings.Contains(events[0].Message, "hf_secretvalue12345") || !strings.Contains(events[0].Message, "[REDACTED_HF_TOKEN]") {
		t.Fatalf("expected event message redacted, got %q", events[0].Message)
	}

	// 403 Forbidden propagation.
	typed.PrependReactor("list", "pods", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "pods"}, "", errors.New("denied"))
	})
	typed.PrependReactor("list", "events", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "events"}, "", errors.New("denied"))
	})
	if _, err := client.ListPods(ctx, "", ns); !IsForbiddenError(err) {
		t.Fatalf("expected ErrForbidden from ListPods, got %v", err)
	}
	if _, err := client.ListEvents(ctx, "", ns); !IsForbiddenError(err) {
		t.Fatalf("expected ErrForbidden from ListEvents, got %v", err)
	}
}

func TestKubeClientGetPodLogsStreamingCapAndErrors(t *testing.T) {
	ctx := context.Background()
	ns := "gpuvortex-run-logs"
	var gotQuery string
	var mode string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotQuery = r.URL.RawQuery
		switch mode {
		case "forbidden":
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusForbidden)
			_, _ = w.Write([]byte(`{"kind":"Status","apiVersion":"v1","status":"Failure","message":"pods \"dynamo-worker-0\" is forbidden","reason":"Forbidden","code":403}`))
		case "oversized":
			w.Header().Set("Content-Type", "text/plain")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(strings.Repeat("x", 70000)))
		default:
			w.Header().Set("Content-Type", "text/plain")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("line1 HF_TOKEN=hf_realtesttoken12345\nline2 Authorization: Bearer supersecret99\nline3 https://u:p@registry.local/m api_key=abc123\n"))
		}
	}))
	defer srv.Close()

	cs, err := kubernetes.NewForConfig(&rest.Config{Host: srv.URL})
	if err != nil {
		t.Fatalf("NewForConfig: %v", err)
	}
	client := NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (ClientBundle, error) {
		return ClientBundle{Typed: cs}, nil
	})

	// 1. Redaction and query param forwarding/clamping.
	mode = "normal"
	res, err := client.GetPodLogs(ctx, "", ns, "dynamo-worker-0", "main", 5000, 999999)
	if err != nil {
		t.Fatalf("GetPodLogs normal: %v", err)
	}
	if !strings.Contains(gotQuery, "container=main") || !strings.Contains(gotQuery, "tailLines=2000") || !strings.Contains(gotQuery, "limitBytes=65536") {
		t.Fatalf("unexpected clamped log query params: %s", gotQuery)
	}
	if !res.UntrustedText || res.Truncated {
		t.Fatalf("unexpected metadata: %+v", res)
	}
	for _, secret := range []string{"hf_realtesttoken12345", "supersecret99", "u:p@", "abc123"} {
		if strings.Contains(res.Content, secret) {
			t.Fatalf("GetPodLogs leaked %q in %q", secret, res.Content)
		}
	}
	if !strings.Contains(res.Content, "[REDACTED_HF_TOKEN]") || !strings.Contains(res.Content, "Bearer [REDACTED]") {
		t.Fatalf("expected redaction markers in log output: %q", res.Content)
	}

	// 2. Hard 64 KiB cap sets Truncated=true.
	mode = "oversized"
	big, err := client.GetPodLogs(ctx, "", ns, "dynamo-worker-0", "main", 200, 65536)
	if err != nil {
		t.Fatalf("GetPodLogs oversized: %v", err)
	}
	if big.Bytes != int(MaxPodLogBytes) || !big.Truncated || !big.UntrustedText {
		t.Fatalf("expected truncated 65536-byte response, got bytes=%d truncated=%v untrusted=%v", big.Bytes, big.Truncated, big.UntrustedText)
	}

	// 3. 403 Forbidden mapped to ErrForbidden.
	mode = "forbidden"
	if _, err := client.GetPodLogs(ctx, "", ns, "dynamo-worker-0", "main", 200, 65536); !IsForbiddenError(err) {
		t.Fatalf("expected ErrForbidden on log 403, got %v", err)
	}
}

func TestEvaluatePlacementPreflightHeterogeneousRoleDemands(t *testing.T) {
	demands := []RolePlacementDemand{
		{Role: "prefill", Replicas: 2, GPUsPerReplica: 2},
		{Role: "decode", Replicas: 1, GPUsPerReplica: 4},
	}

	makeNode := func(name string, gpus int) NodeInfo {
		return NodeInfo{
			Name:            name,
			Ready:           true,
			Schedulable:     true,
			GPUCount:        gpus,
			AllocatableGPUs: gpus,
		}
	}

	// Fits on [4, 4]: decode (4) takes node 0, prefill (2+2) takes node 1.
	nodesFit := []NodeInfo{makeNode("n0", 4), makeNode("n1", 4)}
	resFit := evaluatePlacementPreflight(nodesFit, summarizeNodes(nodesFit, []string{"nvidia"}, InventoryVerified, nil), PlacementPreflightRequest{
		RequireGPU:  true,
		RoleDemands: demands,
	})
	if resFit.FitsNow == nil || !*resFit.FitsNow || resFit.AggregateCapacityFits == nil || !*resFit.AggregateCapacityFits {
		t.Fatalf("expected heterogeneous P/D to fit on [4,4], got %+v", resFit)
	}

	// Fragmentation on [2, 2, 2, 2]: total=8 matches demand=8, but 4-GPU decode pod cannot fit.
	nodesFrag := []NodeInfo{makeNode("n0", 2), makeNode("n1", 2), makeNode("n2", 2), makeNode("n3", 2)}
	resFrag := evaluatePlacementPreflight(nodesFrag, summarizeNodes(nodesFrag, []string{"nvidia"}, InventoryVerified, nil), PlacementPreflightRequest{
		RequireGPU:  true,
		RoleDemands: demands,
	})
	if resFrag.FitsNow == nil || *resFrag.FitsNow || resFrag.AggregateCapacityFits == nil || !*resFrag.AggregateCapacityFits {
		t.Fatalf("expected fragmentation failure on [2,2,2,2], got %+v", resFrag)
	}

	// Insufficient aggregate capacity on [4].
	nodesSmall := []NodeInfo{makeNode("n0", 4)}
	resSmall := evaluatePlacementPreflight(nodesSmall, summarizeNodes(nodesSmall, []string{"nvidia"}, InventoryVerified, nil), PlacementPreflightRequest{
		RequireGPU:  true,
		RoleDemands: demands,
	})
	if resSmall.FitsNow == nil || *resSmall.FitsNow || resSmall.AggregateCapacityFits == nil || *resSmall.AggregateCapacityFits {
		t.Fatalf("expected aggregate capacity failure on [4], got %+v", resSmall)
	}
}

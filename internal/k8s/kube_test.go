// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package k8s

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/redact"
	appsv1 "k8s.io/api/apps/v1"
	batchv1 "k8s.io/api/batch/v1"
	coordinationv1 "k8s.io/api/coordination/v1"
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
		ResourceClaimV1GVR:       "ResourceClaimList",
		ResourceClaimV1Beta1GVR:  "ResourceClaimList",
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

func TestKubeClientModelCacheJobLifecycleAndSafety(t *testing.T) {
	ctx := context.Background()
	client, typed, _ := newFakeKubeClient()

	// Reject non-storage namespace and unsafe subpaths.
	if _, err := client.RunModelCacheJob(ctx, "", ModelCacheJobRequest{
		JobName:       "bad-ns",
		Namespace:     "default",
		Operation:     "download",
		VolumeName:    "weights",
		VolumeKind:    "pvc",
		RepoID:        "Qwen/Qwen3-8B",
		Revision:      "main",
		TargetSubpath: "models/Qwen--Qwen3-8B/main",
	}); err == nil {
		t.Fatal("expected RunModelCacheJob to reject non-storage namespace")
	}
	for _, bad := range []string{"", "/abs", "models/../escape", "models\\bad", "models/bad;id"} {
		if _, err := client.RunModelCacheJob(ctx, "", ModelCacheJobRequest{
			JobName:       "bad-path",
			Namespace:     "gpuvortex-storage",
			Operation:     "download",
			VolumeName:    "weights",
			VolumeKind:    "pvc",
			RepoID:        "Qwen/Qwen3-8B",
			Revision:      "main",
			TargetSubpath: bad,
		}); err == nil {
			t.Fatalf("expected RunModelCacheJob to reject unsafe subpath %q", bad)
		}
	}

	// Download Job on PVC applies ONLY safe static tolerations and optional gpuvortex-hf-token secretKeyRef.
	dlStatus, err := client.RunModelCacheJob(ctx, "", ModelCacheJobRequest{
		JobName:       "gv-cache-dl-1",
		Namespace:     "gpuvortex-storage",
		Operation:     "download",
		VolumeName:    "weights-pvc",
		VolumeKind:    "pvc",
		RepoID:        "Qwen/Qwen3-8B",
		Revision:      "main",
		TargetSubpath: "models/Qwen--Qwen3-8B/main",
		StaticTolerations: []NodeTaint{
			{Key: "nvidia.com/gpu", Value: "present", Effect: "NoSchedule"},
			{Key: "node.kubernetes.io/disk-pressure", Effect: "NoSchedule"},
			{Key: "maintenance", Value: "drain", Effect: "NoExecute"},
		},
	})
	if err != nil {
		t.Fatalf("RunModelCacheJob download pvc: %v", err)
	}
	if dlStatus.Phase != "pending" {
		t.Fatalf("expected pending initial status, got %+v", dlStatus)
	}
	job, err := typed.BatchV1().Jobs("gpuvortex-storage").Get(ctx, "gv-cache-dl-1", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get created download job: %v", err)
	}
	if len(job.Spec.Template.Spec.Tolerations) != 1 || job.Spec.Template.Spec.Tolerations[0].Key != "nvidia.com/gpu" {
		t.Fatalf("expected only safe static toleration, got %+v", job.Spec.Template.Spec.Tolerations)
	}
	if job.Spec.Template.Spec.Volumes[0].PersistentVolumeClaim == nil || job.Spec.Template.Spec.Volumes[0].PersistentVolumeClaim.ClaimName != "weights-pvc" {
		t.Fatalf("expected PVC volume mount, got %+v", job.Spec.Template.Spec.Volumes)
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
		t.Fatalf("expected optional gpuvortex-hf-token secretKeyRef env var, got %+v", job.Spec.Template.Spec.Containers[0].Env)
	}

	// Download Job on local-disk uses hostPath.
	if _, err := client.RunModelCacheJob(ctx, "", ModelCacheJobRequest{
		JobName:       "gv-cache-dl-local",
		Namespace:     "gpuvortex-storage",
		Operation:     "download",
		VolumeName:    "nvme-local",
		VolumeKind:    "local-disk",
		VolumePath:    "/mnt/nvme-cache",
		RepoID:        "Qwen/Qwen3-8B",
		Revision:      "main",
		TargetSubpath: "models/Qwen--Qwen3-8B/main",
	}); err != nil {
		t.Fatalf("RunModelCacheJob download local-disk: %v", err)
	}
	localJob, err := typed.BatchV1().Jobs("gpuvortex-storage").Get(ctx, "gv-cache-dl-local", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get local download job: %v", err)
	}
	if localJob.Spec.Template.Spec.Volumes[0].HostPath == nil || localJob.Spec.Template.Spec.Volumes[0].HostPath.Path != "/mnt/nvme-cache" {
		t.Fatalf("expected local-disk hostPath /mnt/nvme-cache, got %+v", localJob.Spec.Template.Spec.Volumes)
	}

	// Delete Job checks realpath + symlink refusal and does NOT mount HF_TOKEN secret.
	if _, err := client.RunModelCacheJob(ctx, "", ModelCacheJobRequest{
		JobName:       "gv-cache-rm-1",
		Namespace:     "gpuvortex-storage",
		Operation:     "delete",
		VolumeName:    "weights-pvc",
		VolumeKind:    "pvc",
		RepoID:        "Qwen/Qwen3-8B",
		Revision:      "main",
		TargetSubpath: "models/Qwen--Qwen3-8B/main",
	}); err != nil {
		t.Fatalf("RunModelCacheJob delete: %v", err)
	}
	rmJob, err := typed.BatchV1().Jobs("gpuvortex-storage").Get(ctx, "gv-cache-rm-1", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get delete job: %v", err)
	}
	cmd := strings.Join(rmJob.Spec.Template.Spec.Containers[0].Command, "\n")
	if !strings.Contains(cmd, "realpath") || !strings.Contains(cmd, "-L") {
		t.Fatalf("expected delete job script to guard against symlinks and path escape:\n%s", cmd)
	}
	for _, env := range rmJob.Spec.Template.Spec.Containers[0].Env {
		if env.Name == "HF_TOKEN" {
			t.Fatal("delete job must not mount HF_TOKEN secret")
		}
	}

	// Status transitions: running -> succeeded -> not_found.
	job.Status.Active = 1
	_, _ = typed.BatchV1().Jobs("gpuvortex-storage").UpdateStatus(ctx, job, metav1.UpdateOptions{})
	if st, err := client.GetJobStatus(ctx, "", "gpuvortex-storage", "gv-cache-dl-1"); err != nil || st.Phase != "running" {
		t.Fatalf("expected running job status, got %+v err=%v", st, err)
	}
	job.Status.Active = 0
	job.Status.Succeeded = 1
	if job.Annotations == nil {
		job.Annotations = map[string]string{}
	}
	job.Annotations[annotationSizeBytes] = "123456"
	_, _ = typed.BatchV1().Jobs("gpuvortex-storage").Update(ctx, job, metav1.UpdateOptions{})
	if st, err := client.GetJobStatus(ctx, "", "gpuvortex-storage", "gv-cache-dl-1"); err != nil || st.Phase != "succeeded" || st.SizeBytes != 123456 {
		t.Fatalf("expected succeeded job status with sizeBytes=123456, got %+v err=%v", st, err)
	}
	if st, err := client.GetJobStatus(ctx, "", "gpuvortex-storage", "missing-job"); err != nil || st.Phase != "not_found" {
		t.Fatalf("expected not_found for missing job, got %+v err=%v", st, err)
	}

	// DeleteJob uses background propagation and treats 404 as nil.
	var sawBackground bool
	typed.PrependReactor("delete", "jobs", func(action k8stesting.Action) (bool, runtime.Object, error) {
		if delAction, ok := action.(k8stesting.DeleteAction); ok {
			opts := delAction.GetDeleteOptions()
			if opts.PropagationPolicy != nil && *opts.PropagationPolicy == metav1.DeletePropagationBackground {
				sawBackground = true
			}
		}
		return false, nil, nil
	})
	if err := client.DeleteJob(ctx, "", "gpuvortex-storage", "gv-cache-dl-1"); err != nil {
		t.Fatalf("DeleteJob: %v", err)
	}
	if !sawBackground {
		t.Fatal("expected DeleteJob to use DeletePropagationBackground")
	}
	if err := client.DeleteJob(ctx, "", "gpuvortex-storage", "gv-cache-dl-1"); err != nil {
		t.Fatalf("expected DeleteJob 404 treated as success, got %v", err)
	}
}

func TestKubeClientGetJobStatusFailedLogsRedactedAndCapped(t *testing.T) {
	ctx := context.Background()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/apis/batch/v1/namespaces/gpuvortex-storage/jobs/fail-job":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(&batchv1.Job{
				ObjectMeta: metav1.ObjectMeta{Name: "fail-job", Namespace: "gpuvortex-storage"},
				Status: batchv1.JobStatus{
					Failed: 1,
					Conditions: []batchv1.JobCondition{
						{Type: batchv1.JobFailed, Status: corev1.ConditionTrue, Message: "BackoffLimitExceeded HF_TOKEN=hf_jobcondsecret999"},
					},
				},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/api/v1/namespaces/gpuvortex-storage/pods":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(&corev1.PodList{
				Items: []corev1.Pod{
					{
						ObjectMeta: metav1.ObjectMeta{
							Name:      "fail-job-pod",
							Namespace: "gpuvortex-storage",
							Labels:    map[string]string{"job-name": "fail-job"},
						},
						Spec: corev1.PodSpec{NodeName: "gpu-node-9"},
						Status: corev1.PodStatus{
							ContainerStatuses: []corev1.ContainerStatus{
								{
									Name: "model-cache",
									State: corev1.ContainerState{
										Terminated: &corev1.ContainerStateTerminated{
											Reason:   "Error",
											ExitCode: 1,
											Message:  "Authorization: Bearer pod-msg-secret-123",
										},
									},
								},
							},
						},
					},
				},
			})
		case r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/pods/fail-job-pod/log"):
			w.Header().Set("Content-Type", "text/plain")
			_, _ = w.Write([]byte("download failed HF_TOKEN=hf_realfailedtoken1234 Authorization: Bearer supersecretbearer99 https://u:pass99@hf.local/repo\n" + strings.Repeat("a", 70000)))
		default:
			http.NotFound(w, r)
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

	st, err := client.GetJobStatus(ctx, "", "gpuvortex-storage", "fail-job")
	if err != nil {
		t.Fatalf("GetJobStatus failed job: %v", err)
	}
	if st.Phase != "failed" || st.NodeName != "gpu-node-9" {
		t.Fatalf("unexpected failed job status: %+v", st)
	}
	if len(st.FailureDetail) > int(MaxPodLogBytes) {
		t.Fatalf("expected FailureDetail capped at %d bytes, got %d", MaxPodLogBytes, len(st.FailureDetail))
	}
	for _, secret := range []string{"hf_jobcondsecret999", "pod-msg-secret-123", "hf_realfailedtoken1234", "supersecretbearer99", "u:pass99@"} {
		if strings.Contains(st.FailureDetail, secret) {
			t.Fatalf("FailureDetail leaked secret %q", secret)
		}
	}
	if !strings.Contains(st.FailureDetail, "[REDACTED_HF_TOKEN]") || !strings.Contains(st.FailureDetail, "Bearer [REDACTED]") {
		t.Fatalf("expected redaction markers in FailureDetail: %.300q", st.FailureDetail)
	}
}

func TestKubeClientScanStorageVolumeAnd403Fallback(t *testing.T) {
	ctx := context.Background()
	now := time.Now().UTC()
	client, typed, _ := newFakeKubeClient(
		&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-b"}},
		&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-a"}},
		&corev1.PersistentVolumeClaim{ObjectMeta: metav1.ObjectMeta{Name: "shared-nfs", Namespace: "gpuvortex-storage"}},
		&batchv1.Job{
			ObjectMeta: metav1.ObjectMeta{
				Name:              "dl-qwen",
				Namespace:         "gpuvortex-storage",
				CreationTimestamp: metav1.NewTime(now.Add(-5 * time.Minute)),
				Labels: map[string]string{
					labelDomain:    storageDomainLabelValue,
					labelOperation: "download",
					labelVolume:    "shared-nfs",
				},
				Annotations: map[string]string{
					annotationVolumeName:    "shared-nfs",
					annotationRepoID:        "Qwen/Qwen3-8B",
					annotationRevision:      "main",
					annotationTargetSubpath: "models/Qwen--Qwen3-8B/main",
					annotationSizeBytes:     "8192",
				},
			},
			Status: batchv1.JobStatus{Succeeded: 1},
		},
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "dl-qwen-pod",
				Namespace: "gpuvortex-storage",
				Labels: map[string]string{
					labelDomain: storageDomainLabelValue,
					"job-name":  "dl-qwen",
				},
			},
			Spec: corev1.PodSpec{NodeName: "node-a"},
		},
		&batchv1.Job{
			ObjectMeta: metav1.ObjectMeta{
				Name:              "dl-old",
				Namespace:         "gpuvortex-storage",
				CreationTimestamp: metav1.NewTime(now.Add(-4 * time.Minute)),
				Labels: map[string]string{
					labelDomain:    storageDomainLabelValue,
					labelOperation: "download",
					labelVolume:    "shared-nfs",
				},
				Annotations: map[string]string{
					annotationVolumeName:    "shared-nfs",
					annotationRepoID:        "org/old",
					annotationRevision:      "main",
					annotationTargetSubpath: "models/org--old/main",
				},
			},
			Status: batchv1.JobStatus{Succeeded: 1},
		},
		&batchv1.Job{
			ObjectMeta: metav1.ObjectMeta{
				Name:              "rm-old",
				Namespace:         "gpuvortex-storage",
				CreationTimestamp: metav1.NewTime(now.Add(-2 * time.Minute)),
				Labels: map[string]string{
					labelDomain:    storageDomainLabelValue,
					labelOperation: "delete",
					labelVolume:    "shared-nfs",
				},
				Annotations: map[string]string{
					annotationVolumeName:    "shared-nfs",
					annotationRepoID:        "org/old",
					annotationRevision:      "main",
					annotationTargetSubpath: "models/org--old/main",
				},
			},
			Status: batchv1.JobStatus{Succeeded: 1},
		},
	)

	artifacts, nodes, err := client.ScanStorageVolume(ctx, "", "gpuvortex-storage", "shared-nfs", "nfs", "/mnt/nfs")
	if err != nil {
		t.Fatalf("ScanStorageVolume: %v", err)
	}
	if len(nodes) != 2 || nodes[0] != "node-a" || nodes[1] != "node-b" {
		t.Fatalf("expected sorted scanned nodes [node-a node-b], got %v", nodes)
	}
	if len(artifacts) != 2 {
		t.Fatalf("expected 2 artifacts tracked, got %+v", artifacts)
	}
	if !artifacts[0].Present || artifacts[0].SizeBytes != 8192 || len(artifacts[0].Nodes) != 1 || artifacts[0].Nodes[0] != "node-a" {
		t.Fatalf("unexpected present artifact: %+v", artifacts[0])
	}
	if artifacts[1].Present {
		t.Fatalf("expected deleted artifact Present=false, got %+v", artifacts[1])
	}

	// Graceful 403 degradation when listing nodes/jobs is forbidden.
	typed.PrependReactor("list", "nodes", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "nodes"}, "", errors.New("denied"))
	})
	typed.PrependReactor("list", "jobs", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Group: "batch", Resource: "jobs"}, "", errors.New("denied"))
	})
	degradedArtifacts, degradedNodes, err := client.ScanStorageVolume(ctx, "", "gpuvortex-storage", "shared-nfs", "nfs", "/mnt/nfs")
	if err != nil {
		t.Fatalf("expected graceful 403 fallback on ScanStorageVolume, got %v", err)
	}
	if len(degradedArtifacts) != 0 || len(degradedNodes) != 0 {
		t.Fatalf("expected empty fallback results on 403, got artifacts=%+v nodes=%v", degradedArtifacts, degradedNodes)
	}
}

func TestStubClientModelCacheJobParity(t *testing.T) {
	ctx := context.Background()
	stub := NewStubClient()

	// Default fast completion populates artifact for ScanStorageVolume.
	st, err := stub.RunModelCacheJob(ctx, "", ModelCacheJobRequest{
		JobName:       "dl-1",
		Namespace:     "gpuvortex-storage",
		Operation:     "download",
		VolumeName:    "vol-1",
		VolumeKind:    "nfs",
		RepoID:        "Qwen/Qwen3-8B",
		Revision:      "main",
		TargetSubpath: "models/Qwen--Qwen3-8B/main",
	})
	if err != nil || st.Phase != "succeeded" || st.SizeBytes <= 0 {
		t.Fatalf("unexpected default stub download status: %+v err=%v", st, err)
	}
	artifacts, nodes, err := stub.ScanStorageVolume(ctx, "", "gpuvortex-storage", "vol-1", "nfs", "/mnt/nfs")
	if err != nil || len(artifacts) != 1 || !artifacts[0].Present || len(nodes) != 2 {
		t.Fatalf("unexpected stub scan output: artifacts=%+v nodes=%v err=%v", artifacts, nodes, err)
	}

	// Controllable failed state redacts raw secrets.
	stub.SetJobStatus("gpuvortex-storage", "dl-fail", JobStatus{
		Phase:         "failed",
		Failed:        1,
		FailureDetail: "err HF_TOKEN=hf_stubrawtoken123456 Bearer rawbearer99",
	})
	gotFail, err := stub.GetJobStatus(ctx, "", "gpuvortex-storage", "dl-fail")
	if err != nil || gotFail.Phase != "failed" {
		t.Fatalf("unexpected failed stub status: %+v err=%v", gotFail, err)
	}
	if strings.Contains(gotFail.FailureDetail, "hf_stubrawtoken123456") || strings.Contains(gotFail.FailureDetail, "rawbearer99") || !strings.Contains(gotFail.FailureDetail, "[REDACTED_HF_TOKEN]") {
		t.Fatalf("expected redacted stub failureDetail, got %q", gotFail.FailureDetail)
	}

	// Delete removes artifact and job.
	if err := stub.DeleteJob(ctx, "", "gpuvortex-storage", "dl-fail"); err != nil {
		t.Fatalf("stub DeleteJob: %v", err)
	}
	if missing, err := stub.GetJobStatus(ctx, "", "gpuvortex-storage", "dl-fail"); err != nil || missing.Phase != "not_found" {
		t.Fatalf("expected not_found after DeleteJob, got %+v err=%v", missing, err)
	}
	if _, err := stub.RunModelCacheJob(ctx, "", ModelCacheJobRequest{
		JobName:       "rm-1",
		Namespace:     "gpuvortex-storage",
		Operation:     "delete",
		VolumeName:    "vol-1",
		VolumeKind:    "nfs",
		RepoID:        "Qwen/Qwen3-8B",
		Revision:      "main",
		TargetSubpath: "models/Qwen--Qwen3-8B/main",
	}); err != nil {
		t.Fatalf("stub delete job: %v", err)
	}
	afterDel, _, err := stub.ScanStorageVolume(ctx, "", "gpuvortex-storage", "vol-1", "nfs", "/mnt/nfs")
	if err != nil || len(afterDel) != 0 {
		t.Fatalf("expected 0 artifacts after delete job, got %+v err=%v", afterDel, err)
	}
}

func TestKubeClientLeasePoolAcquireCASConflictIsolationAndRelease(t *testing.T) {
	ctx := context.Background()
	client, typed, _ := newFakeKubeClient()

	// Seed slot 01 owned by a different cluster -> must be skipped.
	foreignClusterNS := &corev1.Namespace{
		ObjectMeta: metav1.ObjectMeta{
			Name: "gpuvortex-run-pool-01",
			Labels: map[string]string{
				managedByLabelKey:  managedByLabelValue,
				LabelNamespacePool: "true",
				LabelPoolClusterID: "cls-foreign",
			},
			Annotations: map[string]string{
				AnnotationClaimClusterID: "cls-foreign",
			},
		},
	}
	if _, err := typed.CoreV1().Namespaces().Create(ctx, foreignClusterNS, metav1.CreateOptions{}); err != nil {
		t.Fatalf("seed foreign ns: %v", err)
	}

	// Simulate 409 Conflict on Lease create for slot 02 -> must automatically advance to slot 03.
	conflictFired := false
	typed.PrependReactor("create", "leases", func(action k8stesting.Action) (bool, runtime.Object, error) {
		if action.GetNamespace() == "gpuvortex-run-pool-02" && !conflictFired {
			conflictFired = true
			return true, nil, apierrors.NewConflict(schema.GroupResource{Group: "coordination.k8s.io", Resource: "leases"}, DefaultNamespaceClaimLeaseName, errors.New("slot busy"))
		}
		return false, nil, nil
	})

	claim1, err := client.AcquirePoolNamespace(ctx, "", "gpuvortex-run-pool-", "cls-a", "dep-1", "inst-1")
	if err != nil {
		t.Fatalf("AcquirePoolNamespace claim1: %v", err)
	}
	if !conflictFired {
		t.Fatal("expected CAS 409 reactor to fire on gpuvortex-run-pool-02")
	}
	if claim1.Namespace != "gpuvortex-run-pool-03" || claim1.HolderIdentity != "inst-1:cls-a:dep-1" || claim1.State != NamespaceClaimStateOccupied {
		t.Fatalf("unexpected claim1: %+v", claim1)
	}

	// Apply a DynamoGraphDeployment into slot 03; release MUST fail while CR exists.
	manifest := `{"apiVersion":"nvidia.com/v1beta1","kind":"DynamoGraphDeployment","metadata":{"name":"dynamo","namespace":"gpuvortex-run-pool-03"},"spec":{"backendFramework":"vllm"}}`
	if err := client.ApplyManifest(ctx, ClusterTarget{ID: "cls-a"}, claim1.Namespace, manifest); err != nil {
		t.Fatalf("ApplyManifest into pool ns: %v", err)
	}
	if err := client.ReleasePoolNamespace(ctx, "", claim1); err == nil || !strings.Contains(err.Error(), "still exist") {
		t.Fatalf("expected ReleasePoolNamespace to refuse while CR exists, got %v", err)
	}

	// Wrong holder or wrong cluster MUST be rejected on release even after CR deletion.
	if err := client.DeleteDynamoDeployment(ctx, ClusterTarget{ID: "cls-a"}, claim1.Namespace, "dynamo"); err != nil {
		t.Fatalf("DeleteDynamoDeployment: %v", err)
	}
	wrongHolder := claim1
	wrongHolder.HolderIdentity = "inst-2:cls-a:dep-other"
	if err := client.ReleasePoolNamespace(ctx, "", wrongHolder); err == nil || !strings.Contains(err.Error(), "holder mismatch") {
		t.Fatalf("expected holder mismatch error, got %v", err)
	}
	wrongCluster := claim1
	wrongCluster.ClusterID = "cls-b"
	if err := client.ReleasePoolNamespace(ctx, "", wrongCluster); err == nil || !strings.Contains(err.Error(), "cluster ownership mismatch") {
		t.Fatalf("expected cluster ownership mismatch error, got %v", err)
	}

	// Valid release succeeds once CR is gone and caller still owns valid Lease.
	if err := client.ReleasePoolNamespace(ctx, "", claim1); err != nil {
		t.Fatalf("ReleasePoolNamespace valid: %v", err)
	}

	// Releasing again fails because Lease is now released.
	if err := client.ReleasePoolNamespace(ctx, "", claim1); err == nil {
		t.Fatal("expected error releasing an already-released lease")
	}

	// Re-acquire reuses slot 02 (released/no lease now) or slot 03 via CAS update; test CAS 409 on Lease Update too.
	updateConflictFired := false
	// Occupy slot 02 with an expired lease for cls-a so Acquire attempts an Update CAS on slot 02.
	expiredTime := metav1.NewMicroTime(time.Now().UTC().Add(-10 * time.Minute))
	var dur int32 = 60
	expiredHolder := "inst-old:cls-a:dep-old"
	_, err = typed.CoordinationV1().Leases("gpuvortex-run-pool-02").Create(ctx, &coordinationv1.Lease{
		ObjectMeta: metav1.ObjectMeta{
			Name:      DefaultNamespaceClaimLeaseName,
			Namespace: "gpuvortex-run-pool-02",
			Annotations: map[string]string{
				AnnotationClaimClusterID: "cls-a",
				AnnotationClaimState:     NamespaceClaimStateOccupied,
			},
		},
		Spec: coordinationv1.LeaseSpec{
			HolderIdentity:       &expiredHolder,
			LeaseDurationSeconds: &dur,
			RenewTime:            &expiredTime,
		},
	}, metav1.CreateOptions{})
	if err != nil {
		t.Fatalf("seed expired lease on slot 02: %v", err)
	}
	typed.PrependReactor("update", "leases", func(action k8stesting.Action) (bool, runtime.Object, error) {
		if action.GetNamespace() == "gpuvortex-run-pool-02" && !updateConflictFired {
			updateConflictFired = true
			return true, nil, apierrors.NewConflict(schema.GroupResource{Group: "coordination.k8s.io", Resource: "leases"}, DefaultNamespaceClaimLeaseName, errors.New("rv mismatch"))
		}
		return false, nil, nil
	})

	claim2, err := client.AcquirePoolNamespace(ctx, "", "gpuvortex-run-pool-", "cls-a", "dep-2", "inst-1")
	if err != nil {
		t.Fatalf("AcquirePoolNamespace claim2: %v", err)
	}
	if !updateConflictFired {
		t.Fatal("expected CAS update 409 reactor to fire on gpuvortex-run-pool-02")
	}
	if claim2.Namespace != "gpuvortex-run-pool-03" {
		t.Fatalf("expected claim2 to fall back to released slot gpuvortex-run-pool-03, got %s", claim2.Namespace)
	}

	// Concurrent acquisitions on same cluster must yield distinct namespaces (serialized, zero race).
	var wg sync.WaitGroup
	results := make(chan NamespaceClaim, 4)
	errs := make(chan error, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			cl, acqErr := client.AcquirePoolNamespace(ctx, "", "gpuvortex-run-pool-", "cls-c", fmt.Sprintf("dep-c-%d", idx), "inst-1")
			if acqErr != nil {
				errs <- acqErr
				return
			}
			results <- cl
		}(i)
	}
	wg.Wait()
	close(results)
	close(errs)
	for e := range errs {
		t.Fatalf("concurrent AcquirePoolNamespace error: %v", e)
	}
	seenNS := make(map[string]bool)
	for cl := range results {
		if seenNS[cl.Namespace] {
			t.Fatalf("duplicate namespace claimed concurrently: %s", cl.Namespace)
		}
		seenNS[cl.Namespace] = true
	}
}

func TestKubeClientListManagedNamespaces(t *testing.T) {
	ctx := context.Background()
	client, typed, _ := newFakeKubeClient(
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "kube-system"}},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-storage"}},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-run-orphan"}},
	)
	claim, err := client.AcquirePoolNamespace(ctx, "", "gpuvortex-run-pool-", "cls-1", "dep-1", "inst-1")
	if err != nil {
		t.Fatalf("AcquirePoolNamespace: %v", err)
	}
	// Seed a CR inside a dynamic namespace.
	manifest := `{"apiVersion":"nvidia.com/v1beta1","kind":"DynamoGraphDeployment","metadata":{"name":"dynamo","namespace":"gpuvortex-run-active"},"spec":{"backendFramework":"vllm"}}`
	if err := client.ApplyManifest(ctx, ClusterTarget{ID: "cls-1"}, "gpuvortex-run-active", manifest); err != nil {
		t.Fatalf("ApplyManifest active: %v", err)
	}
	// Mark another namespace protected-check only via non-matching name; ensure kube-system & storage are excluded.
	_ = typed

	managed, err := client.ListManagedNamespaces(ctx, "", "gpuvortex-run-", "gpuvortex-run-pool-")
	if err != nil {
		t.Fatalf("ListManagedNamespaces: %v", err)
	}
	byName := make(map[string]ManagedNamespace, len(managed))
	for _, m := range managed {
		byName[m.Name] = m
	}
	if _, found := byName["kube-system"]; found {
		t.Fatal("kube-system must not appear in managed workload namespaces")
	}
	if _, found := byName["gpuvortex-storage"]; found {
		t.Fatal("gpuvortex-storage must not appear in managed workload namespaces")
	}
	if got := byName[claim.Namespace]; !got.PoolManaged || got.ActiveLease == nil || got.LeaseExpired {
		t.Fatalf("expected active pool lease on %s, got %+v", claim.Namespace, got)
	}
	if got := byName["gpuvortex-run-active"]; len(got.ActiveDeployments) != 1 || got.ActiveDeployments[0] != "dynamo" {
		t.Fatalf("expected active CR on gpuvortex-run-active, got %+v", got)
	}
	if got := byName["gpuvortex-run-orphan"]; got.ActiveLease != nil || len(got.ActiveDeployments) != 0 || got.Protected {
		t.Fatalf("expected clean orphan candidate, got %+v", got)
	}
}

func TestKubeClientProbeMonitoringStackAnd403(t *testing.T) {
	ctx := context.Background()
	var zeroReplicas int32
	var oneReplica int32 = 1

	client, _, _ := newFakeKubeClient(
		&corev1.Service{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "kube-prometheus-stack-prometheus",
				Namespace: "monitoring",
				Labels:    map[string]string{"app.kubernetes.io/name": "prometheus"},
			},
			Spec: corev1.ServiceSpec{Ports: []corev1.ServicePort{{Name: "http-web", Port: 9090}}},
		},
		&corev1.Service{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "prometheus-operator",
				Namespace: "monitoring",
				Labels:    map[string]string{"app.kubernetes.io/name": "prometheus-operator"},
			},
			Spec: corev1.ServiceSpec{Ports: []corev1.ServicePort{{Port: 443}}},
		},
		&appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "grafana",
				Namespace: "monitoring",
				Labels:    map[string]string{"app.kubernetes.io/name": "grafana"},
			},
			Spec:   appsv1.DeploymentSpec{Replicas: &oneReplica},
			Status: appsv1.DeploymentStatus{AvailableReplicas: 0, ReadyReplicas: 0},
		},
		&corev1.Service{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "nvidia-dcgm-exporter",
				Namespace: "gpu-operator",
			},
			Spec: corev1.ServiceSpec{Ports: []corev1.ServicePort{{Port: 9400}}},
		},
		&appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "unused-grafana-operator",
				Namespace: "default",
			},
			Spec: appsv1.DeploymentSpec{Replicas: &zeroReplicas},
		},
	)

	comps, warns, err := client.ProbeMonitoringStack(ctx, "")
	if err != nil {
		t.Fatalf("ProbeMonitoringStack: %v", err)
	}
	if len(warns) != 0 {
		t.Fatalf("expected no warnings, got %v", warns)
	}
	byName := make(map[string]MonitoringComponentStatus, len(comps))
	for _, c := range comps {
		byName[c.Name] = c
	}
	if p := byName["prometheus"]; !p.Detected || p.Status != "ready" || p.ServiceName != "kube-prometheus-stack-prometheus" || !strings.Contains(p.Endpoint, ":9090") {
		t.Fatalf("unexpected prometheus probe result: %+v", p)
	}
	if d := byName["dcgm-exporter"]; !d.Detected || d.Status != "ready" || d.Namespace != "gpu-operator" || !strings.Contains(d.Endpoint, ":9400") {
		t.Fatalf("unexpected dcgm-exporter probe result: %+v", d)
	}
	if g := byName["grafana"]; !g.Detected || g.Status != "degraded" || g.Namespace != "monitoring" {
		t.Fatalf("expected degraded grafana deployment, got %+v", g)
	}

	// Empty cluster -> not_found for all three.
	emptyClient, _, _ := newFakeKubeClient()
	emptyComps, _, err := emptyClient.ProbeMonitoringStack(ctx, "")
	if err != nil {
		t.Fatalf("ProbeMonitoringStack empty: %v", err)
	}
	for _, c := range emptyComps {
		if c.Detected || c.Status != "not_found" {
			t.Fatalf("expected not_found on empty cluster, got %+v", c)
		}
	}

	// 403 Forbidden on both Services and Deployments -> unverified with warnings, no error.
	rbClient, rbTyped, _ := newFakeKubeClient()
	rbTyped.PrependReactor("list", "services", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "services"}, "", errors.New("denied"))
	})
	rbTyped.PrependReactor("list", "deployments", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Group: "apps", Resource: "deployments"}, "", errors.New("denied"))
	})
	unvComps, unvWarns, err := rbClient.ProbeMonitoringStack(ctx, "")
	if err != nil {
		t.Fatalf("expected 403 monitoring probe to degrade without error, got %v", err)
	}
	if len(unvWarns) < 2 {
		t.Fatalf("expected actionable RBAC warnings, got %v", unvWarns)
	}
	for _, c := range unvComps {
		if c.Detected || c.Status != "unverified" {
			t.Fatalf("expected unverified on 403, got %+v", c)
		}
	}
}

func TestStubClientLeasePoolAndMonitoringParity(t *testing.T) {
	ctx := context.Background()
	stub := NewStubClient()

	stub.InjectPoolConflictSlot("gpuvortex-run-pool-01")
	claim, err := stub.AcquirePoolNamespace(ctx, "", "gpuvortex-run-pool-", "cls-1", "dep-1", "inst-1")
	if err != nil {
		t.Fatalf("stub AcquirePoolNamespace: %v", err)
	}
	if claim.Namespace != "gpuvortex-run-pool-02" {
		t.Fatalf("expected stub conflict fallback to gpuvortex-run-pool-02, got %s", claim.Namespace)
	}

	manifest := `{"apiVersion":"nvidia.com/v1beta1","kind":"DynamoGraphDeployment","metadata":{"name":"dynamo","namespace":"` + claim.Namespace + `"},"spec":{"backendFramework":"vllm"}}`
	if err := stub.ApplyManifest(ctx, ClusterTarget{ID: "cls-1"}, claim.Namespace, manifest); err != nil {
		t.Fatalf("stub ApplyManifest: %v", err)
	}
	if err := stub.ReleasePoolNamespace(ctx, "", claim); err == nil {
		t.Fatal("expected stub ReleasePoolNamespace to refuse while CR exists")
	}
	if err := stub.DeleteDynamoDeployment(ctx, ClusterTarget{ID: "cls-1"}, claim.Namespace, "dynamo"); err != nil {
		t.Fatalf("stub DeleteDynamoDeployment: %v", err)
	}
	if err := stub.ReleasePoolNamespace(ctx, "", claim); err != nil {
		t.Fatalf("stub ReleasePoolNamespace valid: %v", err)
	}

	// Protected namespace delete rejected on StubClient too.
	if err := stub.DeleteNamespace(ctx, ClusterTarget{ID: "cls-1"}, "gpuvortex-storage"); err == nil {
		t.Fatal("expected stub DeleteNamespace(gpuvortex-storage) rejected")
	}

	// Default monitoring probe parity.
	comps, _, err := stub.ProbeMonitoringStack(ctx, "")
	if err != nil || len(comps) != 3 {
		t.Fatalf("unexpected stub monitoring probe: comps=%+v err=%v", comps, err)
	}
	for _, c := range comps {
		if !c.Detected || c.Status != "ready" {
			t.Fatalf("expected ready default stub component, got %+v", c)
		}
	}
}

func makeTarArchive(t *testing.T, entries []struct {
	name     string
	body     string
	typeflag byte
	linkname string
}) []byte {
	t.Helper()
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	for _, e := range entries {
		tf := e.typeflag
		if tf == 0 {
			tf = tar.TypeReg
		}
		hdr := &tar.Header{
			Name:     e.name,
			Typeflag: tf,
			Mode:     0o644,
			Linkname: e.linkname,
		}
		if tf == tar.TypeReg || tf == tar.TypeRegA {
			hdr.Size = int64(len(e.body))
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatalf("write tar header %q: %v", e.name, err)
		}
		if tf == tar.TypeReg || tf == tar.TypeRegA {
			if _, err := tw.Write([]byte(e.body)); err != nil {
				t.Fatalf("write tar body %q: %v", e.name, err)
			}
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("close tar writer: %v", err)
	}
	return buf.Bytes()
}

func makeBase64TarGzLog(t *testing.T, tarData []byte) string {
	t.Helper()
	var gzBuf bytes.Buffer
	gw := gzip.NewWriter(&gzBuf)
	if _, err := gw.Write(tarData); err != nil {
		t.Fatalf("gzip write: %v", err)
	}
	if err := gw.Close(); err != nil {
		t.Fatalf("gzip close: %v", err)
	}
	encoded := base64.StdEncoding.EncodeToString(gzBuf.Bytes())
	return "aiperf completed\n" + ArtifactTarGzBeginMarker + "\n" + encoded + "\n" + ArtifactTarGzEndMarker + "\n"
}

func TestKubeClientRunnerPodLifecycleAndTolerations(t *testing.T) {
	ctx := context.Background()
	client, typed, _ := newFakeKubeClient()
	client.SetRunnerPollInterval(10 * time.Millisecond)

	ns := "gpuvortex-run-sim"
	if _, err := client.CreateRunnerPod(ctx, "", RunnerPodRequest{
		Name:      "bad-ns-pod",
		Namespace: "kube-system",
		Image:     "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0",
	}); err == nil {
		t.Fatal("expected CreateRunnerPod to reject protected namespace")
	}

	st, err := client.CreateRunnerPod(ctx, "", RunnerPodRequest{
		Name:      "gv-sim-001",
		Namespace: ns,
		Image:     "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0",
		Command:   []string{"sh", "-c"},
		Args:      []string{"echo ok"},
		Env:       map[string]string{"AIPERF_URL": "http://dynamo-frontend.gpuvortex-run-sim.svc.cluster.local:8000"},
		StaticTolerations: []NodeTaint{
			{Key: "nvidia.com/gpu", Value: "present", Effect: "NoSchedule"},
			{Key: "node.kubernetes.io/not-ready", Effect: "NoSchedule"},
			{Key: "maintenance", Value: "drain", Effect: "NoExecute"},
		},
		Labels: map[string]string{"gpuvortex.ai/simulation-id": "sim-001"},
	})
	if err != nil {
		t.Fatalf("CreateRunnerPod: %v", err)
	}
	if st.Name != "gv-sim-001" || st.Namespace != ns {
		t.Fatalf("unexpected initial runner pod status: %+v", st)
	}

	pod, err := typed.CoreV1().Pods(ns).Get(ctx, "gv-sim-001", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get created runner pod: %v", err)
	}
	if pod.Spec.RestartPolicy != corev1.RestartPolicyNever {
		t.Fatalf("expected RestartPolicyNever, got %s", pod.Spec.RestartPolicy)
	}
	if pod.Spec.AutomountServiceAccountToken == nil || *pod.Spec.AutomountServiceAccountToken {
		t.Fatal("expected AutomountServiceAccountToken=false")
	}
	if len(pod.Spec.Containers) != 1 || pod.Spec.Containers[0].Name != RunnerContainerName {
		t.Fatalf("expected single container named %q, got %+v", RunnerContainerName, pod.Spec.Containers)
	}
	if len(pod.Spec.Tolerations) != 1 || pod.Spec.Tolerations[0].Key != "nvidia.com/gpu" {
		t.Fatalf("expected only safe static toleration, got %+v", pod.Spec.Tolerations)
	}

	go func() {
		time.Sleep(25 * time.Millisecond)
		p, gerr := typed.CoreV1().Pods(ns).Get(context.Background(), "gv-sim-001", metav1.GetOptions{})
		if gerr != nil {
			return
		}
		p.Status.Phase = corev1.PodRunning
		p.Status.ContainerStatuses = []corev1.ContainerStatus{
			{
				Name:  RunnerContainerName,
				Ready: true,
				State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}},
			},
		}
		_, _ = typed.CoreV1().Pods(ns).UpdateStatus(context.Background(), p, metav1.UpdateOptions{})
	}()

	started, err := client.WaitRunnerStarted(ctx, "", ns, "gv-sim-001", 2*time.Second)
	if err != nil {
		t.Fatalf("WaitRunnerStarted: %v", err)
	}
	if !started.RunnerContainerRunning || started.Phase != "Running" {
		t.Fatalf("expected runner container running, got %+v", started)
	}

	// DeletePod succeeds and is idempotent on 404.
	if err := client.DeletePod(ctx, "", ns, "gv-sim-001"); err != nil {
		t.Fatalf("DeletePod: %v", err)
	}
	if err := client.DeletePod(ctx, "", ns, "gv-sim-001"); err != nil {
		t.Fatalf("expected idempotent DeletePod on 404, got %v", err)
	}
}

func TestKubeClientWaitRunnerStartedRejectsInitOnlyAndCollectsTimeoutDiagnostics(t *testing.T) {
	ctx := context.Background()
	ns := "gpuvortex-run-timeout"
	now := time.Now().UTC().Truncate(time.Second)

	objs := []runtime.Object{
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "gv-sim-init", Namespace: ns},
			Status: corev1.PodStatus{
				Phase: corev1.PodRunning,
				Conditions: []corev1.PodCondition{
					{Type: corev1.PodScheduled, Status: corev1.ConditionTrue},
					{Type: corev1.PodReady, Status: corev1.ConditionFalse, Reason: "ContainersNotReady", Message: "runner not running password=topsecretpass"},
				},
				InitContainerStatuses: []corev1.ContainerStatus{
					{
						Name:  "init-wait",
						State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}},
					},
				},
				ContainerStatuses: []corev1.ContainerStatus{
					{
						Name:  "sidecar",
						Ready: true,
						State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}},
					},
					{
						Name:  RunnerContainerName,
						Ready: false,
						State: corev1.ContainerState{
							Waiting: &corev1.ContainerStateWaiting{
								Reason:  "PodInitializing",
								Message: "waiting on init container Authorization: Bearer runner-secret-token",
							},
						},
					},
				},
			},
		},
	}
	// Seed 5 events; only the newest 3 must be returned, all sanitized.
	for i := 1; i <= 5; i++ {
		msg := fmt.Sprintf("event-%d pulling https://u:pw%d@registry.local/img", i, i)
		if i == 5 {
			msg = "event-5 failed HF_TOKEN=hf_secrettoken1234567890"
		}
		objs = append(objs, &corev1.Event{
			ObjectMeta:     metav1.ObjectMeta{Name: fmt.Sprintf("ev-%d", i), Namespace: ns},
			Type:           "Warning",
			Reason:         fmt.Sprintf("Reason%d", i),
			Message:        msg,
			InvolvedObject: corev1.ObjectReference{Kind: "Pod", Name: "gv-sim-init"},
			Count:          1,
			FirstTimestamp: metav1.NewTime(now.Add(time.Duration(i) * time.Second)),
			LastTimestamp:  metav1.NewTime(now.Add(time.Duration(i) * time.Second)),
		})
	}

	client, _, _ := newFakeKubeClient(objs...)
	client.SetRunnerPollInterval(10 * time.Millisecond)

	st, err := client.WaitRunnerStarted(ctx, "", ns, "gv-sim-init", 70*time.Millisecond)
	if !errors.Is(err, ErrRunnerStartupTimeout) {
		t.Fatalf("expected ErrRunnerStartupTimeout, got %v (status=%+v)", err, st)
	}
	if st.RunnerContainerRunning {
		t.Fatal("must NOT report runner started when only init/sidecar containers are running")
	}
	if len(st.RecentEvents) != 3 {
		t.Fatalf("expected exactly 3 most recent events, got %d: %+v", len(st.RecentEvents), st.RecentEvents)
	}
	if st.RecentEvents[0].Reason != "Reason5" || st.RecentEvents[1].Reason != "Reason4" || st.RecentEvents[2].Reason != "Reason3" {
		t.Fatalf("expected events sorted newest-first [Reason5 Reason4 Reason3], got %+v", st.RecentEvents)
	}
	if redact.ContainsPlaintextSecret(st.FailureDetail) {
		t.Fatalf("FailureDetail leaked plaintext secret: %q", st.FailureDetail)
	}
	for _, secret := range []string{"topsecretpass", "runner-secret-token", "hf_secrettoken1234567890", "u:pw5@", "u:pw4@", "u:pw3@"} {
		if strings.Contains(st.FailureDetail, secret) {
			t.Fatalf("FailureDetail leaked %q: %q", secret, st.FailureDetail)
		}
	}
	if !strings.Contains(st.FailureDetail, "PodInitializing") || !strings.Contains(st.FailureDetail, "Reason5") {
		t.Fatalf("expected rich diagnostics in FailureDetail: %q", st.FailureDetail)
	}
}

func TestKubeClientWaitRunnerStartedEarlyFailures(t *testing.T) {
	ns := "gpuvortex-run-early-fail"
	now := time.Now().UTC().Truncate(time.Second)

	cases := []struct {
		name      string
		podStatus corev1.PodStatus
		wantToken string
	}{
		{
			name: "ImagePullBackOff",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodPending,
				ContainerStatuses: []corev1.ContainerStatus{
					{
						Name: RunnerContainerName,
						State: corev1.ContainerState{
							Waiting: &corev1.ContainerStateWaiting{
								Reason:  "ImagePullBackOff",
								Message: "Back-off pulling https://user:pullsecret@nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0",
							},
						},
					},
				},
			},
			wantToken: "ImagePullBackOff",
		},
		{
			name: "ErrImagePull",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodPending,
				ContainerStatuses: []corev1.ContainerStatus{
					{
						Name: RunnerContainerName,
						State: corev1.ContainerState{
							Waiting: &corev1.ContainerStateWaiting{
								Reason:  "ErrImagePull",
								Message: "unauthorized token=rawpulltok",
							},
						},
					},
				},
			},
			wantToken: "ErrImagePull",
		},
		{
			name: "CrashLoopBackOff",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodRunning,
				ContainerStatuses: []corev1.ContainerStatus{
					{
						Name: RunnerContainerName,
						State: corev1.ContainerState{
							Waiting: &corev1.ContainerStateWaiting{
								Reason:  "CrashLoopBackOff",
								Message: "back-off restarting failed container Bearer crashsecret",
							},
						},
						LastTerminationState: corev1.ContainerState{
							Terminated: &corev1.ContainerStateTerminated{Reason: "Error", ExitCode: 2},
						},
					},
				},
			},
			wantToken: "CrashLoopBackOff",
		},
		{
			name: "OOMKilled",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodRunning,
				ContainerStatuses: []corev1.ContainerStatus{
					{
						Name: RunnerContainerName,
						State: corev1.ContainerState{
							Waiting: &corev1.ContainerStateWaiting{Reason: "CrashLoopBackOff", Message: "restarting"},
						},
						LastTerminationState: corev1.ContainerState{
							Terminated: &corev1.ContainerStateTerminated{Reason: "OOMKilled", ExitCode: 137},
						},
					},
				},
			},
			wantToken: "OOMKilled",
		},
		{
			name: "NonZeroExit",
			podStatus: corev1.PodStatus{
				Phase: corev1.PodFailed,
				ContainerStatuses: []corev1.ContainerStatus{
					{
						Name: RunnerContainerName,
						State: corev1.ContainerState{
							Terminated: &corev1.ContainerStateTerminated{
								Reason:   "Error",
								ExitCode: 13,
								Message:  "bad config api_key=secretkey99",
							},
						},
					},
				},
			},
			wantToken: "exitCode=13",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			podName := "gv-sim-" + strings.ToLower(tc.name)
			client, _, _ := newFakeKubeClient(
				&corev1.Pod{
					ObjectMeta: metav1.ObjectMeta{Name: podName, Namespace: ns},
					Status:     tc.podStatus,
				},
				&corev1.Event{
					ObjectMeta:     metav1.ObjectMeta{Name: "ev-1", Namespace: ns},
					Type:           "Warning",
					Reason:         "Failed",
					Message:        "pull failed Bearer evsecret99",
					InvolvedObject: corev1.ObjectReference{Kind: "Pod", Name: podName},
					LastTimestamp:  metav1.NewTime(now),
				},
			)
			client.SetRunnerPollInterval(10 * time.Millisecond)
			start := time.Now()
			st, err := client.WaitRunnerStarted(context.Background(), "", ns, podName, 5*time.Second)
			if err == nil {
				t.Fatalf("expected early failure for %s, got nil", tc.name)
			}
			if errors.Is(err, ErrRunnerStartupTimeout) {
				t.Fatalf("expected early failure instead of timeout for %s: %v", tc.name, err)
			}
			if time.Since(start) > 1*time.Second {
				t.Fatalf("expected fast failure for %s, took %s", tc.name, time.Since(start))
			}
			if st.RunnerContainerRunning {
				t.Fatalf("expected RunnerContainerRunning=false for %s", tc.name)
			}
			if !strings.Contains(st.FailureDetail, tc.wantToken) {
				t.Fatalf("expected %q in FailureDetail %q", tc.wantToken, st.FailureDetail)
			}
			if redact.ContainsPlaintextSecret(st.FailureDetail) {
				t.Fatalf("FailureDetail leaked secret for %s: %q", tc.name, st.FailureDetail)
			}
			if len(st.RecentEvents) != 1 {
				t.Fatalf("expected 1 sanitized event for %s, got %+v", tc.name, st.RecentEvents)
			}
		})
	}
}

func TestKubeClientCopyPodArtifactsAndPathTraversal(t *testing.T) {
	ctx := context.Background()
	ns := "gpuvortex-run-artifacts"
	var payload string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.Contains(r.URL.RawQuery, "container="+RunnerContainerName) {
			http.Error(w, "missing runner container param", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "text/plain")
		_, _ = w.Write([]byte(payload))
	}))
	defer srv.Close()

	cs, err := kubernetes.NewForConfig(&rest.Config{Host: srv.URL})
	if err != nil {
		t.Fatalf("NewForConfig: %v", err)
	}
	client := NewKubeClientWithFactory("gpuvortex-run-", "gpuvortex-storage", func(_ string) (ClientBundle, error) {
		return ClientBundle{Typed: cs}, nil
	})

	// 1. Valid multi-file base64 tar.gz extraction matching real `tar -C dir -czf - .` output.
	validTar := makeTarArchive(t, []struct {
		name     string
		body     string
		typeflag byte
		linkname string
	}{
		{name: "./", typeflag: tar.TypeDir},
		{name: "./profile_export_aiperf.json", body: `{"time_to_first_token":{"avg":31.2,"unit":"ms"}}`},
		{name: "./sub/inputs.json", body: `{"requests":16}`},
	})
	payload = makeBase64TarGzLog(t, validTar)
	dest := filepath.Join(t.TempDir(), "out")
	files, err := client.CopyPodArtifacts(ctx, "", ns, "gv-sim-ok", dest)
	if err != nil {
		t.Fatalf("CopyPodArtifacts valid: %v", err)
	}
	if len(files) != 2 || files[0] != "profile_export_aiperf.json" || files[1] != "sub/inputs.json" {
		t.Fatalf("unexpected extracted files: %v", files)
	}
	raw, err := os.ReadFile(filepath.Join(dest, "sub", "inputs.json"))
	if err != nil || string(raw) != `{"requests":16}` {
		t.Fatalf("unexpected extracted content: %q err=%v", string(raw), err)
	}

	// 2. Reject traversal, absolute paths, symlinks, and hard links.
	attacks := []struct {
		name  string
		entry struct {
			name     string
			body     string
			typeflag byte
			linkname string
		}
	}{
		{name: "parent_traversal", entry: struct {
			name     string
			body     string
			typeflag byte
			linkname string
		}{name: "../escape.txt", body: "bad"}},
		{name: "dot_slash_parent_traversal", entry: struct {
			name     string
			body     string
			typeflag byte
			linkname string
		}{name: "./../escape.txt", body: "bad"}},
		{name: "nested_traversal", entry: struct {
			name     string
			body     string
			typeflag byte
			linkname string
		}{name: "a/../../escape.txt", body: "bad"}},
		{name: "embedded_dot_segment", entry: struct {
			name     string
			body     string
			typeflag byte
			linkname string
		}{name: "a/./b.txt", body: "bad"}},
		{name: "bare_dot", entry: struct {
			name     string
			body     string
			typeflag byte
			linkname string
		}{name: ".", body: "bad"}},
		{name: "absolute_path", entry: struct {
			name     string
			body     string
			typeflag byte
			linkname string
		}{name: "/etc/passwd", body: "bad"}},
		{name: "symlink", entry: struct {
			name     string
			body     string
			typeflag byte
			linkname string
		}{name: "link", typeflag: tar.TypeSymlink, linkname: "/etc/passwd"}},
		{name: "hardlink", entry: struct {
			name     string
			body     string
			typeflag byte
			linkname string
		}{name: "hlink", typeflag: tar.TypeLink, linkname: "/etc/passwd"}},
	}
	for _, atk := range attacks {
		t.Run(atk.name, func(t *testing.T) {
			parent := t.TempDir()
			atkDest := filepath.Join(parent, "dest")
			payload = makeBase64TarGzLog(t, makeTarArchive(t, []struct {
				name     string
				body     string
				typeflag byte
				linkname string
			}{atk.entry}))
			if _, err := client.CopyPodArtifacts(ctx, "", ns, "gv-sim-bad", atkDest); err == nil {
				t.Fatalf("expected CopyPodArtifacts to reject %s", atk.name)
			}
			if _, statErr := os.Stat(filepath.Join(parent, "escape.txt")); !os.IsNotExist(statErr) {
				t.Fatalf("attack %s escaped destination directory", atk.name)
			}
		})
	}

	// 3. Reject pre-existing symlink inside destDir.
	parent := t.TempDir()
	outsideFile := filepath.Join(parent, "outside.txt")
	if err := os.WriteFile(outsideFile, []byte("untouched"), 0o600); err != nil {
		t.Fatalf("write outside file: %v", err)
	}
	symDest := filepath.Join(parent, "dest")
	if err := os.MkdirAll(symDest, 0o750); err != nil {
		t.Fatalf("mkdir symDest: %v", err)
	}
	if err := os.Symlink(outsideFile, filepath.Join(symDest, "profile_export_aiperf.json")); err != nil {
		t.Fatalf("create symlink: %v", err)
	}
	payload = makeBase64TarGzLog(t, validTar)
	if _, err := client.CopyPodArtifacts(ctx, "", ns, "gv-sim-sym", symDest); err == nil {
		t.Fatal("expected CopyPodArtifacts to reject pre-existing symlink in destDir")
	}
	after, _ := os.ReadFile(outsideFile)
	if string(after) != "untouched" {
		t.Fatalf("outside file was modified through symlink: %q", string(after))
	}
	// 4. Direct ValidateArtifactRelativePath checks for edge cases archive/tar.Writer rejects on encode.
	for _, bad := range []string{".", "./", "./../escape.txt", "a/./b.txt"} {
		if _, err := ValidateArtifactRelativePath(bad); err == nil {
			t.Fatalf("expected ValidateArtifactRelativePath(%q) to fail", bad)
		}
	}
	if got, err := ValidateArtifactRelativePath("./sub/inputs.json"); err != nil || got != "sub/inputs.json" {
		t.Fatalf("expected ./sub/inputs.json normalized to sub/inputs.json, got %q err=%v", got, err)
	}
}

func TestStubClientRunnerPodParity(t *testing.T) {
	ctx := context.Background()
	stub := NewStubClient()
	ns := "gpuvortex-run-stub-sim"

	// Default lifecycle.
	if _, err := stub.CreateRunnerPod(ctx, "", RunnerPodRequest{
		Name:      "gv-sim-ok",
		Namespace: ns,
		Image:     "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0",
	}); err != nil {
		t.Fatalf("stub CreateRunnerPod: %v", err)
	}
	st, err := stub.WaitRunnerStarted(ctx, "", ns, "gv-sim-ok", time.Second)
	if err != nil || !st.RunnerContainerRunning {
		t.Fatalf("expected stub runner started, got st=%+v err=%v", st, err)
	}
	dest := filepath.Join(t.TempDir(), "artifacts")
	files, err := stub.CopyPodArtifacts(ctx, "", ns, "gv-sim-ok", dest)
	if err != nil || len(files) != 1 || files[0] != "profile_export_aiperf.json" {
		t.Fatalf("unexpected stub CopyPodArtifacts: files=%v err=%v", files, err)
	}
	if err := stub.DeletePod(ctx, "", ns, "gv-sim-ok"); err != nil {
		t.Fatalf("stub DeletePod: %v", err)
	}

	// Path traversal rejected on StubClient too.
	stub.SetRunnerArtifacts(ns, "gv-sim-badpath", map[string][]byte{"../escape.txt": []byte("nope")})
	if _, err := stub.CopyPodArtifacts(ctx, "", ns, "gv-sim-badpath", t.TempDir()); err == nil {
		t.Fatal("expected stub CopyPodArtifacts to reject traversal path")
	}

	// Injected ImagePullBackOff redacts secrets.
	stub.InjectRunnerImagePullBackOff(ns, "gv-sim-pull", "pull failed Bearer supersecretpull", []ClusterEvent{
		{Type: "Warning", Reason: "Failed", Message: "HF_TOKEN=hf_pullsecret123456", LastSeen: time.Now().UTC()},
	})
	_, _ = stub.CreateRunnerPod(ctx, "", RunnerPodRequest{
		Name:      "gv-sim-pull",
		Namespace: ns,
		Image:     "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0",
	})
	pullSt, err := stub.WaitRunnerStarted(ctx, "", ns, "gv-sim-pull", time.Second)
	if err == nil || !strings.Contains(pullSt.FailureDetail, "ImagePullBackOff") || redact.ContainsPlaintextSecret(pullSt.FailureDetail) {
		t.Fatalf("unexpected stub ImagePullBackOff result: st=%+v err=%v", pullSt, err)
	}

	// Injected startup timeout returns ErrRunnerStartupTimeout.
	stub.InjectRunnerStartupTimeout(ns, "gv-sim-to", nil)
	_, _ = stub.CreateRunnerPod(ctx, "", RunnerPodRequest{
		Name:      "gv-sim-to",
		Namespace: ns,
		Image:     "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0",
	})
	_, err = stub.WaitRunnerStarted(ctx, "", ns, "gv-sim-to", time.Second)
	if !errors.Is(err, ErrRunnerStartupTimeout) {
		t.Fatalf("expected ErrRunnerStartupTimeout from stub, got %v", err)
	}
}

func TestKubeClientListDRAAllocationsV1V1Beta1And403(t *testing.T) {
	ctx := context.Background()
	ns := "gpuvortex-run-dra"

	makeClaim := func(apiVersion, name string, allocated bool, devices []any) *unstructured.Unstructured {
		obj := map[string]any{
			"apiVersion": apiVersion,
			"kind":       "ResourceClaim",
			"metadata": map[string]any{
				"name":      name,
				"namespace": ns,
			},
		}
		if allocated {
			obj["status"] = map[string]any{
				"allocation": map[string]any{
					"nodeSelector": map[string]any{
						"nodeSelectorTerms": []any{
							map[string]any{
								"matchExpressions": []any{
									map[string]any{
										"key":      "kubernetes.io/hostname",
										"operator": "In",
										"values":   []any{"h100-node-0"},
									},
								},
							},
						},
					},
					"devices": map[string]any{
						"results": devices,
					},
				},
			}
		}
		return &unstructured.Unstructured{Object: obj}
	}

	// 1. resource.k8s.io/v1 returns exact counts (deduplicating duplicate device entries and tracking unallocated claims).
	t.Run("v1 exact counts", func(t *testing.T) {
		client, _, dyn := newFakeKubeClient()
		_, err := dyn.Resource(ResourceClaimV1GVR).Namespace(ns).Create(ctx, makeClaim("resource.k8s.io/v1", "prefill-gpus", true, []any{
			map[string]any{"request": "gpu", "driver": "gpu.nvidia.com", "pool": "node-0", "device": "gpu-0"},
			map[string]any{"request": "gpu", "driver": "gpu.nvidia.com", "pool": "node-0", "device": "gpu-1"},
			map[string]any{"request": "gpu", "driver": "gpu.nvidia.com", "pool": "node-0", "device": "gpu-1"}, // duplicate
		}), metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("seed v1 claim: %v", err)
		}
		_, err = dyn.Resource(ResourceClaimV1GVR).Namespace(ns).Create(ctx, makeClaim("resource.k8s.io/v1", "pending-gpus", false, nil), metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("seed unallocated v1 claim: %v", err)
		}

		allocs, apiVer, err := client.ListDRAAllocations(ctx, "", ns)
		if err != nil {
			t.Fatalf("ListDRAAllocations v1: %v", err)
		}
		if apiVer != "resource.k8s.io/v1" || len(allocs) != 2 {
			t.Fatalf("expected 2 v1 allocations, got apiVer=%q allocs=%+v", apiVer, allocs)
		}
		if allocs[0].Name != "pending-gpus" || allocs[0].Allocated || allocs[0].DeviceCount != 0 {
			t.Fatalf("unexpected pending claim: %+v", allocs[0])
		}
		if allocs[1].Name != "prefill-gpus" || !allocs[1].Allocated || allocs[1].DeviceCount != 2 || allocs[1].NodeName != "h100-node-0" {
			t.Fatalf("unexpected allocated v1 claim: %+v", allocs[1])
		}
	})

	// 2. Fallback to resource.k8s.io/v1beta1 when v1 returns 404 NotFound.
	t.Run("v1beta1 fallback on v1 not found", func(t *testing.T) {
		client, _, dyn := newFakeKubeClient()
		dyn.PrependReactor("list", "resourceclaims", func(action k8stesting.Action) (bool, runtime.Object, error) {
			if action.GetResource() == ResourceClaimV1GVR {
				return true, nil, apierrors.NewNotFound(schema.GroupResource{Group: "resource.k8s.io", Resource: "resourceclaims"}, "")
			}
			return false, nil, nil
		})
		_, err := dyn.Resource(ResourceClaimV1Beta1GVR).Namespace(ns).Create(ctx, makeClaim("resource.k8s.io/v1beta1", "decode-gpus", true, []any{
			map[string]any{"request": "gpu", "driver": "gpu.nvidia.com", "pool": "node-0", "device": "gpu-2"},
			map[string]any{"request": "gpu", "driver": "gpu.nvidia.com", "pool": "node-0", "device": "gpu-3"},
			map[string]any{"request": "gpu", "driver": "gpu.nvidia.com", "pool": "node-0", "device": "gpu-4"},
		}), metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("seed v1beta1 claim: %v", err)
		}

		allocs, apiVer, err := client.ListDRAAllocations(ctx, "", ns)
		if err != nil {
			t.Fatalf("ListDRAAllocations v1beta1 fallback: %v", err)
		}
		if apiVer != "resource.k8s.io/v1beta1" || len(allocs) != 1 || allocs[0].DeviceCount != 3 || allocs[0].Name != "decode-gpus" {
			t.Fatalf("unexpected v1beta1 fallback result: apiVer=%q allocs=%+v", apiVer, allocs)
		}
	})

	// 3. 403 Forbidden on v1 returns wrapped ErrForbidden immediately.
	t.Run("403 on v1", func(t *testing.T) {
		client, _, dyn := newFakeKubeClient()
		dyn.PrependReactor("list", "resourceclaims", func(action k8stesting.Action) (bool, runtime.Object, error) {
			if action.GetResource() == ResourceClaimV1GVR {
				return true, nil, apierrors.NewForbidden(schema.GroupResource{Group: "resource.k8s.io", Resource: "resourceclaims"}, "", errors.New("denied"))
			}
			return false, nil, nil
		})
		_, _, err := client.ListDRAAllocations(ctx, "", ns)
		if !IsForbiddenError(err) {
			t.Fatalf("expected ErrForbidden on v1 403, got %v", err)
		}
	})

	// 4. 403 Forbidden on v1beta1 fallback returns wrapped ErrForbidden.
	t.Run("403 on v1beta1 fallback", func(t *testing.T) {
		client, _, dyn := newFakeKubeClient()
		dyn.PrependReactor("list", "resourceclaims", func(action k8stesting.Action) (bool, runtime.Object, error) {
			if action.GetResource() == ResourceClaimV1GVR {
				return true, nil, apierrors.NewNotFound(schema.GroupResource{Group: "resource.k8s.io", Resource: "resourceclaims"}, "")
			}
			return true, nil, apierrors.NewForbidden(schema.GroupResource{Group: "resource.k8s.io", Resource: "resourceclaims"}, "", errors.New("denied"))
		})
		_, _, err := client.ListDRAAllocations(ctx, "", ns)
		if !IsForbiddenError(err) {
			t.Fatalf("expected ErrForbidden on v1beta1 403, got %v", err)
		}
	})

	// 5. Neither v1 nor v1beta1 served returns empty slice without error.
	t.Run("DRA API absent", func(t *testing.T) {
		client, _, dyn := newFakeKubeClient()
		dyn.PrependReactor("list", "resourceclaims", func(_ k8stesting.Action) (bool, runtime.Object, error) {
			return true, nil, apierrors.NewNotFound(schema.GroupResource{Group: "resource.k8s.io", Resource: "resourceclaims"}, "")
		})
		allocs, apiVer, err := client.ListDRAAllocations(ctx, "", ns)
		if err != nil || apiVer != "" || len(allocs) != 0 {
			t.Fatalf("expected empty result when DRA API absent, got apiVer=%q allocs=%+v err=%v", apiVer, allocs, err)
		}
	})

	// 6. StubClient parity for ListDRAAllocations and RequestedGPUs.
	t.Run("stub parity", func(t *testing.T) {
		stub := NewStubClient()
		stub.SetDRAAllocations(ns, "resource.k8s.io/v1", []DRAClaimAllocation{
			{Name: "stub-claim", Namespace: ns, APIVersion: "resource.k8s.io/v1", Allocated: true, DeviceCount: 4},
		}, nil)
		allocs, ver, err := stub.ListDRAAllocations(ctx, "", ns)
		if err != nil || ver != "resource.k8s.io/v1" || len(allocs) != 1 || allocs[0].DeviceCount != 4 {
			t.Fatalf("unexpected stub DRA result: ver=%q allocs=%+v err=%v", ver, allocs, err)
		}
		pods, err := stub.ListPods(ctx, "", ns)
		if err != nil || len(pods) != 2 || pods[0].RequestedGPUs != 0 || pods[1].RequestedGPUs != 2 {
			t.Fatalf("expected default stub RequestedGPUs (frontend=0, worker=2), got %+v err=%v", pods, err)
		}
	})
}

func TestKubeClientListPodsRequestedGPUsAndDRAClaims(t *testing.T) {
	ctx := context.Background()
	ns := "gpuvortex-run-pods-dra"
	directClaim := "direct-gpu-claim"
	templateName := "tpl-gpu"
	resolvedClaim := "dynamo-decode-0-tpl-gpu-abcde"

	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "dynamo-decode-0",
			Namespace: ns,
			Labels:    map[string]string{"nvidia.com/dynamo-component-type": "decode"},
		},
		Spec: corev1.PodSpec{
			NodeName: "h100-node-0",
			Containers: []corev1.Container{
				{
					Name: "main",
					Resources: corev1.ResourceRequirements{
						Requests: corev1.ResourceList{nvidiaGPUResource: resource.MustParse("2")},
					},
				},
			},
			ResourceClaims: []corev1.PodResourceClaim{
				{Name: "direct", ResourceClaimName: &directClaim},
				{Name: "templated", ResourceClaimTemplateName: &templateName},
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			ResourceClaimStatuses: []corev1.PodResourceClaimStatus{
				{Name: "templated", ResourceClaimName: &resolvedClaim},
			},
		},
	}

	client, _, _ := newFakeKubeClient(pod)
	pods, err := client.ListPods(ctx, "", ns)
	if err != nil || len(pods) != 1 {
		t.Fatalf("ListPods: len=%d err=%v", len(pods), err)
	}
	if pods[0].RequestedGPUs != 2 {
		t.Fatalf("expected RequestedGPUs=2, got %d", pods[0].RequestedGPUs)
	}
	wantClaims := []string{"direct-gpu-claim", "dynamo-decode-0-tpl-gpu-abcde"}
	if strings.Join(pods[0].DRAClaims, ",") != strings.Join(wantClaims, ",") {
		t.Fatalf("expected DRAClaims %v, got %v", wantClaims, pods[0].DRAClaims)
	}
}

func TestKubeClientProbeStorageReuse(t *testing.T) {
	ctx := context.Background()
	const secretVal = "hf_SuperSecretValue1234567890"
	scRWX := "efs-rwx"

	// 1. Verified namespace with 2 PVCs (sorted, Status.Capacity vs Spec.Resources.Requests fallback) and Secret Data never leaked.
	client, typed, _ := newFakeKubeClient(
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-storage"}},
		&corev1.PersistentVolumeClaim{
			ObjectMeta: metav1.ObjectMeta{Name: "zeta-cache", Namespace: "gpuvortex-storage"},
			Spec: corev1.PersistentVolumeClaimSpec{
				StorageClassName: &scRWX,
				AccessModes:      []corev1.PersistentVolumeAccessMode{corev1.ReadWriteMany},
				Resources: corev1.VolumeResourceRequirements{
					Requests: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("200Gi")},
				},
			},
			Status: corev1.PersistentVolumeClaimStatus{
				Phase:    corev1.ClaimBound,
				Capacity: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("250Gi")},
			},
		},
		&corev1.PersistentVolumeClaim{
			ObjectMeta: metav1.ObjectMeta{Name: "alpha-cache", Namespace: "gpuvortex-storage"},
			Spec: corev1.PersistentVolumeClaimSpec{
				AccessModes: []corev1.PersistentVolumeAccessMode{corev1.ReadWriteOnce},
				Resources: corev1.VolumeResourceRequirements{
					Requests: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("100Gi")},
				},
			},
			Status: corev1.PersistentVolumeClaimStatus{
				Phase: corev1.ClaimPending,
			},
		},
		&corev1.Secret{
			ObjectMeta: metav1.ObjectMeta{Name: defaultHFSecretName, Namespace: "gpuvortex-storage"},
			Data:       map[string][]byte{"HF_TOKEN": []byte(secretVal)},
			StringData: map[string]string{"HF_TOKEN": secretVal},
		},
	)
	probe, err := client.ProbeStorageReuse(ctx, "", "")
	if err != nil {
		t.Fatalf("ProbeStorageReuse verified: %v", err)
	}
	if probe.Namespace != "gpuvortex-storage" || !probe.NamespaceExists || probe.AccessLevel != InventoryVerified {
		t.Fatalf("unexpected probe header: %+v", probe)
	}
	if probe.HFTokenSecretPresent == nil || !*probe.HFTokenSecretPresent || probe.HFTokenSecretName != defaultHFSecretName {
		t.Fatalf("expected HF token secret present=true, got %+v", probe)
	}
	if len(probe.PVCs) != 2 || probe.PVCs[0].Name != "alpha-cache" || probe.PVCs[1].Name != "zeta-cache" {
		t.Fatalf("expected sorted PVCs [alpha-cache, zeta-cache], got %+v", probe.PVCs)
	}
	if probe.PVCs[0].Capacity != "100Gi" || probe.PVCs[0].Phase != "Pending" || len(probe.PVCs[0].AccessModes) != 1 || probe.PVCs[0].AccessModes[0] != "ReadWriteOnce" {
		t.Fatalf("unexpected alpha-cache fallback fields: %+v", probe.PVCs[0])
	}
	if probe.PVCs[1].Capacity != "250Gi" || probe.PVCs[1].StorageClass != "efs-rwx" || probe.PVCs[1].Phase != "Bound" || probe.PVCs[1].AccessModes[0] != "ReadWriteMany" {
		t.Fatalf("unexpected zeta-cache status fields: %+v", probe.PVCs[1])
	}
	raw, _ := json.Marshal(probe)
	if strings.Contains(string(raw), secretVal) {
		t.Fatalf("ProbeStorageReuse leaked secret value in JSON: %s", string(raw))
	}
	for _, action := range typed.Actions() {
		if verb := action.GetVerb(); verb != "get" && verb != "list" {
			t.Fatalf("ProbeStorageReuse performed non-read-only verb %q on %s", verb, action.GetResource().Resource)
		}
	}

	// 2. Missing storage namespace returns NamespaceExists=false and HFTokenSecretPresent=false.
	missingClient, _, _ := newFakeKubeClient()
	missingProbe, err := missingClient.ProbeStorageReuse(ctx, "", "gpuvortex-storage")
	if err != nil {
		t.Fatalf("ProbeStorageReuse missing ns: %v", err)
	}
	if missingProbe.NamespaceExists || missingProbe.AccessLevel != InventoryVerified || missingProbe.HFTokenSecretPresent == nil || *missingProbe.HFTokenSecretPresent || len(missingProbe.PVCs) != 0 || len(missingProbe.Warnings) != 0 {
		t.Fatalf("unexpected missing ns probe: %+v", missingProbe)
	}

	// 3. Existing namespace without HF token Secret reports HFTokenSecretPresent=false.
	noSecClient, _, _ := newFakeKubeClient(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-storage"}})
	noSecProbe, err := noSecClient.ProbeStorageReuse(ctx, "", "gpuvortex-storage")
	if err != nil {
		t.Fatalf("ProbeStorageReuse missing secret: %v", err)
	}
	if !noSecProbe.NamespaceExists || noSecProbe.AccessLevel != InventoryVerified || noSecProbe.HFTokenSecretPresent == nil || *noSecProbe.HFTokenSecretPresent {
		t.Fatalf("unexpected missing secret probe: %+v", noSecProbe)
	}

	// 4. 403 Forbidden on Secret check degrades only Secret to nil while keeping PVCs.
	sec403Client, sec403Typed, _ := newFakeKubeClient(
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "gpuvortex-storage"}},
		&corev1.PersistentVolumeClaim{
			ObjectMeta: metav1.ObjectMeta{Name: "reuse-pvc", Namespace: "gpuvortex-storage"},
			Spec: corev1.PersistentVolumeClaimSpec{
				AccessModes: []corev1.PersistentVolumeAccessMode{corev1.ReadWriteMany},
				Resources: corev1.VolumeResourceRequirements{
					Requests: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("50Gi")},
				},
			},
			Status: corev1.PersistentVolumeClaimStatus{Phase: corev1.ClaimBound},
		},
	)
	sec403Typed.PrependReactor("get", "secrets", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "secrets"}, defaultHFSecretName, errors.New("forbidden"))
	})
	sec403Probe, err := sec403Client.ProbeStorageReuse(ctx, "", "gpuvortex-storage")
	if err != nil {
		t.Fatalf("ProbeStorageReuse secret 403: %v", err)
	}
	if sec403Probe.AccessLevel != InventoryUnverified || sec403Probe.HFTokenSecretPresent != nil || len(sec403Probe.PVCs) != 1 || len(sec403Probe.Warnings) == 0 {
		t.Fatalf("unexpected secret 403 probe: %+v", sec403Probe)
	}
	sec403JSON, _ := json.Marshal(sec403Probe)
	if !strings.Contains(string(sec403JSON), `"hfTokenSecretPresent":null`) {
		t.Fatalf("expected explicit null hfTokenSecretPresent in JSON, got %s", string(sec403JSON))
	}

	// 5. 403 Forbidden on namespace, PVCs, and Secret degrades gracefully without error.
	all403Client, all403Typed, _ := newFakeKubeClient()
	all403Typed.PrependReactor("get", "namespaces", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "namespaces"}, "gpuvortex-storage", errors.New("forbidden"))
	})
	all403Typed.PrependReactor("list", "persistentvolumeclaims", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "persistentvolumeclaims"}, "", errors.New("forbidden"))
	})
	all403Typed.PrependReactor("get", "secrets", func(_ k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "secrets"}, defaultHFSecretName, errors.New("forbidden"))
	})
	all403Probe, err := all403Client.ProbeStorageReuse(ctx, "", "gpuvortex-storage")
	if err != nil {
		t.Fatalf("ProbeStorageReuse all 403: %v", err)
	}
	if all403Probe.AccessLevel != InventoryUnverified || all403Probe.HFTokenSecretPresent != nil || len(all403Probe.Warnings) < 3 {
		t.Fatalf("unexpected all 403 probe: %+v", all403Probe)
	}

	// 6. StubClient default fixture and override.
	stub := NewStubClient()
	stubProbe, err := stub.ProbeStorageReuse(ctx, "", "")
	if err != nil {
		t.Fatalf("StubClient.ProbeStorageReuse: %v", err)
	}
	if !stubProbe.NamespaceExists || stubProbe.AccessLevel != InventoryVerified || stubProbe.HFTokenSecretPresent == nil || !*stubProbe.HFTokenSecretPresent || len(stubProbe.PVCs) == 0 {
		t.Fatalf("unexpected stub storage reuse fixture: %+v", stubProbe)
	}
	stub.SetStorageReuseProbeResult(StorageReuseProbe{
		Namespace:       "custom-storage",
		NamespaceExists: false,
		AccessLevel:     InventoryUnverified,
		Warnings:        []string{"custom warning"},
	}, nil)
	overrideProbe, err := stub.ProbeStorageReuse(ctx, "", "")
	if err != nil || overrideProbe.Namespace != "custom-storage" || overrideProbe.AccessLevel != InventoryUnverified || len(overrideProbe.Warnings) != 1 {
		t.Fatalf("unexpected stub override probe: %+v err=%v", overrideProbe, err)
	}
}

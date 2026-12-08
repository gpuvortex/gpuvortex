// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package k8s

import (
	"context"
	"strings"
	"testing"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/version"
	fakediscovery "k8s.io/client-go/discovery/fake"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	kubefake "k8s.io/client-go/kubernetes/fake"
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

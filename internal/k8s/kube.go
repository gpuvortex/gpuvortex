// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package k8s

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/redact"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/yaml"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/client-go/dynamic"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
)

const (
	nvidiaGPUResource   = corev1.ResourceName("nvidia.com/gpu")
	dynamoSystemNS      = "dynamo-system"
	managedByLabelKey   = "app.kubernetes.io/managed-by"
	managedByLabelValue = "gpuvortex"
)

// DynamoGraphDeploymentGVR is the GroupVersionResource for NVIDIA Dynamo inference graphs.
var DynamoGraphDeploymentGVR = schema.GroupVersionResource{
	Group:    "nvidia.com",
	Version:  "v1beta1",
	Resource: "dynamographdeployments",
}

var protectedNamespaces = map[string]struct{}{
	"default":           {},
	"kube-system":       {},
	"kube-public":       {},
	"kube-node-lease":   {},
	"gpuvortex-system":  {},
	"gpuvortex-storage": {},
}

// ClientBundle pairs typed and dynamic Kubernetes clients for one target cluster.
type ClientBundle struct {
	Typed   kubernetes.Interface
	Dynamic dynamic.Interface
}

// ClientFactory builds a ClientBundle for an optional inline kubeconfig string.
type ClientFactory func(kubeconfig string) (ClientBundle, error)

// KubeClient implements ClusterClient against live Kubernetes clusters via client-go.
type KubeClient struct {
	defaultKubeconfig string
	namespacePrefix   string
	storageNamespace  string
	factory           ClientFactory

	mu      sync.RWMutex
	bundles map[string]ClientBundle
}

// NewKubeClient creates a live ClusterClient using defaultKubeconfig, KUBECONFIG, ~/.kube/config, or in-cluster config.
func NewKubeClient(defaultKubeconfig, namespacePrefix, storageNamespace string) *KubeClient {
	if namespacePrefix == "" {
		namespacePrefix = "gpuvortex-run-"
	}
	if storageNamespace == "" {
		storageNamespace = "gpuvortex-storage"
	}
	c := &KubeClient{
		defaultKubeconfig: strings.TrimSpace(defaultKubeconfig),
		namespacePrefix:   namespacePrefix,
		storageNamespace:  storageNamespace,
		bundles:           make(map[string]ClientBundle),
	}
	c.factory = c.buildClientBundle
	return c
}

// NewKubeClientWithFactory constructs a KubeClient with a custom ClientFactory (used in tests).
func NewKubeClientWithFactory(namespacePrefix, storageNamespace string, factory ClientFactory) *KubeClient {
	if namespacePrefix == "" {
		namespacePrefix = "gpuvortex-run-"
	}
	if storageNamespace == "" {
		storageNamespace = "gpuvortex-storage"
	}
	return &KubeClient{
		namespacePrefix:  namespacePrefix,
		storageNamespace: storageNamespace,
		factory:          factory,
		bundles:          make(map[string]ClientBundle),
	}
}

func (c *KubeClient) clientsFor(kubeconfig string) (ClientBundle, error) {
	trimmed := strings.TrimSpace(kubeconfig)
	key := "default"
	if trimmed != "" {
		sum := sha256.Sum256([]byte(trimmed))
		key = hex.EncodeToString(sum[:])
	}

	c.mu.RLock()
	bundle, ok := c.bundles[key]
	c.mu.RUnlock()
	if ok {
		return bundle, nil
	}

	bundle, err := c.factory(trimmed)
	if err != nil {
		return ClientBundle{}, err
	}

	c.mu.Lock()
	c.bundles[key] = bundle
	c.mu.Unlock()
	return bundle, nil
}

func (c *KubeClient) buildClientBundle(inlineKubeconfig string) (ClientBundle, error) {
	cfg, err := c.resolveRESTConfig(inlineKubeconfig)
	if err != nil {
		return ClientBundle{}, err
	}
	typed, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		return ClientBundle{}, fmt.Errorf("create kubernetes clientset: %w", err)
	}
	dyn, err := dynamic.NewForConfig(cfg)
	if err != nil {
		return ClientBundle{}, fmt.Errorf("create dynamic client: %w", err)
	}
	return ClientBundle{Typed: typed, Dynamic: dyn}, nil
}

func (c *KubeClient) resolveRESTConfig(inlineKubeconfig string) (*rest.Config, error) {
	if inlineKubeconfig != "" {
		cfg, err := clientcmd.RESTConfigFromKubeConfig([]byte(inlineKubeconfig))
		if err != nil {
			return nil, fmt.Errorf("parse inline kubeconfig: %w", err)
		}
		return cfg, nil
	}
	if c.defaultKubeconfig != "" {
		cfg, err := clientcmd.BuildConfigFromFlags("", c.defaultKubeconfig)
		if err != nil {
			return nil, fmt.Errorf("load kubeconfig %q: %w", c.defaultKubeconfig, err)
		}
		return cfg, nil
	}
	if envPath := strings.TrimSpace(os.Getenv("KUBECONFIG")); envPath != "" {
		cfg, err := clientcmd.BuildConfigFromFlags("", envPath)
		if err != nil {
			return nil, fmt.Errorf("load KUBECONFIG %q: %w", envPath, err)
		}
		return cfg, nil
	}
	if cfg, err := rest.InClusterConfig(); err == nil {
		return cfg, nil
	}
	if home, err := os.UserHomeDir(); err == nil {
		candidate := filepath.Join(home, ".kube", "config")
		if _, statErr := os.Stat(candidate); statErr == nil {
			cfg, err := clientcmd.BuildConfigFromFlags("", candidate)
			if err != nil {
				return nil, fmt.Errorf("load default kubeconfig %q: %w", candidate, err)
			}
			return cfg, nil
		}
	}
	return nil, errors.New("no kubernetes configuration found (provide inline kubeconfig, --kubeconfig, KUBECONFIG, ~/.kube/config, or run in-cluster)")
}

func wrapKubeError(op string, err error) error {
	if apierrors.IsForbidden(err) {
		return fmt.Errorf("%s: %w: %w", op, ErrForbidden, err)
	}
	return fmt.Errorf("%s: %w", op, err)
}

func (c *KubeClient) CheckConnectivity(ctx context.Context, kubeconfig string) (ClusterHealth, error) {
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return ClusterHealth{}, err
	}
	ver, err := bundle.Typed.Discovery().ServerVersion()
	if err != nil {
		return ClusterHealth{}, fmt.Errorf("kubernetes server version check: %w", err)
	}
	nodes, err := bundle.Typed.CoreV1().Nodes().List(ctx, metav1.ListOptions{})
	if err != nil {
		if IsForbiddenError(err) {
			return ClusterHealth{
				Healthy:    true,
				Version:    ver.GitVersion,
				NodeCount:  0,
				ReadyNodes: 0,
				Message:    fmt.Sprintf("connected (%s, node inventory restricted by RBAC)", ver.GitVersion),
			}, nil
		}
		return ClusterHealth{}, wrapKubeError("list nodes", err)
	}
	readyNodes := 0
	for _, n := range nodes.Items {
		if isNodeReady(n) {
			readyNodes++
		}
	}
	return ClusterHealth{
		Healthy:    true,
		Version:    ver.GitVersion,
		NodeCount:  len(nodes.Items),
		ReadyNodes: readyNodes,
		Message:    fmt.Sprintf("connected (%s, %d/%d nodes ready)", ver.GitVersion, readyNodes, len(nodes.Items)),
	}, nil
}

func (c *KubeClient) DiscoverGPUs(ctx context.Context, target ClusterTarget) ([]GPUGroup, error) {
	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return nil, err
	}
	nodes, err := bundle.Typed.CoreV1().Nodes().List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, wrapKubeError("list cluster nodes", err)
	}

	nodeCount := 0
	totalCap := 0
	totalAlloc := 0
	for _, n := range nodes.Items {
		capQty := n.Status.Capacity[nvidiaGPUResource]
		allocQty := n.Status.Allocatable[nvidiaGPUResource]
		capVal := int(capQty.Value())
		allocVal := int(allocQty.Value())
		if capVal == 0 && allocVal == 0 {
			continue
		}
		if capVal == 0 {
			capVal = allocVal
		}
		nodeCount++
		totalCap += capVal
		totalAlloc += allocVal
	}

	if nodeCount == 0 {
		return []GPUGroup{}, nil
	}
	return []GPUGroup{
		{
			Vendor:          "nvidia",
			ResourceName:    string(nvidiaGPUResource),
			NodeCount:       nodeCount,
			TotalGPUs:       totalCap,
			AllocatableGPUs: totalAlloc,
		},
	}, nil
}

func (c *KubeClient) ListRuntimeClasses(ctx context.Context, kubeconfig string) ([]string, error) {
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return nil, err
	}
	list, err := bundle.Typed.NodeV1().RuntimeClasses().List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, wrapKubeError("list runtimeclasses", err)
	}
	names := make([]string, 0, len(list.Items))
	for _, item := range list.Items {
		if strings.TrimSpace(item.Name) != "" {
			names = append(names, item.Name)
		}
	}
	sort.Strings(names)
	return names, nil
}

func (c *KubeClient) InspectNodes(ctx context.Context, kubeconfig string) ([]NodeInfo, ClusterNodeSummary, error) {
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return nil, ClusterNodeSummary{}, err
	}
	nodeList, err := bundle.Typed.CoreV1().Nodes().List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, ClusterNodeSummary{}, wrapKubeError("list cluster nodes", err)
	}

	items := make([]corev1.Node, len(nodeList.Items))
	copy(items, nodeList.Items)
	sort.Slice(items, func(i, j int) bool {
		return items[i].Name < items[j].Name
	})

	nodes := make([]NodeInfo, 0, len(items))
	for _, n := range items {
		ready := isNodeReady(n)
		pressures := extractPressureConditions(n)
		capQty := n.Status.Capacity[nvidiaGPUResource]
		allocQty := n.Status.Allocatable[nvidiaGPUResource]
		capVal := int(capQty.Value())
		allocVal := int(allocQty.Value())
		if capVal == 0 && allocVal > 0 {
			capVal = allocVal
		}
		allTaints, staticTaints, conditionTaints, blockingTaints := classifyNodeTaints(n.Spec.Taints)
		schedulable := ready && !n.Spec.Unschedulable && len(pressures) == 0 && len(blockingTaints) == 0

		nodes = append(nodes, NodeInfo{
			Name:               n.Name,
			Ready:              ready,
			Schedulable:        schedulable,
			GPUSku:             extractGPUSKU(n.Labels),
			GPUCount:           capVal,
			AllocatableGPUs:    allocVal,
			PressureConditions: pressures,
			Taints:             allTaints,
			StaticTaints:       staticTaints,
			ConditionTaints:    conditionTaints,
			BlockingTaints:     blockingTaints,
		})
	}

	rcs, rcStatus, rcWarnings := c.probeRuntimeClasses(ctx, kubeconfig)
	summary := summarizeNodes(nodes, rcs, rcStatus, rcWarnings)
	return nodes, summary, nil
}

func (c *KubeClient) CheckPlacementPreflight(ctx context.Context, kubeconfig string, req PlacementPreflightRequest) (PlacementPreflightResult, error) {
	nodes, summary, err := c.InspectNodes(ctx, kubeconfig)
	if err != nil {
		if IsForbiddenError(err) {
			rcs, rcStatus, warnings := c.probeRuntimeClasses(ctx, kubeconfig)
			resolvedRC, rcWarnings := resolveRuntimeClass(req.RuntimeClassName, rcs, rcStatus)
			allWarnings := append([]string{"node inventory unverified due to Kubernetes RBAC 403 Forbidden"}, warnings...)
			allWarnings = append(allWarnings, rcWarnings...)
			return PlacementPreflightResult{
				TotalNodes:            0,
				HealthyNodes:          0,
				SchedulableGPUNodes:   0,
				FitsNow:               nil,
				FitReason:             "node inventory unverified due to Kubernetes RBAC 403 Forbidden; skipping placement gate",
				AggregateCapacityFits: nil,
				InventoryLevel:        InventoryUnverified,
				AutoTolerations:       []NodeTaint{},
				ResolvedRuntimeClass:  resolvedRC,
				NodeDiagnostics:       []NodeInfo{},
				Warnings:              uniqueStrings(allWarnings),
			}, nil
		}
		return PlacementPreflightResult{}, err
	}
	return evaluatePlacementPreflight(nodes, summary, req), nil
}

func (c *KubeClient) probeRuntimeClasses(ctx context.Context, kubeconfig string) ([]string, string, []string) {
	rcs, err := c.ListRuntimeClasses(ctx, kubeconfig)
	if err == nil {
		return rcs, InventoryVerified, nil
	}
	if IsForbiddenError(err) {
		return []string{}, InventoryUnverified, []string{"RuntimeClass discovery restricted by Kubernetes RBAC (403 Forbidden)"}
	}
	if apierrors.IsNotFound(err) {
		return []string{}, InventoryVerified, nil
	}
	return []string{}, InventoryUnverified, []string{fmt.Sprintf("RuntimeClass discovery unavailable: %v", err)}
}

func (c *KubeClient) GetDynamoPlatformStatus(ctx context.Context, target ClusterTarget) (DynamoPlatformStatus, error) {
	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return DynamoPlatformStatus{}, err
	}

	status := DynamoPlatformStatus{
		Namespace: dynamoSystemNS,
		Version:   "unknown",
	}

	crdRegistered := false
	if apiList, err := bundle.Typed.Discovery().ServerResourcesForGroupVersion("nvidia.com/v1beta1"); err == nil && apiList != nil {
		for _, res := range apiList.APIResources {
			if res.Name == "dynamographdeployments" || res.Kind == "DynamoGraphDeployment" {
				crdRegistered = true
				break
			}
		}
	}

	_, nsErr := bundle.Typed.CoreV1().Namespaces().Get(ctx, dynamoSystemNS, metav1.GetOptions{})
	if apierrors.IsNotFound(nsErr) {
		status.Installed = crdRegistered
		if crdRegistered {
			status.Message = "DynamoGraphDeployment CRD registered, dynamo-system namespace not found"
		} else {
			status.Message = "dynamo-system namespace not found"
		}
		return status, nil
	}
	if nsErr != nil {
		return DynamoPlatformStatus{}, fmt.Errorf("inspect %s namespace: %w", dynamoSystemNS, nsErr)
	}

	deps, err := bundle.Typed.AppsV1().Deployments(dynamoSystemNS).List(ctx, metav1.ListOptions{})
	if err != nil {
		return DynamoPlatformStatus{}, fmt.Errorf("list deployments in %s: %w", dynamoSystemNS, err)
	}

	operatorReady := false
	for _, d := range deps.Items {
		lower := strings.ToLower(d.Name)
		ready := d.Status.AvailableReplicas > 0 || d.Status.ReadyReplicas > 0
		if strings.Contains(lower, "dynamo") || strings.Contains(lower, "operator") {
			status.Installed = true
			if ready {
				operatorReady = true
			}
			for _, ctr := range d.Spec.Template.Spec.Containers {
				if v := extractImageTag(ctr.Image); v != "" {
					status.Version = v
					break
				}
			}
		}
		if strings.Contains(lower, "grove") && ready {
			status.GroveReady = true
		}
		if strings.Contains(lower, "kai") && (ready || (d.Spec.Replicas != nil && *d.Spec.Replicas > 0)) {
			status.KaiEnabled = true
		}
	}

	if crdRegistered {
		status.Installed = true
	}

	switch {
	case status.Installed && operatorReady:
		status.Message = "dynamo-platform ready"
	case status.Installed:
		status.Message = "dynamo-platform installed (operator replicas not ready)"
	default:
		status.Message = "dynamo-system present, operator deployment not found"
	}
	return status, nil
}

func (c *KubeClient) EnsureNamespace(ctx context.Context, target ClusterTarget, namespace string, labels map[string]string) error {
	nsName := strings.TrimSpace(namespace)
	if nsName == "" {
		return errors.New("namespace is required")
	}
	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return err
	}

	_, err = bundle.Typed.CoreV1().Namespaces().Get(ctx, nsName, metav1.GetOptions{})
	if err == nil {
		return nil
	}
	if !apierrors.IsNotFound(err) {
		return fmt.Errorf("get namespace %q: %w", nsName, err)
	}

	mergedLabels := map[string]string{
		managedByLabelKey: managedByLabelValue,
	}
	for k, v := range labels {
		mergedLabels[k] = v
	}

	nsObj := &corev1.Namespace{
		ObjectMeta: metav1.ObjectMeta{
			Name:   nsName,
			Labels: mergedLabels,
		},
	}
	if _, err := bundle.Typed.CoreV1().Namespaces().Create(ctx, nsObj, metav1.CreateOptions{}); err != nil && !apierrors.IsAlreadyExists(err) {
		return fmt.Errorf("create namespace %q: %w", nsName, err)
	}
	return nil
}

func (c *KubeClient) DeleteNamespace(ctx context.Context, target ClusterTarget, namespace string) error {
	nsName := strings.TrimSpace(namespace)
	if nsName == "" {
		return errors.New("namespace is required")
	}
	if err := c.validateWorkloadNamespace(nsName); err != nil {
		return err
	}
	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return err
	}
	err = bundle.Typed.CoreV1().Namespaces().Delete(ctx, nsName, metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return fmt.Errorf("delete namespace %q: %w", nsName, err)
	}
	return nil
}

func (c *KubeClient) ApplyManifest(ctx context.Context, target ClusterTarget, namespace, manifest string) error {
	nsName := strings.TrimSpace(namespace)
	if err := c.validateWorkloadNamespace(nsName); err != nil {
		return err
	}
	obj, err := decodeDynamoManifest(manifest)
	if err != nil {
		return err
	}
	obj.SetNamespace(nsName)
	if obj.GetName() == "" {
		obj.SetName("dynamo")
	}

	if err := c.EnsureNamespace(ctx, target, nsName, map[string]string{
		"gpuvortex.ai/domain": "inference",
	}); err != nil {
		return err
	}

	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return err
	}

	resClient := bundle.Dynamic.Resource(DynamoGraphDeploymentGVR).Namespace(nsName)
	existing, err := resClient.Get(ctx, obj.GetName(), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		if _, err := resClient.Create(ctx, obj, metav1.CreateOptions{}); err != nil {
			return fmt.Errorf("create DynamoGraphDeployment %s/%s: %w", nsName, obj.GetName(), err)
		}
		return nil
	}
	if err != nil {
		return fmt.Errorf("get DynamoGraphDeployment %s/%s: %w", nsName, obj.GetName(), err)
	}

	obj.SetResourceVersion(existing.GetResourceVersion())
	if _, err := resClient.Update(ctx, obj, metav1.UpdateOptions{}); err != nil {
		return fmt.Errorf("update DynamoGraphDeployment %s/%s: %w", nsName, obj.GetName(), err)
	}
	return nil
}

func (c *KubeClient) GetDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) (DynamoDeploymentStatus, error) {
	if name == "" {
		name = "dynamo"
	}
	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return DynamoDeploymentStatus{}, err
	}
	obj, err := bundle.Dynamic.Resource(DynamoGraphDeploymentGVR).Namespace(namespace).Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		return DynamoDeploymentStatus{}, wrapKubeError("get DynamoGraphDeployment "+namespace+"/"+name, err)
	}
	st := extractDynamoDeploymentStatus(obj)
	st.Manifest = canonicalManifestJSON(obj)
	return st, nil
}

func (c *KubeClient) PatchDynamoDeployment(ctx context.Context, kubeconfig, namespace, name string, manifestJSON []byte) (string, error) {
	nsName := strings.TrimSpace(namespace)
	if err := c.validateWorkloadNamespace(nsName); err != nil {
		return "", err
	}
	if strings.TrimSpace(name) == "" {
		name = "dynamo"
	}
	obj, err := decodeDynamoManifest(string(manifestJSON))
	if err != nil {
		return "", err
	}
	obj.SetNamespace(nsName)
	obj.SetName(name)
	canonicalBytes := []byte(canonicalManifestJSON(obj))

	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return "", err
	}
	updated, err := bundle.Dynamic.Resource(DynamoGraphDeploymentGVR).Namespace(nsName).Patch(
		ctx,
		name,
		types.MergePatchType,
		canonicalBytes,
		metav1.PatchOptions{},
	)
	if err != nil {
		return "", wrapKubeError("patch DynamoGraphDeployment "+nsName+"/"+name, err)
	}
	return canonicalManifestJSON(updated), nil
}

func (c *KubeClient) ListPods(ctx context.Context, kubeconfig, namespace string) ([]PodDiagnostic, error) {
	nsName := strings.TrimSpace(namespace)
	if nsName == "" {
		return nil, errors.New("namespace is required")
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return nil, err
	}
	podList, err := bundle.Typed.CoreV1().Pods(nsName).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, wrapKubeError("list pods", err)
	}

	items := make([]corev1.Pod, len(podList.Items))
	copy(items, podList.Items)
	sort.Slice(items, func(i, j int) bool {
		return items[i].Name < items[j].Name
	})

	out := make([]PodDiagnostic, 0, len(items))
	for _, pod := range items {
		containers := make([]ContainerDiagnostic, 0, len(pod.Status.InitContainerStatuses)+len(pod.Status.ContainerStatuses))
		var restarts int32
		for _, cs := range pod.Status.InitContainerStatuses {
			cd := convertContainerStatus(cs)
			restarts += cd.RestartCount
			containers = append(containers, cd)
		}
		for _, cs := range pod.Status.ContainerStatuses {
			cd := convertContainerStatus(cs)
			restarts += cd.RestartCount
			containers = append(containers, cd)
		}

		conditions := make([]PodCondition, 0, len(pod.Status.Conditions))
		ready := false
		for _, cond := range pod.Status.Conditions {
			if cond.Type == corev1.PodReady && cond.Status == corev1.ConditionTrue {
				ready = true
			}
			conditions = append(conditions, PodCondition{
				Type:    string(cond.Type),
				Status:  string(cond.Status),
				Reason:  cond.Reason,
				Message: redact.Sanitize(cond.Message),
			})
		}

		out = append(out, PodDiagnostic{
			Name:         pod.Name,
			Namespace:    pod.Namespace,
			Role:         inferPodRole(pod),
			Phase:        string(pod.Status.Phase),
			Ready:        ready,
			RestartCount: restarts,
			NodeName:     pod.Spec.NodeName,
			Containers:   containers,
			Conditions:   conditions,
			CreatedAt:    pod.CreationTimestamp.Time.UTC(),
		})
	}
	return out, nil
}

func (c *KubeClient) ListEvents(ctx context.Context, kubeconfig, namespace string) ([]ClusterEvent, error) {
	nsName := strings.TrimSpace(namespace)
	if nsName == "" {
		return nil, errors.New("namespace is required")
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return nil, err
	}
	evList, err := bundle.Typed.CoreV1().Events(nsName).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, wrapKubeError("list events", err)
	}

	out := make([]ClusterEvent, 0, len(evList.Items))
	for _, ev := range evList.Items {
		evType := strings.TrimSpace(ev.Type)
		if evType == "" {
			evType = "Normal"
		}
		count := ev.Count
		if count == 0 && ev.Series != nil && ev.Series.Count > 0 {
			count = ev.Series.Count
		}
		if count <= 0 {
			count = 1
		}
		firstSeen := resolveEventFirstTime(ev)
		lastSeen := resolveEventLastTime(ev, firstSeen)
		out = append(out, ClusterEvent{
			Type:         evType,
			Reason:       ev.Reason,
			Message:      redact.Sanitize(ev.Message),
			InvolvedKind: ev.InvolvedObject.Kind,
			InvolvedName: ev.InvolvedObject.Name,
			Count:        count,
			FirstSeen:    firstSeen,
			LastSeen:     lastSeen,
		})
	}

	sort.Slice(out, func(i, j int) bool {
		if !out[i].LastSeen.Equal(out[j].LastSeen) {
			return out[i].LastSeen.After(out[j].LastSeen)
		}
		wi := strings.EqualFold(out[i].Type, "Warning")
		wj := strings.EqualFold(out[j].Type, "Warning")
		if wi != wj {
			return wi
		}
		if out[i].Reason != out[j].Reason {
			return out[i].Reason < out[j].Reason
		}
		if out[i].InvolvedName != out[j].InvolvedName {
			return out[i].InvolvedName < out[j].InvolvedName
		}
		return out[i].Message < out[j].Message
	})
	return out, nil
}

func (c *KubeClient) GetPodLogs(ctx context.Context, kubeconfig, namespace, podName, container string, tailLines, limitBytes int64) (PodLogResponse, error) {
	nsName := strings.TrimSpace(namespace)
	pod := strings.TrimSpace(podName)
	if nsName == "" || pod == "" {
		return PodLogResponse{}, errors.New("namespace and podName are required")
	}
	ctr := strings.TrimSpace(container)
	tail, limit := normalizeLogLimits(tailLines, limitBytes)

	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return PodLogResponse{}, err
	}

	opts := &corev1.PodLogOptions{
		Container:  ctr,
		TailLines:  &tail,
		LimitBytes: &limit,
	}
	stream, err := bundle.Typed.CoreV1().Pods(nsName).GetLogs(pod, opts).Stream(ctx)
	if err != nil {
		return PodLogResponse{}, wrapKubeError("get pod logs", err)
	}
	defer stream.Close()

	raw, err := io.ReadAll(io.LimitReader(stream, limit+1))
	if err != nil {
		return PodLogResponse{}, wrapKubeError("read pod logs", err)
	}

	truncated := false
	if int64(len(raw)) > limit {
		raw = raw[:limit]
		truncated = true
	} else if int64(len(raw)) == limit {
		truncated = true
	}

	sanitized := redact.Sanitize(string(raw))
	content, cutPostRedact := truncateUTF8(sanitized, int(limit))
	if cutPostRedact {
		truncated = true
	}

	return PodLogResponse{
		PodName:       pod,
		Container:     ctr,
		Content:       content,
		Bytes:         len(content),
		Truncated:     truncated,
		UntrustedText: true,
	}, nil
}

func (c *KubeClient) WatchDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) (<-chan DynamoDeploymentStatus, error) {
	if name == "" {
		name = "dynamo"
	}
	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return nil, err
	}
	watcher, err := bundle.Dynamic.Resource(DynamoGraphDeploymentGVR).Namespace(namespace).Watch(ctx, metav1.ListOptions{
		FieldSelector: "metadata.name=" + name,
	})
	if err != nil {
		return nil, fmt.Errorf("watch DynamoGraphDeployment %s/%s: %w", namespace, name, err)
	}

	out := make(chan DynamoDeploymentStatus, 8)
	go func() {
		defer close(out)
		defer watcher.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case ev, ok := <-watcher.ResultChan():
				if !ok {
					return
				}
				obj, ok := ev.Object.(*unstructured.Unstructured)
				if !ok {
					continue
				}
				if ev.Type == watch.Deleted {
					st := DynamoDeploymentStatus{
						Name:      obj.GetName(),
						Namespace: obj.GetNamespace(),
						Phase:     "deleted",
						Ready:     false,
						Message:   "DynamoGraphDeployment deleted",
					}
					select {
					case out <- st:
					case <-ctx.Done():
						return
					}
					continue
				}
				st := extractDynamoDeploymentStatus(obj)
				select {
				case out <- st:
				case <-ctx.Done():
					return
				}
			}
		}
	}()
	return out, nil
}

func (c *KubeClient) DeleteDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) error {
	if name == "" {
		name = "dynamo"
	}
	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return err
	}
	err = bundle.Dynamic.Resource(DynamoGraphDeploymentGVR).Namespace(namespace).Delete(ctx, name, metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return fmt.Errorf("delete DynamoGraphDeployment %s/%s: %w", namespace, name, err)
	}
	return nil
}

func (c *KubeClient) EnsurePVC(ctx context.Context, target ClusterTarget, req PVCRequest) error {
	ns := strings.TrimSpace(req.Namespace)
	if ns == "" {
		ns = c.storageNamespace
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return errors.New("pvc name is required")
	}
	capStr := strings.TrimSpace(req.Capacity)
	if capStr == "" {
		capStr = "100Gi"
	}
	qty, err := resource.ParseQuantity(capStr)
	if err != nil {
		return fmt.Errorf("invalid pvc capacity %q: %w", capStr, err)
	}

	if err := c.EnsureNamespace(ctx, target, ns, map[string]string{
		"gpuvortex.ai/domain": "storage",
	}); err != nil {
		return err
	}

	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return err
	}

	pvcClient := bundle.Typed.CoreV1().PersistentVolumeClaims(ns)
	if _, err := pvcClient.Get(ctx, name, metav1.GetOptions{}); err == nil {
		return nil
	} else if !apierrors.IsNotFound(err) {
		return fmt.Errorf("get pvc %s/%s: %w", ns, name, err)
	}

	accessMode := corev1.ReadWriteOnce
	if req.Kind == "nfs" {
		accessMode = corev1.ReadWriteMany
	}

	labels := map[string]string{
		managedByLabelKey: managedByLabelValue,
	}
	if req.Kind != "" {
		labels["gpuvortex.ai/volume-kind"] = req.Kind
	}
	for k, v := range req.Labels {
		labels[k] = v
	}

	pvc := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: ns,
			Labels:    labels,
		},
		Spec: corev1.PersistentVolumeClaimSpec{
			AccessModes: []corev1.PersistentVolumeAccessMode{accessMode},
			Resources: corev1.VolumeResourceRequirements{
				Requests: corev1.ResourceList{
					corev1.ResourceStorage: qty,
				},
			},
		},
	}
	if _, err := pvcClient.Create(ctx, pvc, metav1.CreateOptions{}); err != nil && !apierrors.IsAlreadyExists(err) {
		return fmt.Errorf("create pvc %s/%s: %w", ns, name, err)
	}
	return nil
}

func (c *KubeClient) DeletePVC(ctx context.Context, target ClusterTarget, namespace, name string) error {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = c.storageNamespace
	}
	name = strings.TrimSpace(name)
	if name == "" {
		return errors.New("pvc name is required")
	}
	bundle, err := c.clientsFor(target.Kubeconfig)
	if err != nil {
		return err
	}
	err = bundle.Typed.CoreV1().PersistentVolumeClaims(ns).Delete(ctx, name, metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return fmt.Errorf("delete pvc %s/%s: %w", ns, name, err)
	}
	return nil
}

func (c *KubeClient) validateWorkloadNamespace(namespace string) error {
	if namespace == "" {
		return errors.New("namespace is required")
	}
	if _, protected := protectedNamespaces[namespace]; protected || namespace == c.storageNamespace {
		return fmt.Errorf("refusing to mutate protected namespace %q", namespace)
	}
	if !strings.HasPrefix(namespace, c.namespacePrefix) {
		return fmt.Errorf("workload namespace %q must have prefix %q", namespace, c.namespacePrefix)
	}
	return nil
}

func decodeDynamoManifest(manifest string) (*unstructured.Unstructured, error) {
	jsonBytes, err := yaml.ToJSON([]byte(manifest))
	if err != nil {
		return nil, fmt.Errorf("decode manifest: %w", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(jsonBytes, &raw); err != nil {
		return nil, fmt.Errorf("parse manifest json: %w", err)
	}
	obj := &unstructured.Unstructured{Object: raw}
	gvk := obj.GroupVersionKind()
	if gvk.Group != "nvidia.com" || gvk.Version != "v1beta1" || gvk.Kind != "DynamoGraphDeployment" {
		return nil, fmt.Errorf("expected nvidia.com/v1beta1 DynamoGraphDeployment, got %s", gvk.String())
	}
	return obj, nil
}

func extractDynamoDeploymentStatus(obj *unstructured.Unstructured) DynamoDeploymentStatus {
	st := DynamoDeploymentStatus{
		Name:      obj.GetName(),
		Namespace: obj.GetNamespace(),
		Phase:     "provisioning",
	}

	phase, found, _ := unstructured.NestedString(obj.Object, "status", "phase")
	if !found || phase == "" {
		phase, found, _ = unstructured.NestedString(obj.Object, "status", "state")
	}
	if found && phase != "" {
		st.Phase = strings.ToLower(phase)
	}

	conditions, found, _ := unstructured.NestedSlice(obj.Object, "status", "conditions")
	if found {
		for _, item := range conditions {
			cond, ok := item.(map[string]any)
			if !ok {
				continue
			}
			condType, _ := cond["type"].(string)
			condStatus, _ := cond["status"].(string)
			condMsg, _ := cond["message"].(string)
			if strings.EqualFold(condType, "Ready") {
				if strings.EqualFold(condStatus, "True") {
					st.Ready = true
					if st.Phase == "provisioning" {
						st.Phase = "ready"
					}
				}
				if condMsg != "" {
					st.Message = condMsg
				}
				break
			}
		}
	}

	if st.Phase == "ready" || st.Phase == "running" {
		st.Ready = true
	}
	if st.Message == "" {
		st.Message = "DynamoGraphDeployment " + st.Phase
	}
	return st
}

var gpuSKULabels = []string{
	"nvidia.com/gpu.product",
	"nvidia.com/gpu.family",
	"gpu.nvidia.com/class",
	"cloud.google.com/gke-accelerator",
	"karpenter.k8s.aws/instance-gpu-name",
	"accelerator",
}

var pressureConditionTypes = []corev1.NodeConditionType{
	corev1.NodeDiskPressure,
	corev1.NodeMemoryPressure,
	corev1.NodePIDPressure,
	corev1.NodeNetworkUnavailable,
}

func isNodeReady(n corev1.Node) bool {
	for _, cond := range n.Status.Conditions {
		if cond.Type == corev1.NodeReady {
			return cond.Status == corev1.ConditionTrue
		}
	}
	return false
}

func extractPressureConditions(n corev1.Node) []string {
	statusByType := make(map[corev1.NodeConditionType]corev1.ConditionStatus, len(n.Status.Conditions))
	for _, cond := range n.Status.Conditions {
		statusByType[cond.Type] = cond.Status
	}
	pressures := make([]string, 0)
	for _, ct := range pressureConditionTypes {
		if statusByType[ct] == corev1.ConditionTrue {
			pressures = append(pressures, string(ct))
		}
	}
	return pressures
}

func extractGPUSKU(labels map[string]string) string {
	for _, key := range gpuSKULabels {
		if val := strings.TrimSpace(labels[key]); val != "" {
			return val
		}
	}
	return ""
}

func classifyNodeTaints(taints []corev1.Taint) (all, static, condition, blocking []NodeTaint) {
	all = make([]NodeTaint, 0, len(taints))
	static = make([]NodeTaint, 0)
	condition = make([]NodeTaint, 0)
	blocking = make([]NodeTaint, 0)

	for _, t := range taints {
		nt := NodeTaint{
			Key:    t.Key,
			Value:  t.Value,
			Effect: string(t.Effect),
		}
		all = append(all, nt)
		switch {
		case IsKubeletConditionTaintKey(nt.Key):
			condition = append(condition, nt)
			blocking = append(blocking, nt)
		case nt.Effect == string(corev1.TaintEffectNoExecute):
			blocking = append(blocking, nt)
		case nt.Effect == string(corev1.TaintEffectNoSchedule) || nt.Effect == string(corev1.TaintEffectPreferNoSchedule):
			static = append(static, nt)
		default:
			blocking = append(blocking, nt)
		}
	}
	sortTaints(all)
	sortTaints(static)
	sortTaints(condition)
	sortTaints(blocking)
	return all, static, condition, blocking
}

func extractImageTag(image string) string {
	idx := strings.LastIndex(image, ":")
	if idx == -1 || idx == len(image)-1 {
		return ""
	}
	tag := image[idx+1:]
	if strings.Contains(tag, "/") {
		return ""
	}
	if !strings.HasPrefix(tag, "v") {
		return "v" + tag
	}
	return tag
}

func canonicalManifestJSON(obj *unstructured.Unstructured) string {
	if obj == nil || obj.Object == nil {
		return ""
	}
	cp := obj.DeepCopy()
	delete(cp.Object, "status")
	if meta, ok := cp.Object["metadata"].(map[string]any); ok {
		for _, k := range []string{"managedFields", "resourceVersion", "uid", "creationTimestamp", "generation", "selfLink"} {
			delete(meta, k)
		}
	}
	raw, err := json.MarshalIndent(cp.Object, "", "  ")
	if err != nil {
		return ""
	}
	return string(raw) + "\n"
}

func inferPodRole(pod corev1.Pod) string {
	labelKeys := []string{
		"nvidia.com/dynamo-component-type",
		"nvidia.com/dynamo-component",
		"dynamo.nvidia.com/component",
		"app.kubernetes.io/component",
		"gpuvortex.ai/role",
		"role",
	}
	for _, key := range labelKeys {
		if val := strings.ToLower(strings.TrimSpace(pod.Labels[key])); val != "" {
			return val
		}
	}
	name := strings.ToLower(pod.Name)
	for _, candidate := range []string{"prefill", "decode", "frontend", "worker"} {
		if strings.Contains(name, candidate) {
			return candidate
		}
	}
	return "workload"
}

func convertContainerStatus(cs corev1.ContainerStatus) ContainerDiagnostic {
	cd := ContainerDiagnostic{
		Name:         cs.Name,
		Ready:        cs.Ready,
		State:        "waiting",
		RestartCount: cs.RestartCount,
	}
	switch {
	case cs.State.Running != nil:
		cd.State = "running"
	case cs.State.Terminated != nil:
		cd.State = "terminated"
		cd.Reason = cs.State.Terminated.Reason
		cd.Message = redact.Sanitize(cs.State.Terminated.Message)
		cd.ExitCode = cs.State.Terminated.ExitCode
	case cs.State.Waiting != nil:
		cd.State = "waiting"
		cd.Reason = cs.State.Waiting.Reason
		cd.Message = redact.Sanitize(cs.State.Waiting.Message)
		if cs.LastTerminationState.Terminated != nil {
			last := cs.LastTerminationState.Terminated
			if cd.ExitCode == 0 && last.ExitCode != 0 {
				cd.ExitCode = last.ExitCode
			}
			if cd.Message == "" && last.Reason != "" {
				cd.Message = redact.Sanitize(fmt.Sprintf("last termination: %s (exit code %d)", last.Reason, last.ExitCode))
			} else if last.Reason != "" && !strings.Contains(strings.ToLower(cd.Reason), strings.ToLower(last.Reason)) && !strings.Contains(strings.ToLower(cd.Message), strings.ToLower(last.Reason)) {
				cd.Message = redact.Sanitize(fmt.Sprintf("%s (last termination: %s, exit code %d)", cd.Message, last.Reason, last.ExitCode))
			}
		}
	}
	return cd
}

func resolveEventFirstTime(ev corev1.Event) time.Time {
	switch {
	case !ev.FirstTimestamp.IsZero():
		return ev.FirstTimestamp.Time.UTC()
	case !ev.EventTime.IsZero():
		return ev.EventTime.Time.UTC()
	case !ev.LastTimestamp.IsZero():
		return ev.LastTimestamp.Time.UTC()
	case ev.Series != nil && !ev.Series.LastObservedTime.IsZero():
		return ev.Series.LastObservedTime.Time.UTC()
	case !ev.CreationTimestamp.IsZero():
		return ev.CreationTimestamp.Time.UTC()
	default:
		return time.Time{}
	}
}

func resolveEventLastTime(ev corev1.Event, fallback time.Time) time.Time {
	switch {
	case !ev.LastTimestamp.IsZero():
		return ev.LastTimestamp.Time.UTC()
	case ev.Series != nil && !ev.Series.LastObservedTime.IsZero():
		return ev.Series.LastObservedTime.Time.UTC()
	case !ev.EventTime.IsZero():
		return ev.EventTime.Time.UTC()
	case !fallback.IsZero():
		return fallback
	case !ev.CreationTimestamp.IsZero():
		return ev.CreationTimestamp.Time.UTC()
	default:
		return time.Time{}
	}
}

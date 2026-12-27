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
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/redact"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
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

// ResourceClaimV1GVR is the GroupVersionResource for GA Kubernetes DRA ResourceClaim objects.
var ResourceClaimV1GVR = schema.GroupVersionResource{
	Group:    "resource.k8s.io",
	Version:  "v1",
	Resource: "resourceclaims",
}

// ResourceClaimV1Beta1GVR is the GroupVersionResource for beta Kubernetes DRA ResourceClaim objects.
var ResourceClaimV1Beta1GVR = schema.GroupVersionResource{
	Group:    "resource.k8s.io",
	Version:  "v1beta1",
	Resource: "resourceclaims",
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
	defaultKubeconfig   string
	namespacePrefix     string
	poolNamespacePrefix string
	storageNamespace    string
	factory             ClientFactory

	mu                 sync.RWMutex
	bundles            map[string]ClientBundle
	poolLocksMu        sync.Mutex
	poolLocks          map[string]*sync.Mutex
	runnerPollInterval time.Duration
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
		defaultKubeconfig:   strings.TrimSpace(defaultKubeconfig),
		namespacePrefix:     namespacePrefix,
		poolNamespacePrefix: DefaultPoolNamespacePrefix,
		storageNamespace:    storageNamespace,
		bundles:             make(map[string]ClientBundle),
		poolLocks:           make(map[string]*sync.Mutex),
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
		namespacePrefix:     namespacePrefix,
		poolNamespacePrefix: DefaultPoolNamespacePrefix,
		storageNamespace:    storageNamespace,
		factory:             factory,
		bundles:             make(map[string]ClientBundle),
		poolLocks:           make(map[string]*sync.Mutex),
	}
}

// SetNamespacePoolPrefix configures the prefix recognized for pooled workload namespaces.
func (c *KubeClient) SetNamespacePoolPrefix(prefix string) {
	p := strings.TrimSpace(prefix)
	if p == "" {
		p = DefaultPoolNamespacePrefix
	}
	c.mu.Lock()
	c.poolNamespacePrefix = p
	c.mu.Unlock()
}

// SetRunnerPollInterval overrides the polling cadence used by WaitRunnerStarted (intended for tests).
func (c *KubeClient) SetRunnerPollInterval(d time.Duration) {
	if d <= 0 {
		return
	}
	c.mu.Lock()
	c.runnerPollInterval = d
	c.mu.Unlock()
}

func (c *KubeClient) pollInterval() time.Duration {
	c.mu.RLock()
	d := c.runnerPollInterval
	c.mu.RUnlock()
	if d <= 0 {
		return 250 * time.Millisecond
	}
	return d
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
			Name:          pod.Name,
			Namespace:     pod.Namespace,
			Role:          inferPodRole(pod),
			Phase:         string(pod.Status.Phase),
			Ready:         ready,
			RestartCount:  restarts,
			NodeName:      pod.Spec.NodeName,
			RequestedGPUs: extractPodRequestedGPUs(pod),
			DRAClaims:     extractPodDRAClaims(pod),
			Containers:    containers,
			Conditions:    conditions,
			CreatedAt:     pod.CreationTimestamp.Time.UTC(),
		})
	}
	return out, nil
}

// ListDRAAllocations lists DRA ResourceClaim allocations in namespace using resource.k8s.io/v1,
// falling back to resource.k8s.io/v1beta1 when v1 is unavailable or empty on legacy clusters.
// Returns wrapped ErrForbidden when RBAC denies listing ResourceClaims.
func (c *KubeClient) ListDRAAllocations(ctx context.Context, kubeconfig, namespace string) ([]DRAClaimAllocation, string, error) {
	nsName := strings.TrimSpace(namespace)
	if nsName == "" {
		return nil, "", errors.New("namespace is required")
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return nil, "", err
	}
	if bundle.Dynamic == nil {
		return []DRAClaimAllocation{}, "", errors.New("dynamic kubernetes client is not configured")
	}

	v1List, v1Err := bundle.Dynamic.Resource(ResourceClaimV1GVR).Namespace(nsName).List(ctx, metav1.ListOptions{})
	if v1Err == nil {
		if len(v1List.Items) > 0 {
			return parseDRAResourceClaimList(v1List.Items, "resource.k8s.io/v1"), "resource.k8s.io/v1", nil
		}
		betaList, betaErr := bundle.Dynamic.Resource(ResourceClaimV1Beta1GVR).Namespace(nsName).List(ctx, metav1.ListOptions{})
		if betaErr == nil && len(betaList.Items) > 0 {
			return parseDRAResourceClaimList(betaList.Items, "resource.k8s.io/v1beta1"), "resource.k8s.io/v1beta1", nil
		}
		return []DRAClaimAllocation{}, "resource.k8s.io/v1", nil
	}
	if apierrors.IsForbidden(v1Err) {
		return nil, "", wrapKubeError("list resourceclaims (resource.k8s.io/v1)", v1Err)
	}
	if !isDRANotServedError(v1Err) {
		return nil, "", wrapKubeError("list resourceclaims (resource.k8s.io/v1)", v1Err)
	}

	betaList, betaErr := bundle.Dynamic.Resource(ResourceClaimV1Beta1GVR).Namespace(nsName).List(ctx, metav1.ListOptions{})
	if betaErr == nil {
		return parseDRAResourceClaimList(betaList.Items, "resource.k8s.io/v1beta1"), "resource.k8s.io/v1beta1", nil
	}
	if apierrors.IsForbidden(betaErr) {
		return nil, "", wrapKubeError("list resourceclaims (resource.k8s.io/v1beta1)", betaErr)
	}
	if isDRANotServedError(betaErr) {
		return []DRAClaimAllocation{}, "", nil
	}
	return nil, "", wrapKubeError("list resourceclaims (resource.k8s.io/v1beta1)", betaErr)
}

func isDRANotServedError(err error) bool {
	if err == nil {
		return false
	}
	return apierrors.IsNotFound(err) || meta.IsNoMatchError(err) || apierrors.IsMethodNotSupported(err)
}

func parseDRAResourceClaimList(items []unstructured.Unstructured, fallbackAPIVersion string) []DRAClaimAllocation {
	out := make([]DRAClaimAllocation, 0, len(items))
	for _, item := range items {
		apiVer := strings.TrimSpace(item.GetAPIVersion())
		if apiVer == "" {
			apiVer = fallbackAPIVersion
		}
		rec := DRAClaimAllocation{
			Name:       item.GetName(),
			Namespace:  item.GetNamespace(),
			APIVersion: apiVer,
		}
		allocMap, found, err := unstructured.NestedMap(item.Object, "status", "allocation")
		if err != nil || !found || allocMap == nil {
			out = append(out, rec)
			continue
		}
		rec.Allocated = true
		rec.NodeName = extractDRANodeName(allocMap)

		results, _, _ := unstructured.NestedSlice(allocMap, "devices", "results")
		seenDevices := make(map[string]struct{}, len(results))
		devices := make([]DRAClaimDevice, 0, len(results))
		for _, entry := range results {
			m, ok := entry.(map[string]any)
			if !ok {
				continue
			}
			dev := DRAClaimDevice{
				Request: stringField(m, "request"),
				Driver:  stringField(m, "driver"),
				Pool:    stringField(m, "pool"),
				Device:  stringField(m, "device"),
			}
			if dev.Device != "" {
				key := dev.Driver + "\x00" + dev.Pool + "\x00" + dev.Device
				if _, dup := seenDevices[key]; dup {
					continue
				}
				seenDevices[key] = struct{}{}
			}
			devices = append(devices, dev)
		}
		rec.Devices = devices
		rec.DeviceCount = len(devices)
		out = append(out, rec)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Name != out[j].Name {
			return out[i].Name < out[j].Name
		}
		return out[i].Namespace < out[j].Namespace
	})
	return out
}

func extractDRANodeName(allocMap map[string]any) string {
	terms, found, err := unstructured.NestedSlice(allocMap, "nodeSelector", "nodeSelectorTerms")
	if err != nil || !found {
		return ""
	}
	for _, rawTerm := range terms {
		term, ok := rawTerm.(map[string]any)
		if !ok {
			continue
		}
		exprs, found, err := unstructured.NestedSlice(term, "matchExpressions")
		if err != nil || !found {
			continue
		}
		for _, rawExpr := range exprs {
			expr, ok := rawExpr.(map[string]any)
			if !ok {
				continue
			}
			key := stringField(expr, "key")
			op := stringField(expr, "operator")
			if key != "kubernetes.io/hostname" || op != "In" {
				continue
			}
			values, found, err := unstructured.NestedStringSlice(expr, "values")
			if err == nil && found && len(values) == 1 && strings.TrimSpace(values[0]) != "" {
				return strings.TrimSpace(values[0])
			}
		}
	}
	return ""
}

func stringField(m map[string]any, key string) string {
	v, ok := m[key]
	if !ok {
		return ""
	}
	s, ok := v.(string)
	if !ok {
		return ""
	}
	return strings.TrimSpace(s)
}

func extractPodRequestedGPUs(pod corev1.Pod) int {
	regularSum := 0
	for _, ctr := range pod.Spec.Containers {
		regularSum += containerRequestedGPUs(ctr)
	}
	maxInit := 0
	for _, ctr := range pod.Spec.InitContainers {
		gpus := containerRequestedGPUs(ctr)
		if ctr.RestartPolicy != nil && *ctr.RestartPolicy == corev1.ContainerRestartPolicyAlways {
			regularSum += gpus
		} else if gpus > maxInit {
			maxInit = gpus
		}
	}
	if maxInit > regularSum {
		return maxInit
	}
	return regularSum
}

func containerRequestedGPUs(ctr corev1.Container) int {
	reqQty := ctr.Resources.Requests[nvidiaGPUResource]
	limQty := ctr.Resources.Limits[nvidiaGPUResource]
	reqVal := int(reqQty.Value())
	limVal := int(limQty.Value())
	if reqVal < 0 {
		reqVal = 0
	}
	if limVal < 0 {
		limVal = 0
	}
	if limVal > reqVal {
		return limVal
	}
	return reqVal
}

func extractPodDRAClaims(pod corev1.Pod) []string {
	statusByRef := make(map[string]string, len(pod.Status.ResourceClaimStatuses))
	for _, st := range pod.Status.ResourceClaimStatuses {
		if st.ResourceClaimName == nil {
			continue
		}
		resolved := strings.TrimSpace(*st.ResourceClaimName)
		if resolved != "" {
			statusByRef[strings.TrimSpace(st.Name)] = resolved
		}
	}
	claims := make([]string, 0, len(pod.Spec.ResourceClaims)+len(statusByRef))
	for _, rc := range pod.Spec.ResourceClaims {
		switch {
		case rc.ResourceClaimName != nil && strings.TrimSpace(*rc.ResourceClaimName) != "":
			claims = append(claims, strings.TrimSpace(*rc.ResourceClaimName))
		case statusByRef[strings.TrimSpace(rc.Name)] != "":
			claims = append(claims, statusByRef[strings.TrimSpace(rc.Name)])
		case rc.ResourceClaimTemplateName != nil && strings.TrimSpace(*rc.ResourceClaimTemplateName) != "":
			claims = append(claims, strings.TrimSpace(*rc.ResourceClaimTemplateName))
		}
	}
	for _, st := range pod.Status.ResourceClaimStatuses {
		if st.ResourceClaimName == nil {
			continue
		}
		if resolved := strings.TrimSpace(*st.ResourceClaimName); resolved != "" {
			claims = append(claims, resolved)
		}
	}
	if len(claims) == 0 {
		return nil
	}
	return uniqueSortedStrings(claims)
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

const (
	modelCacheImage          = "python:3.11-slim"
	modelCacheDeleteImage    = "alpine:3.21"
	defaultHFSecretName      = "gpuvortex-hf-token"
	defaultLocalVolumePath   = "/mnt/models"
	modelCacheMountPath      = "/cache"
	annotationVolumeName     = "gpuvortex.ai/volume-name"
	annotationRepoID         = "gpuvortex.ai/repo-id"
	annotationRevision       = "gpuvortex.ai/revision"
	annotationTargetSubpath  = "gpuvortex.ai/target-subpath"
	annotationSizeBytes      = "gpuvortex.ai/size-bytes"
	labelDomain              = "gpuvortex.ai/domain"
	labelOperation           = "gpuvortex.ai/operation"
	labelVolume              = "gpuvortex.ai/volume"
	storageDomainLabelValue  = "storage"
	modelCacheDownloadScript = `set -eu
root="$(realpath "$CACHE_ROOT")"
rel="$TARGET_SUBPATH"
case "$rel" in
  ""|/*|*..*|*\\*)
    echo "refusing unsafe target subpath" >&2
    exit 1
    ;;
esac
cur="$root"
IFS='/'
for seg in $rel; do
  if [ -z "$seg" ] || [ "$seg" = "." ] || [ "$seg" = ".." ]; then
    echo "refusing unsafe path segment" >&2
    exit 1
  fi
  cur="$cur/$seg"
  if [ -L "$cur" ]; then
    echo "refusing symlink path component: $cur" >&2
    exit 1
  fi
done
unset IFS
mkdir -p -- "$cur"
resolved="$(realpath "$cur")"
case "$resolved" in
  "$root"/*) ;;
  *)
    echo "refusing resolved path outside cache root" >&2
    exit 1
    ;;
esac
python3 -c '
import os, sys
from huggingface_hub import snapshot_download
target = sys.argv[1]
snapshot_download(
    repo_id=os.environ["HF_REPO_ID"],
    revision=os.environ.get("HF_REVISION") or "main",
    local_dir=target,
    token=os.environ.get("HF_TOKEN") or None,
)
' "$resolved"
`
	modelCacheDeleteScript = `set -eu
root="$(realpath "$CACHE_ROOT")"
rel="$TARGET_SUBPATH"
case "$rel" in
  ""|/*|*..*|*\\*)
    echo "refusing unsafe target subpath" >&2
    exit 1
    ;;
esac
cur="$root"
IFS='/'
for seg in $rel; do
  if [ -z "$seg" ] || [ "$seg" = "." ] || [ "$seg" = ".." ]; then
    echo "refusing unsafe path segment" >&2
    exit 1
  fi
  cur="$cur/$seg"
  if [ -L "$cur" ]; then
    echo "refusing symlink path component: $cur" >&2
    exit 1
  fi
done
unset IFS
if [ ! -e "$cur" ]; then
  exit 0
fi
if [ -L "$cur" ]; then
  echo "refusing symlink target" >&2
  exit 1
fi
resolved="$(realpath "$cur")"
case "$resolved" in
  "$root"/*) ;;
  *)
    echo "refusing resolved path outside cache root" >&2
    exit 1
    ;;
esac
rm -rf -- "$resolved"
`
)

func (c *KubeClient) validateStorageNamespace(namespace string) (string, error) {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		ns = c.storageNamespace
	}
	if ns != c.storageNamespace {
		return "", fmt.Errorf("refusing to operate on non-storage namespace %q (expected %q)", ns, c.storageNamespace)
	}
	return ns, nil
}

func (c *KubeClient) RunModelCacheJob(ctx context.Context, kubeconfig string, req ModelCacheJobRequest) (JobStatus, error) {
	ns, err := c.validateStorageNamespace(req.Namespace)
	if err != nil {
		return JobStatus{}, err
	}
	jobName := strings.TrimSpace(req.JobName)
	if jobName == "" {
		return JobStatus{}, errors.New("job name is required")
	}
	op := strings.TrimSpace(req.Operation)
	if op != "download" && op != "delete" {
		return JobStatus{}, fmt.Errorf("unsupported model cache job operation %q", op)
	}
	volName := strings.TrimSpace(req.VolumeName)
	if volName == "" {
		return JobStatus{}, errors.New("volume name is required")
	}
	if err := validateCacheSubpath(req.TargetSubpath); err != nil {
		return JobStatus{}, err
	}

	volSource, err := buildModelCacheVolumeSource(req.VolumeKind, volName, req.VolumePath)
	if err != nil {
		return JobStatus{}, err
	}

	if err := c.EnsureNamespace(ctx, ClusterTarget{Kubeconfig: kubeconfig}, ns, map[string]string{
		labelDomain: storageDomainLabelValue,
	}); err != nil {
		return JobStatus{}, err
	}

	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return JobStatus{}, err
	}

	safeTaints := FilterSafeStaticTolerations(req.StaticTolerations)
	tolerations := make([]corev1.Toleration, 0, len(safeTaints))
	for _, t := range safeTaints {
		tol := corev1.Toleration{
			Key:    t.Key,
			Effect: corev1.TaintEffect(t.Effect),
		}
		if t.Value != "" {
			tol.Operator = corev1.TolerationOpEqual
			tol.Value = t.Value
		} else {
			tol.Operator = corev1.TolerationOpExists
		}
		tolerations = append(tolerations, tol)
	}

	revision := strings.TrimSpace(req.Revision)
	if revision == "" {
		revision = "main"
	}
	env := []corev1.EnvVar{
		{Name: "CACHE_ROOT", Value: modelCacheMountPath},
		{Name: "TARGET_SUBPATH", Value: req.TargetSubpath},
		{Name: "HF_REPO_ID", Value: req.RepoID},
		{Name: "HF_REVISION", Value: revision},
	}

	var (
		image        string
		command      []string
		backoffLimit int32
	)
	if op == "download" {
		secretName := strings.TrimSpace(req.HFSecretName)
		if secretName == "" {
			secretName = defaultHFSecretName
		}
		optional := true
		env = append(env, corev1.EnvVar{
			Name: "HF_TOKEN",
			ValueFrom: &corev1.EnvVarSource{
				SecretKeyRef: &corev1.SecretKeySelector{
					LocalObjectReference: corev1.LocalObjectReference{Name: secretName},
					Key:                  "HF_TOKEN",
					Optional:             &optional,
				},
			},
		})
		image = modelCacheImage
		command = []string{"sh", "-eu", "-c", modelCacheDownloadScript}
		backoffLimit = 1
	} else {
		image = modelCacheDeleteImage
		command = []string{"sh", "-eu", "-c", modelCacheDeleteScript}
		backoffLimit = 0
	}

	ttl := int32(3600)
	labels := map[string]string{
		managedByLabelKey: managedByLabelValue,
		labelDomain:       storageDomainLabelValue,
		labelOperation:    op,
		labelVolume:       sanitizeLabelValue(volName),
	}
	annotations := map[string]string{
		annotationVolumeName:    volName,
		annotationRepoID:        req.RepoID,
		annotationRevision:      revision,
		annotationTargetSubpath: req.TargetSubpath,
	}

	job := &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name:        jobName,
			Namespace:   ns,
			Labels:      labels,
			Annotations: annotations,
		},
		Spec: batchv1.JobSpec{
			BackoffLimit:            &backoffLimit,
			TTLSecondsAfterFinished: &ttl,
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{
					Labels: labels,
				},
				Spec: corev1.PodSpec{
					RestartPolicy: corev1.RestartPolicyNever,
					Tolerations:   tolerations,
					Containers: []corev1.Container{
						{
							Name:    "model-cache",
							Image:   image,
							Command: command,
							Env:     env,
							VolumeMounts: []corev1.VolumeMount{
								{
									Name:      "model-cache",
									MountPath: modelCacheMountPath,
								},
							},
						},
					},
					Volumes: []corev1.Volume{
						{
							Name:         "model-cache",
							VolumeSource: volSource,
						},
					},
				},
			},
		},
	}

	created, err := bundle.Typed.BatchV1().Jobs(ns).Create(ctx, job, metav1.CreateOptions{})
	if err != nil {
		if apierrors.IsAlreadyExists(err) {
			return c.GetJobStatus(ctx, kubeconfig, ns, jobName)
		}
		return JobStatus{}, wrapKubeError("create model cache job "+ns+"/"+jobName, err)
	}
	return deriveJobStatus(created), nil
}

func (c *KubeClient) GetJobStatus(ctx context.Context, kubeconfig, namespace, jobName string) (JobStatus, error) {
	ns, err := c.validateStorageNamespace(namespace)
	if err != nil {
		return JobStatus{}, err
	}
	name := strings.TrimSpace(jobName)
	if name == "" {
		return JobStatus{}, errors.New("job name is required")
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return JobStatus{}, err
	}
	job, err := bundle.Typed.BatchV1().Jobs(ns).Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		if apierrors.IsNotFound(err) {
			return JobStatus{
				Name:      name,
				Namespace: ns,
				Phase:     "not_found",
				Message:   "job not found",
			}, nil
		}
		return JobStatus{}, wrapKubeError("get job "+ns+"/"+name, err)
	}

	st := deriveJobStatus(job)

	var pods []corev1.Pod
	if podList, podErr := bundle.Typed.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{
		LabelSelector: "job-name=" + name,
	}); podErr == nil {
		pods = podList.Items
		sort.Slice(pods, func(i, j int) bool {
			return pods[i].Name < pods[j].Name
		})
		for _, p := range pods {
			if st.NodeName == "" && strings.TrimSpace(p.Spec.NodeName) != "" {
				st.NodeName = p.Spec.NodeName
				break
			}
		}
	}

	if st.Phase == "failed" {
		st.FailureDetail = c.collectJobFailureDetail(ctx, kubeconfig, ns, job, pods)
	}
	return sanitizeJobStatus(st), nil
}

func (c *KubeClient) collectJobFailureDetail(ctx context.Context, kubeconfig, namespace string, job *batchv1.Job, pods []corev1.Pod) string {
	parts := make([]string, 0, 4)
	for _, cond := range job.Status.Conditions {
		if cond.Type == batchv1.JobFailed && cond.Status == corev1.ConditionTrue {
			if msg := strings.TrimSpace(cond.Message); msg != "" {
				parts = append(parts, msg)
			} else if reason := strings.TrimSpace(cond.Reason); reason != "" {
				parts = append(parts, reason)
			}
		}
	}

	for _, pod := range pods {
		for _, cond := range pod.Status.Conditions {
			if cond.Status == corev1.ConditionFalse && strings.TrimSpace(cond.Message) != "" {
				parts = append(parts, fmt.Sprintf("pod/%s %s: %s", pod.Name, cond.Type, strings.TrimSpace(cond.Message)))
			}
		}
		for _, cs := range append(append([]corev1.ContainerStatus{}, pod.Status.InitContainerStatuses...), pod.Status.ContainerStatuses...) {
			if cs.State.Terminated != nil && cs.State.Terminated.ExitCode != 0 {
				msg := strings.TrimSpace(cs.State.Terminated.Message)
				if msg != "" {
					parts = append(parts, fmt.Sprintf("container/%s terminated (%s exit=%d): %s", cs.Name, cs.State.Terminated.Reason, cs.State.Terminated.ExitCode, msg))
				} else {
					parts = append(parts, fmt.Sprintf("container/%s terminated (%s exit=%d)", cs.Name, cs.State.Terminated.Reason, cs.State.Terminated.ExitCode))
				}
			} else if cs.State.Waiting != nil && strings.TrimSpace(cs.State.Waiting.Reason) != "" {
				msg := strings.TrimSpace(cs.State.Waiting.Message)
				if msg != "" {
					parts = append(parts, fmt.Sprintf("container/%s waiting (%s): %s", cs.Name, cs.State.Waiting.Reason, msg))
				} else {
					parts = append(parts, fmt.Sprintf("container/%s waiting (%s)", cs.Name, cs.State.Waiting.Reason))
				}
			}
		}
		if logs, logErr := c.GetPodLogs(ctx, kubeconfig, namespace, pod.Name, "", 100, MaxPodLogBytes); logErr == nil && strings.TrimSpace(logs.Content) != "" {
			parts = append(parts, strings.TrimSpace(logs.Content))
		}
	}

	if len(parts) == 0 {
		return "model cache job failed"
	}
	combined := strings.Join(parts, "\n")
	sanitized := redact.Sanitize(combined)
	capped, _ := truncateUTF8(sanitized, int(MaxPodLogBytes))
	return capped
}

func (c *KubeClient) DeleteJob(ctx context.Context, kubeconfig, namespace, jobName string) error {
	ns, err := c.validateStorageNamespace(namespace)
	if err != nil {
		return err
	}
	name := strings.TrimSpace(jobName)
	if name == "" {
		return errors.New("job name is required")
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return err
	}
	propagation := metav1.DeletePropagationBackground
	err = bundle.Typed.BatchV1().Jobs(ns).Delete(ctx, name, metav1.DeleteOptions{
		PropagationPolicy: &propagation,
	})
	if err != nil && !apierrors.IsNotFound(err) {
		return wrapKubeError("delete job "+ns+"/"+name, err)
	}
	return nil
}

func (c *KubeClient) ScanStorageVolume(ctx context.Context, kubeconfig, namespace, volumeName, volumeKind, _ string) ([]VolumeScanArtifact, []string, error) {
	ns, err := c.validateStorageNamespace(namespace)
	if err != nil {
		return nil, nil, err
	}
	volName := strings.TrimSpace(volumeName)
	if volName == "" {
		return nil, nil, errors.New("volume name is required")
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return nil, nil, err
	}

	scannedNodes := []string{}
	if nodeList, nodeErr := bundle.Typed.CoreV1().Nodes().List(ctx, metav1.ListOptions{}); nodeErr == nil {
		names := make([]string, 0, len(nodeList.Items))
		for _, n := range nodeList.Items {
			names = append(names, n.Name)
		}
		scannedNodes = uniqueSortedStrings(names)
	} else if !IsForbiddenError(nodeErr) && !apierrors.IsNotFound(nodeErr) {
		return nil, nil, wrapKubeError("list nodes for volume scan", nodeErr)
	}

	if volumeKind == "pvc" || volumeKind == "nfs" {
		if _, pvcErr := bundle.Typed.CoreV1().PersistentVolumeClaims(ns).Get(ctx, volName, metav1.GetOptions{}); pvcErr != nil {
			if apierrors.IsNotFound(pvcErr) {
				return []VolumeScanArtifact{}, scannedNodes, nil
			}
			if !IsForbiddenError(pvcErr) {
				return nil, nil, wrapKubeError("get pvc for volume scan", pvcErr)
			}
		}
	}

	jobList, err := bundle.Typed.BatchV1().Jobs(ns).List(ctx, metav1.ListOptions{
		LabelSelector: labelDomain + "=" + storageDomainLabelValue,
	})
	if err != nil {
		if IsForbiddenError(err) || apierrors.IsNotFound(err) {
			return []VolumeScanArtifact{}, scannedNodes, nil
		}
		return nil, nil, wrapKubeError("list storage jobs for volume scan", err)
	}

	nodesByJob := make(map[string][]string)
	if podList, podErr := bundle.Typed.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{
		LabelSelector: labelDomain + "=" + storageDomainLabelValue,
	}); podErr == nil {
		for _, p := range podList.Items {
			jn := p.Labels["job-name"]
			if jn != "" && strings.TrimSpace(p.Spec.NodeName) != "" {
				nodesByJob[jn] = append(nodesByJob[jn], p.Spec.NodeName)
			}
		}
	}

	sanitizedVol := sanitizeLabelValue(volName)
	matched := make([]batchv1.Job, 0, len(jobList.Items))
	for _, job := range jobList.Items {
		if jobMatchesVolume(job, volName, sanitizedVol) {
			matched = append(matched, job)
		}
	}
	sort.Slice(matched, func(i, j int) bool {
		ti := matched[i].CreationTimestamp.Time
		tj := matched[j].CreationTimestamp.Time
		if !ti.Equal(tj) {
			return ti.Before(tj)
		}
		return matched[i].Name < matched[j].Name
	})

	bySubpath := make(map[string]VolumeScanArtifact)
	for _, job := range matched {
		if job.Status.Succeeded <= 0 {
			continue
		}
		subpath := strings.TrimSpace(job.Annotations[annotationTargetSubpath])
		if subpath == "" {
			continue
		}
		op := strings.TrimSpace(job.Labels[labelOperation])
		switch op {
		case "download":
			var sizeBytes int64
			if raw := strings.TrimSpace(job.Annotations[annotationSizeBytes]); raw != "" {
				if parsed, parseErr := strconv.ParseInt(raw, 10, 64); parseErr == nil && parsed >= 0 {
					sizeBytes = parsed
				}
			}
			revision := strings.TrimSpace(job.Annotations[annotationRevision])
			if revision == "" {
				revision = "main"
			}
			existing := bySubpath[subpath]
			mergedNodes := append(append([]string{}, existing.Nodes...), nodesByJob[job.Name]...)
			if sizeBytes == 0 && existing.SizeBytes > 0 {
				sizeBytes = existing.SizeBytes
			}
			bySubpath[subpath] = VolumeScanArtifact{
				RepoID:        strings.TrimSpace(job.Annotations[annotationRepoID]),
				Revision:      revision,
				TargetSubpath: subpath,
				SizeBytes:     sizeBytes,
				Present:       true,
				Nodes:         uniqueSortedStrings(mergedNodes),
			}
		case "delete":
			if existing, ok := bySubpath[subpath]; ok {
				existing.Present = false
				existing.SizeBytes = 0
				bySubpath[subpath] = existing
			}
		}
	}

	artifacts := make([]VolumeScanArtifact, 0, len(bySubpath))
	for _, a := range bySubpath {
		artifacts = append(artifacts, cloneVolumeScanArtifact(a))
	}
	sort.Slice(artifacts, func(i, j int) bool {
		return artifacts[i].TargetSubpath < artifacts[j].TargetSubpath
	})
	return artifacts, scannedNodes, nil
}

func buildModelCacheVolumeSource(volumeKind, volumeName, volumePath string) (corev1.VolumeSource, error) {
	switch volumeKind {
	case "local-disk":
		hp, err := validateVolumeHostPath(volumePath)
		if err != nil {
			return corev1.VolumeSource{}, err
		}
		hostPathType := corev1.HostPathDirectoryOrCreate
		return corev1.VolumeSource{
			HostPath: &corev1.HostPathVolumeSource{
				Path: hp,
				Type: &hostPathType,
			},
		}, nil
	case "pvc", "nfs":
		return corev1.VolumeSource{
			PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
				ClaimName: volumeName,
			},
		}, nil
	default:
		return corev1.VolumeSource{}, fmt.Errorf("unsupported volume kind %q", volumeKind)
	}
}

func validateVolumeHostPath(raw string) (string, error) {
	p := strings.TrimSpace(raw)
	if p == "" {
		return defaultLocalVolumePath, nil
	}
	if !strings.HasPrefix(p, "/") {
		return "", fmt.Errorf("local-disk volume path %q must be absolute", p)
	}
	if strings.Contains(p, "\\") || strings.ContainsRune(p, '\x00') || strings.Contains(p, "..") {
		return "", fmt.Errorf("local-disk volume path %q contains forbidden sequence", p)
	}
	for i := 0; i < len(p); i++ {
		ch := p[i]
		isValid := (ch >= 'a' && ch <= 'z') ||
			(ch >= 'A' && ch <= 'Z') ||
			(ch >= '0' && ch <= '9') ||
			ch == '/' || ch == '.' || ch == '_' || ch == '-'
		if !isValid {
			return "", fmt.Errorf("local-disk volume path %q contains disallowed character", p)
		}
	}
	cleaned := filepath.Clean(p)
	if cleaned == "/" || cleaned == "." {
		return "", fmt.Errorf("local-disk volume path %q must not be root", p)
	}
	return cleaned, nil
}

func deriveJobStatus(job *batchv1.Job) JobStatus {
	st := JobStatus{
		Name:      job.Name,
		Namespace: job.Namespace,
		Phase:     "pending",
		Active:    job.Status.Active,
		Succeeded: job.Status.Succeeded,
		Failed:    job.Status.Failed,
	}
	if raw := strings.TrimSpace(job.Annotations[annotationSizeBytes]); raw != "" {
		if parsed, err := strconv.ParseInt(raw, 10, 64); err == nil && parsed >= 0 {
			st.SizeBytes = parsed
		}
	}
	completeCond := false
	failedCond := false
	for _, cond := range job.Status.Conditions {
		if cond.Type == batchv1.JobComplete && cond.Status == corev1.ConditionTrue {
			completeCond = true
			if st.Message == "" {
				st.Message = cond.Message
			}
		}
		if cond.Type == batchv1.JobFailed && cond.Status == corev1.ConditionTrue {
			failedCond = true
			if st.Message == "" {
				st.Message = cond.Message
			}
		}
	}
	switch {
	case job.Status.Succeeded > 0 || completeCond:
		st.Phase = "succeeded"
		if st.Message == "" {
			st.Message = "job succeeded"
		}
	case job.Status.Failed > 0 || failedCond:
		st.Phase = "failed"
		if st.Message == "" {
			st.Message = "job failed"
		}
	case job.Status.Active > 0:
		st.Phase = "running"
		if st.Message == "" {
			st.Message = "job running"
		}
	default:
		if st.Message == "" {
			st.Message = "job pending"
		}
	}
	return st
}

func jobMatchesVolume(job batchv1.Job, volumeName, sanitizedVol string) bool {
	if strings.TrimSpace(job.Annotations[annotationVolumeName]) == volumeName {
		return true
	}
	if strings.TrimSpace(job.Labels[labelVolume]) == sanitizedVol && sanitizedVol != "" {
		return true
	}
	for _, v := range job.Spec.Template.Spec.Volumes {
		if v.PersistentVolumeClaim != nil && v.PersistentVolumeClaim.ClaimName == volumeName {
			return true
		}
	}
	return false
}

func sanitizeLabelValue(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_' || ch == '.' {
			b.WriteByte(ch)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), "-_.")
	if len(out) > 63 {
		out = strings.TrimRight(out[:63], "-_.")
	}
	return out
}

var preferredMonitoringNamespaces = map[string]int{
	"monitoring":             0,
	"prometheus":             1,
	"observability":          2,
	"kube-prometheus-stack":  3,
	"metrics":                4,
	"gpu-operator":           5,
	"gpu-operator-resources": 6,
	"nvidia-gpu-operator":    7,
	"dynamo-system":          8,
	"gpuvortex-system":       9,
}

func (c *KubeClient) ProbeMonitoringStack(ctx context.Context, kubeconfig string) ([]MonitoringComponentStatus, []string, error) {
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return nil, nil, err
	}

	var (
		warnings             []string
		servicesForbidden    bool
		deploymentsForbidden bool
		services             []corev1.Service
		deployments          []struct {
			namespace string
			name      string
			labels    map[string]string
			ready     bool
			replicas  int32
			avail     int32
		}
	)

	svcList, svcErr := bundle.Typed.CoreV1().Services(metav1.NamespaceAll).List(ctx, metav1.ListOptions{})
	if svcErr != nil {
		if IsForbiddenError(svcErr) {
			servicesForbidden = true
			warnings = append(warnings, "Service discovery restricted by Kubernetes RBAC (403 Forbidden); monitoring endpoints are unverified")
		} else {
			return nil, nil, wrapKubeError("list services for monitoring probe", svcErr)
		}
	} else if svcList != nil {
		services = svcList.Items
	}

	depList, depErr := bundle.Typed.AppsV1().Deployments(metav1.NamespaceAll).List(ctx, metav1.ListOptions{})
	if depErr != nil {
		if IsForbiddenError(depErr) {
			deploymentsForbidden = true
			warnings = append(warnings, "Deployment discovery restricted by Kubernetes RBAC (403 Forbidden); monitoring readiness is unverified")
		} else {
			return nil, nil, wrapKubeError("list deployments for monitoring probe", depErr)
		}
	} else if depList != nil {
		for _, d := range depList.Items {
			var desired int32 = 1
			if d.Spec.Replicas != nil {
				desired = *d.Spec.Replicas
			}
			avail := d.Status.AvailableReplicas
			if d.Status.ReadyReplicas > avail {
				avail = d.Status.ReadyReplicas
			}
			deployments = append(deployments, struct {
				namespace string
				name      string
				labels    map[string]string
				ready     bool
				replicas  int32
				avail     int32
			}{
				namespace: d.Namespace,
				name:      d.Name,
				labels:    d.Labels,
				ready:     d.Status.AvailableReplicas > 0 || d.Status.ReadyReplicas > 0,
				replicas:  desired,
				avail:     avail,
			})
		}
	}

	// Deterministic namespace/name ordering for consistent selection.
	sort.Slice(services, func(i, j int) bool {
		pi, pj := monitoringNSPriority(services[i].Namespace), monitoringNSPriority(services[j].Namespace)
		if pi != pj {
			return pi < pj
		}
		if services[i].Namespace != services[j].Namespace {
			return services[i].Namespace < services[j].Namespace
		}
		return services[i].Name < services[j].Name
	})
	sort.Slice(deployments, func(i, j int) bool {
		pi, pj := monitoringNSPriority(deployments[i].namespace), monitoringNSPriority(deployments[j].namespace)
		if pi != pj {
			return pi < pj
		}
		if deployments[i].namespace != deployments[j].namespace {
			return deployments[i].namespace < deployments[j].namespace
		}
		return deployments[i].name < deployments[j].name
	})

	targets := []string{"prometheus", "dcgm-exporter", "grafana"}
	results := make([]MonitoringComponentStatus, 0, len(targets))

	for _, comp := range targets {
		if servicesForbidden && deploymentsForbidden {
			results = append(results, MonitoringComponentStatus{
				Name:     comp,
				Detected: false,
				Status:   "unverified",
				Detail:   "RBAC 403 Forbidden prevented probing Services and Deployments",
			})
			continue
		}

		var matchedSvc *corev1.Service
		for i := range services {
			if matchesMonitoringComponent(comp, services[i].Name, services[i].Labels) {
				matchedSvc = &services[i]
				break
			}
		}

		matchedDepIdx := -1
		anyDepReady := false
		for i := range deployments {
			if matchesMonitoringComponent(comp, deployments[i].name, deployments[i].labels) {
				if matchedDepIdx == -1 || (!deployments[matchedDepIdx].ready && deployments[i].ready) {
					matchedDepIdx = i
				}
				if deployments[i].ready {
					anyDepReady = true
				}
			}
		}

		switch {
		case matchedDepIdx != -1:
			dep := deployments[matchedDepIdx]
			st := MonitoringComponentStatus{
				Name:      comp,
				Detected:  true,
				Namespace: dep.namespace,
			}
			if anyDepReady {
				st.Status = "ready"
				st.Detail = fmt.Sprintf("deployment %s/%s ready (%d/%d available)", dep.namespace, dep.name, dep.avail, dep.replicas)
			} else {
				st.Status = "degraded"
				st.Detail = fmt.Sprintf("deployment %s/%s not ready (%d/%d available)", dep.namespace, dep.name, dep.avail, dep.replicas)
			}
			if matchedSvc != nil {
				st.ServiceName = matchedSvc.Name
				st.Endpoint = formatServiceEndpoint(*matchedSvc)
				if st.Namespace == "" {
					st.Namespace = matchedSvc.Namespace
				}
			}
			results = append(results, st)
		case matchedSvc != nil:
			results = append(results, MonitoringComponentStatus{
				Name:        comp,
				Detected:    true,
				Status:      "ready",
				Namespace:   matchedSvc.Namespace,
				ServiceName: matchedSvc.Name,
				Endpoint:    formatServiceEndpoint(*matchedSvc),
				Detail:      fmt.Sprintf("service %s/%s detected", matchedSvc.Namespace, matchedSvc.Name),
			})
		case servicesForbidden || deploymentsForbidden:
			results = append(results, MonitoringComponentStatus{
				Name:     comp,
				Detected: false,
				Status:   "unverified",
				Detail:   "monitoring discovery partially restricted by Kubernetes RBAC (403 Forbidden)",
			})
		default:
			results = append(results, MonitoringComponentStatus{
				Name:     comp,
				Detected: false,
				Status:   "not_found",
				Detail:   fmt.Sprintf("no %s Service or Deployment detected in cluster", comp),
			})
		}
	}

	return results, uniqueStrings(warnings), nil
}

// ProbeStorageReuse performs read-only discovery of the storage namespace, existing PVCs,
// and gpuvortex-hf-token Secret existence without ever reading Secret Data or StringData.
func (c *KubeClient) ProbeStorageReuse(ctx context.Context, kubeconfig, storageNamespace string) (StorageReuseProbe, error) {
	ns := strings.TrimSpace(storageNamespace)
	if ns == "" {
		ns = strings.TrimSpace(c.storageNamespace)
	}
	if ns == "" {
		ns = defaultStorageNamespace
	}

	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return StorageReuseProbe{}, err
	}

	res := StorageReuseProbe{
		Namespace:         ns,
		AccessLevel:       InventoryVerified,
		HFTokenSecretName: defaultHFSecretName,
		PVCs:              []ReusablePVCInfo{},
		Warnings:          []string{},
	}

	// Check 1: Namespace existence.
	_, nsErr := bundle.Typed.CoreV1().Namespaces().Get(ctx, ns, metav1.GetOptions{})
	switch {
	case nsErr == nil:
		res.NamespaceExists = true
	case apierrors.IsNotFound(nsErr):
		res.NamespaceExists = false
		present := false
		res.HFTokenSecretPresent = &present
		return res, nil
	case IsForbiddenError(nsErr):
		res.AccessLevel = InventoryUnverified
		res.Warnings = append(res.Warnings, fmt.Sprintf("namespace %q inspection restricted by Kubernetes RBAC (403 Forbidden)", ns))
	default:
		return StorageReuseProbe{}, wrapKubeError("get storage namespace "+ns, nsErr)
	}

	// Check 2: Existing PVCs in storage namespace (read-only list).
	pvcList, pvcErr := bundle.Typed.CoreV1().PersistentVolumeClaims(ns).List(ctx, metav1.ListOptions{})
	switch {
	case pvcErr == nil && pvcList != nil:
		items := make([]corev1.PersistentVolumeClaim, len(pvcList.Items))
		copy(items, pvcList.Items)
		sort.Slice(items, func(i, j int) bool {
			return items[i].Name < items[j].Name
		})
		for _, pvc := range items {
			capacity := ""
			if qty, ok := pvc.Status.Capacity[corev1.ResourceStorage]; ok && !qty.IsZero() {
				capacity = qty.String()
			} else if qty, ok := pvc.Spec.Resources.Requests[corev1.ResourceStorage]; ok && !qty.IsZero() {
				capacity = qty.String()
			}
			storageClass := ""
			if pvc.Spec.StorageClassName != nil {
				storageClass = strings.TrimSpace(*pvc.Spec.StorageClassName)
			}
			rawModes := pvc.Status.AccessModes
			if len(rawModes) == 0 {
				rawModes = pvc.Spec.AccessModes
			}
			modes := make([]string, 0, len(rawModes))
			for _, m := range rawModes {
				if trimmed := strings.TrimSpace(string(m)); trimmed != "" {
					modes = append(modes, trimmed)
				}
			}
			res.PVCs = append(res.PVCs, ReusablePVCInfo{
				Name:         pvc.Name,
				Capacity:     capacity,
				StorageClass: storageClass,
				Phase:        string(pvc.Status.Phase),
				AccessModes:  modes,
			})
		}
		if len(res.PVCs) > 0 {
			res.NamespaceExists = true
		}
	case IsForbiddenError(pvcErr):
		res.AccessLevel = InventoryUnverified
		res.Warnings = append(res.Warnings, fmt.Sprintf("PVC discovery in namespace %q restricted by Kubernetes RBAC (403 Forbidden)", ns))
	case apierrors.IsNotFound(pvcErr):
		// No PVCs found in namespace.
	case apierrors.IsUnauthorized(pvcErr):
		return StorageReuseProbe{}, wrapKubeError("list pvcs in "+ns, pvcErr)
	case pvcErr != nil:
		res.AccessLevel = InventoryUnverified
		res.Warnings = append(res.Warnings, fmt.Sprintf("PVC discovery in namespace %q failed: %s", ns, redact.Sanitize(pvcErr.Error())))
	}

	// Check 3: Secret existence metadata only (NEVER read, return, or log Data or StringData).
	sec, secErr := bundle.Typed.CoreV1().Secrets(ns).Get(ctx, defaultHFSecretName, metav1.GetOptions{})
	switch {
	case secErr == nil:
		present := true
		res.HFTokenSecretPresent = &present
		res.NamespaceExists = true
		if sec != nil && strings.TrimSpace(sec.Name) != "" {
			res.HFTokenSecretName = sec.Name
		}
	case apierrors.IsNotFound(secErr):
		present := false
		res.HFTokenSecretPresent = &present
	case IsForbiddenError(secErr):
		res.AccessLevel = InventoryUnverified
		res.HFTokenSecretPresent = nil
		res.Warnings = append(res.Warnings, fmt.Sprintf("Secret %q existence check in namespace %q restricted by Kubernetes RBAC (403 Forbidden)", defaultHFSecretName, ns))
	case apierrors.IsUnauthorized(secErr):
		return StorageReuseProbe{}, wrapKubeError("get secret "+ns+"/"+defaultHFSecretName, secErr)
	default:
		res.AccessLevel = InventoryUnverified
		res.HFTokenSecretPresent = nil
		res.Warnings = append(res.Warnings, fmt.Sprintf("Secret %q existence check in namespace %q failed: %s", defaultHFSecretName, ns, redact.Sanitize(secErr.Error())))
	}

	res.Warnings = uniqueStrings(res.Warnings)
	return res, nil
}

const (
	defaultRunnerStartupTimeout = 600 * time.Second
	runnerDiagTimeout           = 5 * time.Second
	runnerArtifactsMountPath    = "/tmp/aiperf-artifacts"
	simulationDomainLabelValue  = "simulation"
)

func (c *KubeClient) CreateRunnerPod(ctx context.Context, kubeconfig string, req RunnerPodRequest) (RunnerPodStatus, error) {
	ns := strings.TrimSpace(req.Namespace)
	if err := c.validateWorkloadNamespace(ns); err != nil {
		return RunnerPodStatus{}, err
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return RunnerPodStatus{}, errors.New("runner pod name is required")
	}
	img := strings.TrimSpace(req.Image)
	if img == "" {
		return RunnerPodStatus{}, errors.New("runner pod image is required")
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return RunnerPodStatus{}, err
	}

	labels := map[string]string{
		managedByLabelKey:            managedByLabelValue,
		labelDomain:                  simulationDomainLabelValue,
		"app.kubernetes.io/component": "simulation-runner",
	}
	for k, v := range req.Labels {
		if strings.TrimSpace(k) != "" {
			labels[k] = v
		}
	}

	envKeys := make([]string, 0, len(req.Env))
	for k := range req.Env {
		envKeys = append(envKeys, k)
	}
	sort.Strings(envKeys)
	envVars := make([]corev1.EnvVar, 0, len(envKeys))
	for _, k := range envKeys {
		envVars = append(envVars, corev1.EnvVar{Name: k, Value: req.Env[k]})
	}

	safeTaints := FilterSafeStaticTolerations(req.StaticTolerations)
	tolerations := make([]corev1.Toleration, 0, len(safeTaints))
	for _, t := range safeTaints {
		tol := corev1.Toleration{
			Key:    t.Key,
			Effect: corev1.TaintEffect(t.Effect),
		}
		if t.Value != "" {
			tol.Operator = corev1.TolerationOpEqual
			tol.Value = t.Value
		} else {
			tol.Operator = corev1.TolerationOpExists
		}
		tolerations = append(tolerations, tol)
	}

	automount := false
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: ns,
			Labels:    labels,
		},
		Spec: corev1.PodSpec{
			RestartPolicy:                corev1.RestartPolicyNever,
			AutomountServiceAccountToken: &automount,
			Tolerations:                  tolerations,
			Containers: []corev1.Container{
				{
					Name:    RunnerContainerName,
					Image:   img,
					Command: cloneStrings(req.Command),
					Args:    cloneStrings(req.Args),
					Env:     envVars,
					VolumeMounts: []corev1.VolumeMount{
						{
							Name:      "artifacts",
							MountPath: runnerArtifactsMountPath,
						},
					},
				},
			},
			Volumes: []corev1.Volume{
				{
					Name: "artifacts",
					VolumeSource: corev1.VolumeSource{
						EmptyDir: &corev1.EmptyDirVolumeSource{},
					},
				},
			},
		},
	}

	created, err := bundle.Typed.CoreV1().Pods(ns).Create(ctx, pod, metav1.CreateOptions{})
	if err != nil {
		return RunnerPodStatus{}, wrapKubeError("create runner pod "+ns+"/"+name, err)
	}
	return buildRunnerPodStatus(created, nil), nil
}

func (c *KubeClient) WaitRunnerStarted(ctx context.Context, kubeconfig, namespace, podName string, timeout time.Duration) (RunnerPodStatus, error) {
	ns := strings.TrimSpace(namespace)
	name := strings.TrimSpace(podName)
	if ns == "" || name == "" {
		return RunnerPodStatus{}, errors.New("namespace and podName are required")
	}
	if timeout <= 0 {
		timeout = defaultRunnerStartupTimeout
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return RunnerPodStatus{}, err
	}

	waitCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	interval := c.pollInterval()
	timer := time.NewTimer(interval)
	defer timer.Stop()

	var lastStatus RunnerPodStatus
	for {
		pod, getErr := bundle.Typed.CoreV1().Pods(ns).Get(waitCtx, name, metav1.GetOptions{})
		if getErr == nil {
			st, state, headline := evaluateRunnerPod(pod)
			lastStatus = st
			switch state {
			case runnerCheckStarted:
				return sanitizeRunnerPodStatus(st), nil
			case runnerCheckFailed:
				diagCtx, diagCancel := context.WithTimeout(context.Background(), runnerDiagTimeout)
				events := c.recentPodEvents(diagCtx, kubeconfig, ns, name, 3)
				diagCancel()
				st.RecentEvents = events
				st.FailureDetail = formatRunnerFailureDetail(headline, st)
				st = sanitizeRunnerPodStatus(st)
				return st, fmt.Errorf("runner pod %s/%s failed before starting: %s", ns, name, st.FailureDetail)
			}
		} else if waitCtx.Err() == nil && !apierrors.IsNotFound(getErr) {
			return lastStatus, wrapKubeError("get runner pod "+ns+"/"+name, getErr)
		}

		select {
		case <-waitCtx.Done():
			diagCtx, diagCancel := context.WithTimeout(context.Background(), runnerDiagTimeout)
			if latestPod, latestErr := bundle.Typed.CoreV1().Pods(ns).Get(diagCtx, name, metav1.GetOptions{}); latestErr == nil {
				lastStatus, _, _ = evaluateRunnerPod(latestPod)
			}
			lastStatus.Name = name
			lastStatus.Namespace = ns
			lastStatus.RecentEvents = c.recentPodEvents(diagCtx, kubeconfig, ns, name, 3)
			diagCancel()

			if ctx.Err() == nil && errors.Is(waitCtx.Err(), context.DeadlineExceeded) {
				lastStatus.FailureDetail = formatRunnerFailureDetail(
					fmt.Sprintf("runner container %q did not enter Running state within %s", RunnerContainerName, timeout),
					lastStatus,
				)
				lastStatus = sanitizeRunnerPodStatus(lastStatus)
				return lastStatus, fmt.Errorf("%w: %s", ErrRunnerStartupTimeout, lastStatus.FailureDetail)
			}
			lastStatus.FailureDetail = formatRunnerFailureDetail(
				fmt.Sprintf("waiting for runner container %q cancelled", RunnerContainerName),
				lastStatus,
			)
			lastStatus = sanitizeRunnerPodStatus(lastStatus)
			return lastStatus, fmt.Errorf("wait runner pod %s/%s: %w", ns, name, waitCtx.Err())
		case <-timer.C:
			timer.Reset(interval)
		}
	}
}

func (c *KubeClient) CopyPodArtifacts(ctx context.Context, kubeconfig, namespace, podName, destDir string) ([]string, error) {
	ns := strings.TrimSpace(namespace)
	if err := c.validateWorkloadNamespace(ns); err != nil {
		return nil, err
	}
	name := strings.TrimSpace(podName)
	if name == "" {
		return nil, errors.New("runner pod name is required")
	}
	if strings.TrimSpace(destDir) == "" {
		return nil, errors.New("artifact destination directory is required")
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return nil, err
	}

	limit := int64(maxArtifactStreamBytes)
	opts := &corev1.PodLogOptions{
		Container:  RunnerContainerName,
		LimitBytes: &limit,
	}
	stream, err := bundle.Typed.CoreV1().Pods(ns).GetLogs(name, opts).Stream(ctx)
	if err != nil {
		return nil, wrapKubeError("stream runner artifacts "+ns+"/"+name, err)
	}
	defer stream.Close()

	raw, err := io.ReadAll(io.LimitReader(stream, maxArtifactStreamBytes+1))
	if err != nil {
		return nil, wrapKubeError("read runner artifacts "+ns+"/"+name, err)
	}
	return ExtractPodArtifactsFromStream(raw, destDir)
}

func (c *KubeClient) DeletePod(ctx context.Context, kubeconfig, namespace, podName string) error {
	ns := strings.TrimSpace(namespace)
	if err := c.validateWorkloadNamespace(ns); err != nil {
		return err
	}
	name := strings.TrimSpace(podName)
	if name == "" {
		return errors.New("pod name is required")
	}
	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return err
	}
	err = bundle.Typed.CoreV1().Pods(ns).Delete(ctx, name, metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return wrapKubeError("delete pod "+ns+"/"+name, err)
	}
	return nil
}

type runnerCheckState int

const (
	runnerCheckPending runnerCheckState = iota
	runnerCheckStarted
	runnerCheckFailed
)

func evaluateRunnerPod(pod *corev1.Pod) (RunnerPodStatus, runnerCheckState, string) {
	st := buildRunnerPodStatus(pod, nil)
	if pod == nil {
		return st, runnerCheckPending, ""
	}

	// Check init container failures early (never treat a running init container as runner started).
	for _, cs := range pod.Status.InitContainerStatuses {
		if cs.State.Waiting != nil && isFatalWaitingReason(cs.State.Waiting.Reason) {
			st.WaitingReason = cs.State.Waiting.Reason
			st.WaitingMessage = redact.Sanitize(cs.State.Waiting.Message)
			return sanitizeRunnerPodStatus(st), runnerCheckFailed, fmt.Sprintf("init container %q failed (%s)", cs.Name, cs.State.Waiting.Reason)
		}
		if cs.State.Terminated != nil && (cs.State.Terminated.ExitCode != 0 || cs.State.Terminated.Reason == "OOMKilled") {
			st.ExitCode = cs.State.Terminated.ExitCode
			st.WaitingReason = cs.State.Terminated.Reason
			st.WaitingMessage = redact.Sanitize(cs.State.Terminated.Message)
			return sanitizeRunnerPodStatus(st), runnerCheckFailed, fmt.Sprintf("init container %q terminated (%s exit=%d)", cs.Name, cs.State.Terminated.Reason, cs.State.Terminated.ExitCode)
		}
	}

	// Explicitly inspect ONLY the container named "runner".
	for _, cs := range pod.Status.ContainerStatuses {
		if cs.Name != RunnerContainerName {
			continue
		}
		if cs.State.Running != nil {
			st.RunnerContainerRunning = true
			return sanitizeRunnerPodStatus(st), runnerCheckStarted, ""
		}
		if cs.State.Terminated != nil {
			st.RunnerContainerTerminated = true
			st.ExitCode = cs.State.Terminated.ExitCode
			if cs.State.Terminated.ExitCode == 0 && cs.State.Terminated.Reason != "OOMKilled" && pod.Status.Phase != corev1.PodFailed {
				return sanitizeRunnerPodStatus(st), runnerCheckStarted, ""
			}
			reason := cs.State.Terminated.Reason
			if reason == "" {
				reason = "Error"
			}
			st.WaitingReason = reason
			st.WaitingMessage = redact.Sanitize(cs.State.Terminated.Message)
			return sanitizeRunnerPodStatus(st), runnerCheckFailed, fmt.Sprintf("runner container terminated (%s exit=%d)", reason, cs.State.Terminated.ExitCode)
		}
		if cs.State.Waiting != nil {
			reason := cs.State.Waiting.Reason
			msg := redact.Sanitize(cs.State.Waiting.Message)
			st.WaitingReason = reason
			st.WaitingMessage = msg
			if cs.LastTerminationState.Terminated != nil && cs.LastTerminationState.Terminated.Reason == "OOMKilled" {
				st.ExitCode = cs.LastTerminationState.Terminated.ExitCode
				return sanitizeRunnerPodStatus(st), runnerCheckFailed, fmt.Sprintf("runner container killed (%s exit=%d)", cs.LastTerminationState.Terminated.Reason, cs.LastTerminationState.Terminated.ExitCode)
			}
			if isFatalWaitingReason(reason) {
				if cs.LastTerminationState.Terminated != nil && cs.LastTerminationState.Terminated.ExitCode != 0 {
					st.ExitCode = cs.LastTerminationState.Terminated.ExitCode
				}
				return sanitizeRunnerPodStatus(st), runnerCheckFailed, fmt.Sprintf("runner container failed before starting (%s)", reason)
			}
		}
	}

	if pod.Status.Phase == corev1.PodFailed {
		if st.WaitingReason == "" {
			st.WaitingReason = pod.Status.Reason
		}
		if st.WaitingMessage == "" {
			st.WaitingMessage = redact.Sanitize(pod.Status.Message)
		}
		return sanitizeRunnerPodStatus(st), runnerCheckFailed, "runner pod entered Failed phase"
	}

	return sanitizeRunnerPodStatus(st), runnerCheckPending, ""
}

func buildRunnerPodStatus(pod *corev1.Pod, events []ClusterEvent) RunnerPodStatus {
	if pod == nil {
		return RunnerPodStatus{
			Conditions:   []PodCondition{},
			RecentEvents: cloneClusterEvents(events),
		}
	}
	conditions := make([]PodCondition, 0, len(pod.Status.Conditions))
	for _, cond := range pod.Status.Conditions {
		conditions = append(conditions, PodCondition{
			Type:    string(cond.Type),
			Status:  string(cond.Status),
			Reason:  cond.Reason,
			Message: redact.Sanitize(cond.Message),
		})
	}
	return RunnerPodStatus{
		Name:         pod.Name,
		Namespace:    pod.Namespace,
		Phase:        string(pod.Status.Phase),
		Conditions:   conditions,
		RecentEvents: cloneClusterEvents(events),
	}
}

func isFatalWaitingReason(reason string) bool {
	switch reason {
	case "ImagePullBackOff",
		"ErrImagePull",
		"InvalidImageName",
		"CrashLoopBackOff",
		"CreateContainerConfigError",
		"CreateContainerError",
		"RunContainerError",
		"OOMKilled":
		return true
	default:
		return false
	}
}

func (c *KubeClient) recentPodEvents(ctx context.Context, kubeconfig, namespace, podName string, limit int) []ClusterEvent {
	events, err := c.ListEvents(ctx, kubeconfig, namespace)
	if err != nil || len(events) == 0 {
		return []ClusterEvent{}
	}
	filtered := make([]ClusterEvent, 0, len(events))
	for _, ev := range events {
		if ev.InvolvedName == podName {
			filtered = append(filtered, ev)
		}
	}
	return lastSanitizedEvents(filtered, limit)
}

func monitoringNSPriority(ns string) int {
	if p, ok := preferredMonitoringNamespaces[strings.ToLower(strings.TrimSpace(ns))]; ok {
		return p
	}
	return 100
}

func matchesMonitoringComponent(component, name string, labels map[string]string) bool {
	lowerName := strings.ToLower(strings.TrimSpace(name))
	appName := strings.ToLower(strings.TrimSpace(labels["app.kubernetes.io/name"]))
	appLabel := strings.ToLower(strings.TrimSpace(labels["app"]))
	compLabel := strings.ToLower(strings.TrimSpace(labels["app.kubernetes.io/component"]))

	switch component {
	case "prometheus":
		for _, excluded := range []string{"alertmanager", "operator", "node-exporter", "blackbox", "pushgateway", "adapter", "kube-state"} {
			if strings.Contains(lowerName, excluded) || strings.Contains(appName, excluded) {
				return false
			}
		}
		if appName == "prometheus" || appLabel == "prometheus" || compLabel == "prometheus" {
			return true
		}
		return strings.Contains(lowerName, "prometheus")
	case "dcgm-exporter":
		if appName == "dcgm-exporter" || appName == "nvidia-dcgm-exporter" || appLabel == "dcgm-exporter" || appLabel == "nvidia-dcgm-exporter" {
			return true
		}
		return strings.Contains(lowerName, "dcgm-exporter") || strings.Contains(lowerName, "dcgm")
	case "grafana":
		for _, excluded := range []string{"operator", "agent", "alloy", "loki", "tempo"} {
			if strings.Contains(lowerName, excluded) || strings.Contains(appName, excluded) {
				return false
			}
		}
		if appName == "grafana" || appLabel == "grafana" {
			return true
		}
		return strings.Contains(lowerName, "grafana")
	default:
		return false
	}
}

func formatServiceEndpoint(svc corev1.Service) string {
	host := fmt.Sprintf("%s.%s.svc.cluster.local", svc.Name, svc.Namespace)
	if len(svc.Spec.Ports) > 0 && svc.Spec.Ports[0].Port > 0 {
		return fmt.Sprintf("http://%s:%d", host, svc.Spec.Ports[0].Port)
	}
	return "http://" + host
}

func (c *KubeClient) validateWorkloadNamespace(namespace string) error {
	if namespace == "" {
		return errors.New("namespace is required")
	}
	if IsProtectedNamespace(namespace, c.storageNamespace) {
		return fmt.Errorf("refusing to mutate protected namespace %q", namespace)
	}
	poolPrefix := c.effectivePoolPrefix("")
	if strings.HasPrefix(namespace, c.namespacePrefix) || (poolPrefix != "" && strings.HasPrefix(namespace, poolPrefix)) {
		return nil
	}
	return fmt.Errorf("workload namespace %q must have prefix %q or %q", namespace, c.namespacePrefix, poolPrefix)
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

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
	"os"
	"path/filepath"
	"strings"
	"sync"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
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
		return ClusterHealth{}, fmt.Errorf("list nodes: %w", err)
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
		return nil, fmt.Errorf("list cluster nodes: %w", err)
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
		return DynamoDeploymentStatus{}, fmt.Errorf("get DynamoGraphDeployment %s/%s: %w", namespace, name, err)
	}
	return extractDynamoDeploymentStatus(obj), nil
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

func isNodeReady(n corev1.Node) bool {
	for _, cond := range n.Status.Conditions {
		if cond.Type == corev1.NodeReady {
			return cond.Status == corev1.ConditionTrue
		}
	}
	return false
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

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package k8s

import (
	"context"
	"strings"
)

// ClusterTarget identifies a target Kubernetes cluster and optional inline kubeconfig YAML.
type ClusterTarget struct {
	ID         string
	Kubeconfig string
}

// GPUGroup summarizes discovered accelerators of a single vendor/resource type.
type GPUGroup struct {
	Vendor          string `json:"vendor"`
	ResourceName    string `json:"resourceName"`
	NodeCount       int    `json:"nodeCount"`
	TotalGPUs       int    `json:"totalGpus"`
	AllocatableGPUs int    `json:"allocatableGpus,omitempty"`
}

// ClusterHealth summarizes live API server connectivity, version, and node readiness.
type ClusterHealth struct {
	Healthy    bool   `json:"healthy"`
	Version    string `json:"version"`
	NodeCount  int    `json:"nodeCount"`
	ReadyNodes int    `json:"readyNodes"`
	Message    string `json:"message"`
}

// DynamoPlatformStatus describes the installed NVIDIA Dynamo operator & chart state.
type DynamoPlatformStatus struct {
	Installed  bool   `json:"installed"`
	Namespace  string `json:"namespace"`
	Version    string `json:"version"`
	GroveReady bool   `json:"groveReady"`
	KaiEnabled bool   `json:"kaiEnabled"`
	Message    string `json:"message"`
}

// DynamoDeploymentStatus summarizes the observed state of a DynamoGraphDeployment CR.
type DynamoDeploymentStatus struct {
	Name      string `json:"name"`
	Namespace string `json:"namespace"`
	Phase     string `json:"phase"`
	Ready     bool   `json:"ready"`
	Message   string `json:"message"`
}

// PVCRequest describes a PersistentVolumeClaim managed in the storage namespace.
type PVCRequest struct {
	Name      string
	Namespace string
	Capacity  string
	Kind      string
	Labels    map[string]string
}

// ClusterClient abstracts Kubernetes API operations per cluster.
type ClusterClient interface {
	CheckConnectivity(ctx context.Context, kubeconfig string) (ClusterHealth, error)
	DiscoverGPUs(ctx context.Context, target ClusterTarget) ([]GPUGroup, error)
	GetDynamoPlatformStatus(ctx context.Context, target ClusterTarget) (DynamoPlatformStatus, error)
	ApplyManifest(ctx context.Context, target ClusterTarget, namespace, manifest string) error
	GetDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) (DynamoDeploymentStatus, error)
	WatchDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) (<-chan DynamoDeploymentStatus, error)
	DeleteDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) error
	EnsureNamespace(ctx context.Context, target ClusterTarget, namespace string, labels map[string]string) error
	DeleteNamespace(ctx context.Context, target ClusterTarget, namespace string) error
	EnsurePVC(ctx context.Context, target ClusterTarget, req PVCRequest) error
	DeletePVC(ctx context.Context, target ClusterTarget, namespace, name string) error
}

// StubClient provides a deterministic in-memory ClusterClient for local dev and tests.
type StubClient struct{}

// NewStubClient returns a StubClient ready for local development and tests.
func NewStubClient() *StubClient {
	return &StubClient{}
}

func (c *StubClient) CheckConnectivity(_ context.Context, kubeconfig string) (ClusterHealth, error) {
	_ = strings.TrimSpace(kubeconfig)
	return ClusterHealth{
		Healthy:    true,
		Version:    "v1.31.0-stub",
		NodeCount:  2,
		ReadyNodes: 2,
		Message:    "connected (stub)",
	}, nil
}

func (c *StubClient) DiscoverGPUs(_ context.Context, _ ClusterTarget) ([]GPUGroup, error) {
	return []GPUGroup{
		{
			Vendor:          "nvidia",
			ResourceName:    "nvidia.com/gpu",
			NodeCount:       2,
			TotalGPUs:       8,
			AllocatableGPUs: 8,
		},
	}, nil
}

func (c *StubClient) GetDynamoPlatformStatus(_ context.Context, _ ClusterTarget) (DynamoPlatformStatus, error) {
	return DynamoPlatformStatus{
		Installed:  true,
		Namespace:  "dynamo-system",
		Version:    "v0.3.2",
		GroveReady: true,
		KaiEnabled: false,
		Message:    "dynamo-platform ready (stub)",
	}, nil
}

func (c *StubClient) ApplyManifest(_ context.Context, _ ClusterTarget, _, _ string) error {
	return nil
}

func (c *StubClient) GetDynamoDeployment(_ context.Context, _ ClusterTarget, namespace, name string) (DynamoDeploymentStatus, error) {
	if name == "" {
		name = "dynamo"
	}
	return DynamoDeploymentStatus{
		Name:      name,
		Namespace: namespace,
		Phase:     "ready",
		Ready:     true,
		Message:   "DynamoGraphDeployment ready (stub)",
	}, nil
}

func (c *StubClient) WatchDynamoDeployment(ctx context.Context, target ClusterTarget, namespace, name string) (<-chan DynamoDeploymentStatus, error) {
	ch := make(chan DynamoDeploymentStatus, 1)
	st, err := c.GetDynamoDeployment(ctx, target, namespace, name)
	if err == nil {
		ch <- st
	}
	close(ch)
	return ch, nil
}

func (c *StubClient) DeleteDynamoDeployment(_ context.Context, _ ClusterTarget, _, _ string) error {
	return nil
}

func (c *StubClient) EnsureNamespace(_ context.Context, _ ClusterTarget, _ string, _ map[string]string) error {
	return nil
}

func (c *StubClient) DeleteNamespace(_ context.Context, _ ClusterTarget, _ string) error {
	return nil
}

func (c *StubClient) EnsurePVC(_ context.Context, _ ClusterTarget, _ PVCRequest) error {
	return nil
}

func (c *StubClient) DeletePVC(_ context.Context, _ ClusterTarget, _, _ string) error {
	return nil
}

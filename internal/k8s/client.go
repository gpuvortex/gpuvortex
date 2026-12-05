// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package k8s

import (
	"context"
	"strings"
)

// GPUGroup summarizes discovered accelerators of a single vendor/resource type.
type GPUGroup struct {
	Vendor       string `json:"vendor"`
	ResourceName string `json:"resourceName"`
	NodeCount    int    `json:"nodeCount"`
	TotalGPUs    int    `json:"totalGpus"`
}

// DynamoPlatformStatus describes the installed NVIDIA Dynamo operator & chart state.
type DynamoPlatformStatus struct {
	Installed   bool   `json:"installed"`
	Namespace   string `json:"namespace"`
	Version     string `json:"version"`
	GroveReady  bool   `json:"groveReady"`
	KaiEnabled  bool   `json:"kaiEnabled"`
	Message     string `json:"message"`
}

// ClusterClient abstracts Kubernetes API and Helm operations per cluster.
type ClusterClient interface {
	CheckConnectivity(ctx context.Context, kubeconfig string) error
	DiscoverGPUs(ctx context.Context, clusterID string) ([]GPUGroup, error)
	GetDynamoPlatformStatus(ctx context.Context, clusterID string) (DynamoPlatformStatus, error)
	ApplyManifest(ctx context.Context, clusterID, namespace, manifest string) error
	DeleteNamespace(ctx context.Context, clusterID, namespace string) error
}

// StubClient provides a deterministic in-memory ClusterClient for local dev and tests.
type StubClient struct{}

// NewStubClient returns a StubClient ready for local development and tests.
func NewStubClient() *StubClient {
	return &StubClient{}
}

func (c *StubClient) CheckConnectivity(_ context.Context, kubeconfig string) error {
	if strings.TrimSpace(kubeconfig) == "" {
		return nil
	}
	return nil
}

func (c *StubClient) DiscoverGPUs(_ context.Context, _ string) ([]GPUGroup, error) {
	return []GPUGroup{
		{
			Vendor:       "nvidia",
			ResourceName: "nvidia.com/gpu",
			NodeCount:    2,
			TotalGPUs:    8,
		},
	}, nil
}

func (c *StubClient) GetDynamoPlatformStatus(_ context.Context, _ string) (DynamoPlatformStatus, error) {
	return DynamoPlatformStatus{
		Installed:  true,
		Namespace:  "dynamo-system",
		Version:    "v0.3.2",
		GroveReady: true,
		KaiEnabled: false,
		Message:    "dynamo-platform ready (stub)",
	}, nil
}

func (c *StubClient) ApplyManifest(_ context.Context, _, _, _ string) error {
	return nil
}

func (c *StubClient) DeleteNamespace(_ context.Context, _, _ string) error {
	return nil
}

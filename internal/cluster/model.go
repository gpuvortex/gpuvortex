// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package cluster

import "github.com/gpuvortex/gpuvortex/internal/k8s"

// CreateClusterRequest defines the payload to register a Kubernetes cluster.
type CreateClusterRequest struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Kubeconfig  string `json:"kubeconfig"`
}

// ClusterNodesResponse reports live node health, pressure, taint, and RuntimeClass diagnostics.
type ClusterNodesResponse struct {
	ClusterID      string                 `json:"clusterId"`
	InventoryLevel string                 `json:"inventoryLevel"`
	Summary        k8s.ClusterNodeSummary `json:"summary"`
	Nodes          []k8s.NodeInfo         `json:"nodes"`
	Warnings       []string               `json:"warnings"`
}

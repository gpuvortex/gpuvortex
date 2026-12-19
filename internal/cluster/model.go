// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package cluster

import "github.com/gpuvortex/gpuvortex/internal/k8s"

// APIError carries an explicit HTTP status code, machine-readable error code, optional field, and hint.
type APIError struct {
	Status  int
	Code    string
	Message string
	Field   string
	Hint    string
}

func (e *APIError) Error() string {
	return e.Message
}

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

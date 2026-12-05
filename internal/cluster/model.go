// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package cluster

// CreateClusterRequest defines the payload to register a Kubernetes cluster.
type CreateClusterRequest struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Kubeconfig  string `json:"kubeconfig"`
}

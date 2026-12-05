// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package storage

// CreateVolumeRequest defines a storage volume registration request.
type CreateVolumeRequest struct {
	ClusterID string `json:"clusterId"`
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	Namespace string `json:"namespace"`
	Capacity  string `json:"capacity"`
	Path      string `json:"path"`
}

// CreateModelCacheRequest defines a HuggingFace model cache entry request.
type CreateModelCacheRequest struct {
	ClusterID string `json:"clusterId"`
	VolumeID  string `json:"volumeId"`
	RepoID    string `json:"repoId"`
	Revision  string `json:"revision"`
}

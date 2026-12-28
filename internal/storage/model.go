// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package storage

import (
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

const (
	StatusPending     = "pending"
	StatusDownloading = "downloading"
	StatusReady       = "ready"
	StatusStale       = "stale"
	StatusDeleting    = "deleting"
	StatusFailed      = "failed"
)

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

// CreateVolumeRequest defines a storage volume registration request.
type CreateVolumeRequest struct {
	ClusterID string `json:"clusterId"`
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	Namespace string `json:"namespace"`
	Capacity  string `json:"capacity"`
	Path      string `json:"path"`
}

// AdoptVolumeRequest describes an existing cluster storage volume to register without creating a PVC.
type AdoptVolumeRequest struct {
	ClusterID    string `json:"clusterId"`
	Name         string `json:"name"`
	Kind         string `json:"kind,omitempty"`
	Namespace    string `json:"namespace,omitempty"`
	Capacity     string `json:"capacity,omitempty"`
	StorageClass string `json:"storageClass,omitempty"`
	Path         string `json:"path,omitempty"`
}

// CreateModelCacheRequest defines a HuggingFace model cache entry request.
type CreateModelCacheRequest struct {
	ClusterID string `json:"clusterId"`
	VolumeID  string `json:"volumeId"`
	RepoID    string `json:"repoId"`
	Revision  string `json:"revision"`
}

// DeleteModelCacheResponse reports the outcome of removing a cached model entry.
type DeleteModelCacheResponse struct {
	Deleted               bool   `json:"deleted"`
	ID                    string `json:"id"`
	SharedSourcePreserved bool   `json:"sharedSourcePreserved"`
	JobName               string `json:"jobName"`
}

// VolumeScanResponse summarizes a storage volume scan and reconciliation pass.
type VolumeScanResponse struct {
	Volume         store.VolumeRecord       `json:"volume"`
	ScannedAt      string                   `json:"scannedAt"`
	ScannedNodes   []string                 `json:"scannedNodes"`
	Artifacts      []k8s.VolumeScanArtifact `json:"artifacts"`
	UpdatedEntries int                      `json:"updatedEntries"`
	HealedCount    int                      `json:"healedCount"`
	StaleCount     int                      `json:"staleCount"`
	Items          []store.ModelCacheRecord `json:"items"`
}

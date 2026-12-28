// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package cluster

import (
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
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

// AdoptVolumeSpec describes an existing cluster storage volume to adopt during cluster registration.
type AdoptVolumeSpec struct {
	Name         string `json:"name"`
	Kind         string `json:"kind,omitempty"`
	Capacity     string `json:"capacity,omitempty"`
	StorageClass string `json:"storageClass,omitempty"`
	Path         string `json:"path,omitempty"`
	Namespace    string `json:"namespace,omitempty"`
}

// CreateClusterRequest defines the payload to register a Kubernetes cluster.
type CreateClusterRequest struct {
	Name               string            `json:"name"`
	Description        string            `json:"description"`
	Kubeconfig         string            `json:"kubeconfig"`
	AdoptVolumes       []AdoptVolumeSpec `json:"adoptVolumes,omitempty"`
	ScanAdoptedVolumes bool              `json:"scanAdoptedVolumes,omitempty"`
}

// AdoptedVolumeScanSummary summarizes an optional post-adoption scan for one volume.
type AdoptedVolumeScanSummary struct {
	VolumeID       string `json:"volumeId"`
	VolumeName     string `json:"volumeName"`
	ScannedAt      string `json:"scannedAt,omitempty"`
	ArtifactsFound int    `json:"artifactsFound"`
	UpdatedEntries int    `json:"updatedEntries"`
	HealedCount    int    `json:"healedCount"`
	StaleCount     int    `json:"staleCount"`
	Warning        string `json:"warning,omitempty"`
}

// CreateClusterResponse extends ClusterRecord with optional adopted volume metadata.
// When adoptVolumes is omitted, the JSON shape matches store.ClusterRecord verbatim.
type CreateClusterResponse struct {
	store.ClusterRecord
	AdoptedVolumeIDs []string                   `json:"adoptedVolumeIds,omitempty"`
	AdoptedVolumes   []store.VolumeRecord       `json:"adoptedVolumes,omitempty"`
	ScanResults      []AdoptedVolumeScanSummary `json:"scanResults,omitempty"`
	ScanWarnings     []string                   `json:"scanWarnings,omitempty"`
}

// ClusterProbeRequest defines the payload for a stateless read-only cluster pre-registration probe.
type ClusterProbeRequest struct {
	Kubeconfig       string `json:"kubeconfig"`
	StorageNamespace string `json:"storageNamespace,omitempty"`
	PrometheusURL    string `json:"prometheusUrl,omitempty"`
}

// SetupHint provides a copy-paste remediation or inspection command without modifying the target cluster.
type SetupHint struct {
	Component string `json:"component"`
	Severity  string `json:"severity"`
	Title     string `json:"title"`
	Summary   string `json:"summary"`
	Command   string `json:"command"`
	DocsURL   string `json:"docsUrl,omitempty"`
}

// ClusterProbeResponse reports read-only cluster connectivity, GPU inventory, Dynamo readiness,
// reusable storage artifacts, monitoring stack status, setup hints, and redacted warnings.
type ClusterProbeResponse struct {
	Ready          bool                            `json:"ready"`
	K8sVersion     string                          `json:"k8sVersion,omitempty"`
	GPUs           []k8s.GPUGroup                  `json:"gpus"`
	NodeSummary    k8s.ClusterNodeSummary          `json:"nodeSummary"`
	InventoryLevel string                          `json:"inventoryLevel"`
	Dynamo         k8s.DynamoPlatformStatus        `json:"dynamo"`
	StorageReuse   k8s.StorageReuseProbe           `json:"storageReuse"`
	Monitoring     telemetry.MonitoringProbeStatus `json:"monitoring"`
	SetupHints     []SetupHint                     `json:"setupHints"`
	Warnings       []string                        `json:"warnings"`
}

// ClusterNodesResponse reports live node health, pressure, taint, and RuntimeClass diagnostics.
type ClusterNodesResponse struct {
	ClusterID      string                 `json:"clusterId"`
	InventoryLevel string                 `json:"inventoryLevel"`
	Summary        k8s.ClusterNodeSummary `json:"summary"`
	Nodes          []k8s.NodeInfo         `json:"nodes"`
	Warnings       []string               `json:"warnings"`
}

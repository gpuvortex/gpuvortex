// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package telemetry

// StackComponent reports one observability stack component's probed health and ownership.
type StackComponent struct {
	Name        string `json:"name"`
	Status      string `json:"status"`
	Source      string `json:"source"`
	Detected    bool   `json:"detected"`
	Namespace   string `json:"namespace,omitempty"`
	ServiceName string `json:"serviceName,omitempty"`
	Endpoint    string `json:"endpoint,omitempty"`
	Detail      string `json:"detail,omitempty"`
}

// NodeGPUMetrics summarizes live DCGM GPU metrics matched to a Kubernetes node.
type NodeGPUMetrics struct {
	ClusterID         string   `json:"clusterId"`
	ClusterName       string   `json:"clusterName"`
	NodeName          string   `json:"nodeName"`
	MatchedLabel      string   `json:"matchedLabel,omitempty"`
	GPUUtilizationPct *float64 `json:"gpuUtilizationPct,omitempty"`
	MemoryUsedMiB     *float64 `json:"memoryUsedMiB,omitempty"`
	MemoryFreeMiB     *float64 `json:"memoryFreeMiB,omitempty"`
}

// PrometheusStatus summarizes live Prometheus HTTP probing and matched node GPU metrics.
type PrometheusStatus struct {
	Configured  bool             `json:"configured"`
	Reachable   bool             `json:"reachable"`
	Status      string           `json:"status"`
	Endpoint    string           `json:"endpoint,omitempty"`
	Detail      string           `json:"detail,omitempty"`
	NodeMetrics []NodeGPUMetrics `json:"nodeMetrics,omitempty"`
}

// MonitoringProbeStatus summarizes a single-cluster observability stack and Prometheus readiness probe.
type MonitoringProbeStatus struct {
	StackComponents []StackComponent  `json:"stackComponents"`
	Prometheus      *PrometheusStatus `json:"prometheus,omitempty"`
	Warnings        []string          `json:"warnings,omitempty"`
}

// OverviewResponse summarizes cluster, GPU, deployment, and live monitoring state.
type OverviewResponse struct {
	Clusters        int               `json:"clusters"`
	TotalGPUs       int               `json:"totalGpus"`
	Deployments     int               `json:"deployments"`
	StorageVolumes  int               `json:"storageVolumes"`
	CachedModels    int               `json:"cachedModels"`
	StackComponents []StackComponent  `json:"stackComponents"`
	Prometheus      *PrometheusStatus `json:"prometheus,omitempty"`
	Warnings        []string          `json:"warnings,omitempty"`
}

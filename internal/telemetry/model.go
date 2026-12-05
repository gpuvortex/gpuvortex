// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package telemetry

// StackComponent reports one observability stack component's health and ownership.
type StackComponent struct {
	Name   string `json:"name"`
	Status string `json:"status"`
	Source string `json:"source"`
}

// OverviewResponse summarizes cluster, GPU, deployment, and monitoring state.
type OverviewResponse struct {
	Clusters        int              `json:"clusters"`
	TotalGPUs       int              `json:"totalGpus"`
	Deployments     int              `json:"deployments"`
	StorageVolumes  int              `json:"storageVolumes"`
	CachedModels    int              `json:"cachedModels"`
	StackComponents []StackComponent `json:"stackComponents"`
}

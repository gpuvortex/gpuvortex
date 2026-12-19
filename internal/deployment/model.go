// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Preset constants supported by the NVIDIA Dynamo graph renderer.
const (
	PresetAggregated    = "dynamo-agg"
	PresetKVRouter      = "dynamo-kv-router"
	PresetDisaggregated = "dynamo-disagg"
)

// Engine constants supported by Dynamo workers.
const (
	EngineVLLM   = "vllm"
	EngineSGLang = "sglang"
	EngineTRTLLM = "trtllm"
)

// Type aliases sharing persistence models without introducing package cycles.
type RoleConfig = store.RoleConfig
type DeploymentRoles = store.DeploymentRoles
type AutoscalingConfig = store.AutoscalingConfig
type PreviewDeploymentRequest = CreateDeploymentRequest

// APIError carries an explicit HTTP status code and machine-readable error code.
type APIError struct {
	Status  int
	Code    string
	Message string
}

func (e *APIError) Error() string {
	return e.Message
}

// CreateDeploymentRequest specifies a DynamoGraphDeployment to render, plan, or deploy.
type CreateDeploymentRequest struct {
	Name                string              `json:"name"`
	ClusterID           string              `json:"clusterId"`
	Model               string              `json:"model"`
	Preset              string              `json:"preset"`
	Engine              string              `json:"engine"`
	Replicas            int                 `json:"replicas"`
	TensorParallelSize  int                 `json:"tensorParallelSize"`
	Roles               *DeploymentRoles    `json:"roles,omitempty"`
	Autoscaling         *AutoscalingConfig  `json:"autoscaling,omitempty"`
	ModelCacheVolumeID  string              `json:"modelCacheVolumeId,omitempty"`
	EvaluationMode      bool                `json:"evaluationMode,omitempty"`
	PlanID              string              `json:"planId,omitempty"`
	ExpectedDigest      string              `json:"expectedDigest,omitempty"`
	Quantization        string              `json:"quantization,omitempty"`
	ModelParamsBillions float64             `json:"modelParamsBillions,omitempty"`
	GPUMemoryGiB        float64             `json:"gpuMemoryGiB,omitempty"`
	RuntimeClassName    string              `json:"runtimeClassName,omitempty"`
	Tolerations         []k8s.NodeTaint     `json:"-"`
	ModelCacheVolume    *store.VolumeRecord `json:"-"`
}

// RenderedManifest holds the rendered DynamoGraphDeployment and derived coordinates.
type RenderedManifest struct {
	Namespace            string                        `json:"namespace"`
	EndpointURL          string                        `json:"endpointUrl"`
	Manifest             string                        `json:"manifest"`
	ResolvedRuntimeClass string                        `json:"resolvedRuntimeClass,omitempty"`
	AutoTolerations      []k8s.NodeTaint               `json:"autoTolerations,omitempty"`
	Preflight            *k8s.PlacementPreflightResult `json:"preflight,omitempty"`
}

// DeploymentPlanResponse returns a persisted frozen deployment plan with capacity and preflight checks.
type DeploymentPlanResponse struct {
	PlanID     string                        `json:"planId"`
	PlanDigest string                        `json:"planDigest"`
	ClusterID  string                        `json:"clusterId"`
	Namespace  string                        `json:"namespace"`
	ExpiresAt  time.Time                     `json:"expiresAt"`
	Capacity   CapacityEstimateResponse      `json:"capacity"`
	Preflight  *k8s.PlacementPreflightResult `json:"preflight,omitempty"`
	Manifest   string                        `json:"manifest"`
	Warnings   []string                      `json:"warnings,omitempty"`
}

// DeploymentCreateResponse preserves all v0.1.0 DeploymentRecord fields plus optional preflight and capacity details.
type DeploymentCreateResponse struct {
	store.DeploymentRecord
	Warnings  []string                      `json:"warnings,omitempty"`
	Preflight *k8s.PlacementPreflightResult `json:"preflight,omitempty"`
	Capacity  *CapacityEstimateResponse     `json:"capacity,omitempty"`
}

// DeleteDeploymentResponse reports synchronous (200 OK) or asynchronous (202 Accepted) deployment teardown state.
type DeleteDeploymentResponse struct {
	Deleted bool   `json:"deleted"`
	ID      string `json:"id"`
	Status  string `json:"status"`
	Message string `json:"message,omitempty"`
}

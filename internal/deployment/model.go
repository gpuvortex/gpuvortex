// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"encoding/json"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// Preset constants supported by the NVIDIA Dynamo graph renderer.
const (
	PresetAggregated    = "dynamo-agg"
	PresetKVRouter      = "dynamo-kv-router"
	PresetDisaggregated = "dynamo-disagg"
	PresetWideEP        = "dynamo-wide-ep"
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
type DeploymentPlan = store.DeploymentPlan
type PreviewDeploymentRequest = CreateDeploymentRequest

// ConflictInfo describes an existing deployment that caused a duplicate-name conflict.
type ConflictInfo struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Status    string `json:"status"`
	Namespace string `json:"namespace"`
}

// APIError carries an explicit HTTP status code, machine-readable error code, optional field, hint, and conflict details.
type APIError struct {
	Status        int
	Code          string
	Message       string
	Field         string
	Hint          string
	ConflictState *ConflictInfo
}

func (e *APIError) Error() string {
	return e.Message
}

// CreateOptions controls policy gates during deployment creation.
type CreateOptions struct {
	// RequirePlanForDisagg enforces frozen plan verification for dynamo-disagg and dynamo-wide-ep deployments.
	RequirePlanForDisagg bool
}

// LogsRequest specifies bounded pod log fetch parameters.
type LogsRequest struct {
	Pod        string
	Container  string
	TailLines  int64
	LimitBytes int64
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
	GPUSku              string              `json:"gpuSku,omitempty"`
	RuntimeClassName    string              `json:"runtimeClassName,omitempty"`
	EstimateRunID       string              `json:"estimateRunId,omitempty"`
	Workload            json.RawMessage     `json:"workload,omitempty"`
	Candidates          json.RawMessage     `json:"candidates,omitempty"`
	SelectedCandidateID string              `json:"selectedCandidateId,omitempty"`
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
	PlanID              string                        `json:"planId"`
	PlanDigest          string                        `json:"planDigest"`
	ClusterID           string                        `json:"clusterId"`
	Namespace           string                        `json:"namespace"`
	Name                string                        `json:"name,omitempty"`
	Status              string                        `json:"status,omitempty"`
	EstimateRunID       string                        `json:"estimateRunId,omitempty"`
	SelectedCandidateID string                        `json:"selectedCandidateId,omitempty"`
	CreatedAt           time.Time                     `json:"createdAt,omitempty"`
	ExpiresAt           time.Time                     `json:"expiresAt"`
	Capacity            CapacityEstimateResponse      `json:"capacity"`
	Preflight           *k8s.PlacementPreflightResult `json:"preflight,omitempty"`
	Manifest            string                        `json:"manifest"`
	Warnings            []string                      `json:"warnings,omitempty"`
}

// DeploymentPlanSummary is a compact, read-time projected view of a saved deployment plan (omits bulky manifest).
type DeploymentPlanSummary struct {
	ID                  string    `json:"id"`
	Name                string    `json:"name,omitempty"`
	ClusterID           string    `json:"clusterId"`
	Digest              string    `json:"digest"`
	Status              string    `json:"status"`
	StoredStatus        string    `json:"storedStatus,omitempty"`
	DeploymentID        string    `json:"deploymentId,omitempty"`
	DeploymentStatus    string    `json:"deploymentStatus,omitempty"`
	IsTerminal          bool      `json:"isTerminal"`
	EstimateRunID       string    `json:"estimateRunId,omitempty"`
	SelectedCandidateID string    `json:"selectedCandidateId,omitempty"`
	Model               string    `json:"model,omitempty"`
	Preset              string    `json:"preset,omitempty"`
	Engine              string    `json:"engine,omitempty"`
	CreatedAt           time.Time `json:"createdAt"`
	ExpiresAt           time.Time `json:"expiresAt"`
	UpdatedAt           string    `json:"updatedAt,omitempty"`
}

// DeploymentPlanDetail returns a saved deployment plan snapshot with read-time projected lifecycle status.
type DeploymentPlanDetail struct {
	DeploymentPlanSummary
	RequestJSON    string                        `json:"requestJson"`
	Manifest       string                        `json:"manifest,omitempty"`
	PreflightJSON  string                        `json:"preflightJson"`
	CapacityJSON   string                        `json:"capacityJson"`
	WorkloadJSON   string                        `json:"workloadJson,omitempty"`
	CandidatesJSON string                        `json:"candidatesJson,omitempty"`
	Request        *CreateDeploymentRequest      `json:"request,omitempty"`
	Preflight      *k8s.PlacementPreflightResult `json:"preflight,omitempty"`
	Capacity       *CapacityEstimateResponse     `json:"capacity,omitempty"`
	Workload       json.RawMessage               `json:"workload,omitempty"`
	Candidates     json.RawMessage               `json:"candidates,omitempty"`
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

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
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

// CreateDeploymentRequest specifies a DynamoGraphDeployment to render or deploy.
type CreateDeploymentRequest struct {
	Name               string          `json:"name"`
	ClusterID          string          `json:"clusterId"`
	Model              string          `json:"model"`
	Preset             string          `json:"preset"`
	Engine             string          `json:"engine"`
	Replicas           int             `json:"replicas"`
	TensorParallelSize int             `json:"tensorParallelSize"`
	RuntimeClassName   string          `json:"runtimeClassName,omitempty"`
	Tolerations        []k8s.NodeTaint `json:"-"`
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

// DeploymentCreateResponse preserves all v0.1.0 DeploymentRecord fields plus optional preflight details.
type DeploymentCreateResponse struct {
	store.DeploymentRecord
	Warnings  []string                      `json:"warnings,omitempty"`
	Preflight *k8s.PlacementPreflightResult `json:"preflight,omitempty"`
}

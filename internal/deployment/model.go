// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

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
	Name               string `json:"name"`
	ClusterID          string `json:"clusterId"`
	Model              string `json:"model"`
	Preset             string `json:"preset"`
	Engine             string `json:"engine"`
	Replicas           int    `json:"replicas"`
	TensorParallelSize int    `json:"tensorParallelSize"`
}

// RenderedManifest holds the rendered DynamoGraphDeployment and derived coordinates.
type RenderedManifest struct {
	Namespace   string `json:"namespace"`
	EndpointURL string `json:"endpointUrl"`
	Manifest    string `json:"manifest"`
}

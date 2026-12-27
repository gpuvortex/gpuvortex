// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/deployment"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

type deploymentSummaryView struct {
	ID                 string                        `json:"id"`
	Name               string                        `json:"name"`
	ClusterID          string                        `json:"clusterId"`
	Namespace          string                        `json:"namespace"`
	Model              string                        `json:"model"`
	Preset             string                        `json:"preset"`
	Engine             string                        `json:"engine"`
	Replicas           int                           `json:"replicas"`
	TensorParallelSize int                           `json:"tensorParallelSize"`
	Roles              *store.DeploymentRoles        `json:"roles,omitempty"`
	Autoscaling        *store.AutoscalingConfig      `json:"autoscaling,omitempty"`
	PlanID             string                        `json:"planId,omitempty"`
	ModelCacheVolumeID string                        `json:"modelCacheVolumeId,omitempty"`
	Status             string                        `json:"status"`
	EndpointURL        string                        `json:"endpointUrl"`
	CreatedAt          time.Time                     `json:"createdAt"`
}

func summarizeDeployment(d store.DeploymentRecord) deploymentSummaryView {
	return deploymentSummaryView{
		ID:                 d.ID,
		Name:               d.Name,
		ClusterID:          d.ClusterID,
		Namespace:          d.Namespace,
		Model:              d.Model,
		Preset:             d.Preset,
		Engine:             d.Engine,
		Replicas:           d.Replicas,
		TensorParallelSize: d.TensorPar,
		Roles:              d.Roles,
		Autoscaling:        d.Autoscaling,
		PlanID:             d.PlanID,
		ModelCacheVolumeID: d.ModelCacheVolumeID,
		Status:             d.Status,
		EndpointURL:        d.EndpointURL,
		CreatedAt:          d.CreatedAt,
	}
}

type roleConfigArg struct {
	Replicas             int      `json:"replicas"`
	TPSnake              int      `json:"tensor_parallel_size"`
	TPCamel              int      `json:"tensorParallelSize"`
	PPSnake              int      `json:"pipeline_parallel_size"`
	PPCamel              int      `json:"pipelineParallelSize"`
	DPSnake              int      `json:"data_parallel_size"`
	DPCamel              int      `json:"dataParallelSize"`
	EPSnake              int      `json:"expert_parallel_size"`
	EPCamel              int      `json:"expertParallelSize"`
	DPAttentionSnake     bool     `json:"dp_attention"`
	DPAttentionCamel     bool     `json:"dpAttention"`
	WideEPBackendSnake   string   `json:"wide_ep_backend"`
	WideEPBackendCamel   string   `json:"wideEpBackend"`
	WideEPNumSlotsSnake  int      `json:"wide_ep_num_slots"`
	WideEPNumSlotsCamel  int      `json:"wideEpNumSlots"`
	MaxModelLenSnake     int      `json:"max_model_len"`
	MaxModelLenCamel     int      `json:"maxModelLen"`
	GPUMemUtilSnake      float64  `json:"gpu_memory_utilization"`
	GPUMemUtilCamel      float64  `json:"gpuMemoryUtilization"`
	EngineArgsSnake      []string `json:"engine_args"`
	EngineArgsCamel      []string `json:"engineArgs"`
}

func (r *roleConfigArg) toRoleConfig() *deployment.RoleConfig {
	if r == nil {
		return nil
	}
	tp := r.TPSnake
	if tp == 0 {
		tp = r.TPCamel
	}
	pp := r.PPSnake
	if pp == 0 {
		pp = r.PPCamel
	}
	dp := r.DPSnake
	if dp == 0 {
		dp = r.DPCamel
	}
	ep := r.EPSnake
	if ep == 0 {
		ep = r.EPCamel
	}
	ml := r.MaxModelLenSnake
	if ml == 0 {
		ml = r.MaxModelLenCamel
	}
	gu := r.GPUMemUtilSnake
	if gu == 0 {
		gu = r.GPUMemUtilCamel
	}
	args := r.EngineArgsSnake
	if len(args) == 0 {
		args = r.EngineArgsCamel
	}
	numSlots := r.WideEPNumSlotsSnake
	if numSlots == 0 {
		numSlots = r.WideEPNumSlotsCamel
	}
	return &deployment.RoleConfig{
		Replicas:             r.Replicas,
		TensorParallelSize:   tp,
		PipelineParallelSize: pp,
		DataParallelSize:     dp,
		ExpertParallelSize:   ep,
		DPAttention:          r.DPAttentionSnake || r.DPAttentionCamel,
		WideEPBackend:        firstNonEmpty(r.WideEPBackendSnake, r.WideEPBackendCamel),
		WideEPNumSlots:       numSlots,
		MaxModelLen:          ml,
		GPUMemoryUtilization: gu,
		EngineArgs:           args,
	}
}

type deploymentRolesArg struct {
	Worker  *roleConfigArg `json:"worker"`
	Prefill *roleConfigArg `json:"prefill"`
	Decode  *roleConfigArg `json:"decode"`
}

func (r *deploymentRolesArg) toDeploymentRoles() *deployment.DeploymentRoles {
	if r == nil {
		return nil
	}
	return &deployment.DeploymentRoles{
		Worker:  r.Worker.toRoleConfig(),
		Prefill: r.Prefill.toRoleConfig(),
		Decode:  r.Decode.toRoleConfig(),
	}
}

type autoscalingArg struct {
	Enabled           bool    `json:"enabled"`
	MinReplicasSnake  int     `json:"min_replicas"`
	MinReplicasCamel  int     `json:"minReplicas"`
	MaxReplicasSnake  int     `json:"max_replicas"`
	MaxReplicasCamel  int     `json:"maxReplicas"`
	TargetMetricSnake string  `json:"target_metric"`
	TargetMetricCamel string  `json:"targetMetric"`
	TargetValueSnake  float64 `json:"target_value"`
	TargetValueCamel  float64 `json:"targetValue"`
}

func (a *autoscalingArg) toAutoscalingConfig() *deployment.AutoscalingConfig {
	if a == nil {
		return nil
	}
	minR := a.MinReplicasSnake
	if minR == 0 {
		minR = a.MinReplicasCamel
	}
	maxR := a.MaxReplicasSnake
	if maxR == 0 {
		maxR = a.MaxReplicasCamel
	}
	tv := a.TargetValueSnake
	if tv == 0 {
		tv = a.TargetValueCamel
	}
	return &deployment.AutoscalingConfig{
		Enabled:      a.Enabled,
		MinReplicas:  minR,
		MaxReplicas:  maxR,
		TargetMetric: firstNonEmpty(a.TargetMetricSnake, a.TargetMetricCamel),
		TargetValue:  tv,
	}
}

type deploymentRequestArgs struct {
	Name                   string              `json:"name"`
	ClusterIDSnake         string              `json:"cluster_id"`
	ClusterIDCamel         string              `json:"clusterId"`
	Model                  string              `json:"model"`
	Preset                 string              `json:"preset"`
	Engine                 string              `json:"engine"`
	Replicas               int                 `json:"replicas"`
	TPSnake                int                 `json:"tensor_parallel_size"`
	TPCamel                int                 `json:"tensorParallelSize"`
	Roles                  *deploymentRolesArg `json:"roles"`
	Autoscaling            *autoscalingArg     `json:"autoscaling"`
	ModelCacheVolSnake     string              `json:"model_cache_volume_id"`
	ModelCacheVolCamel     string              `json:"modelCacheVolumeId"`
	EvaluationModeSnake    bool                `json:"evaluation_mode"`
	EvaluationModeCamel    bool                `json:"evaluationMode"`
	PlanIDSnake            string              `json:"plan_id"`
	PlanIDCamel            string              `json:"planId"`
	ExpectedDigestSnake    string              `json:"expected_digest"`
	ExpectedDigestCamel    string              `json:"expectedDigest"`
	Quantization           string              `json:"quantization"`
	ModelParamsSnake       float64             `json:"model_params_billions"`
	ModelParamsCamel       float64             `json:"modelParamsBillions"`
	GPUMemoryGiBSnake      float64             `json:"gpu_memory_gib"`
	GPUMemoryGiBCamel      float64             `json:"gpuMemoryGiB"`
	RuntimeClassNameSnake    string              `json:"runtime_class_name"`
	RuntimeClassNameCamel    string              `json:"runtimeClassName"`
	EstimateRunIDSnake       string              `json:"estimate_run_id"`
	EstimateRunIDCamel       string              `json:"estimateRunId"`
	Workload                 json.RawMessage     `json:"workload"`
	Candidates               json.RawMessage     `json:"candidates"`
	SelectedCandidateIDSnake string              `json:"selected_candidate_id"`
	SelectedCandidateIDCamel string              `json:"selectedCandidateId"`
}

func (a deploymentRequestArgs) toRequest() deployment.CreateDeploymentRequest {
	tp := a.TPSnake
	if tp == 0 {
		tp = a.TPCamel
	}
	mp := a.ModelParamsSnake
	if mp == 0 {
		mp = a.ModelParamsCamel
	}
	gm := a.GPUMemoryGiBSnake
	if gm == 0 {
		gm = a.GPUMemoryGiBCamel
	}
	return deployment.CreateDeploymentRequest{
		Name:                a.Name,
		ClusterID:           firstNonEmpty(a.ClusterIDSnake, a.ClusterIDCamel),
		Model:               a.Model,
		Preset:              a.Preset,
		Engine:              a.Engine,
		Replicas:            a.Replicas,
		TensorParallelSize:  tp,
		Roles:               a.Roles.toDeploymentRoles(),
		Autoscaling:         a.Autoscaling.toAutoscalingConfig(),
		ModelCacheVolumeID:  firstNonEmpty(a.ModelCacheVolSnake, a.ModelCacheVolCamel),
		EvaluationMode:      a.EvaluationModeSnake || a.EvaluationModeCamel,
		PlanID:              firstNonEmpty(a.PlanIDSnake, a.PlanIDCamel),
		ExpectedDigest:      firstNonEmpty(a.ExpectedDigestSnake, a.ExpectedDigestCamel),
		Quantization:        a.Quantization,
		ModelParamsBillions: mp,
		GPUMemoryGiB:        gm,
		RuntimeClassName:    firstNonEmpty(a.RuntimeClassNameSnake, a.RuntimeClassNameCamel),
		EstimateRunID:       firstNonEmpty(a.EstimateRunIDSnake, a.EstimateRunIDCamel),
		Workload:            a.Workload,
		Candidates:          a.Candidates,
		SelectedCandidateID: firstNonEmpty(a.SelectedCandidateIDSnake, a.SelectedCandidateIDCamel),
	}
}

func deploymentSchemaProperties(includePlan bool) map[string]any {
	roleSchema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"replicas":               map[string]any{"type": "integer", "minimum": 1},
			"tensor_parallel_size":   map[string]any{"type": "integer", "minimum": 1},
			"tensorParallelSize":     map[string]any{"type": "integer", "minimum": 1},
			"pipeline_parallel_size": map[string]any{"type": "integer", "minimum": 0},
			"pipelineParallelSize":   map[string]any{"type": "integer", "minimum": 0},
			"data_parallel_size":     map[string]any{"type": "integer", "minimum": 0},
			"dataParallelSize":       map[string]any{"type": "integer", "minimum": 0},
			"expert_parallel_size":   map[string]any{"type": "integer", "minimum": 0},
			"expertParallelSize":     map[string]any{"type": "integer", "minimum": 0},
			"dp_attention":           map[string]any{"type": "boolean"},
			"dpAttention":            map[string]any{"type": "boolean"},
			"wide_ep_backend":        map[string]any{"type": "string", "enum": []string{"", "deepep", "nccl"}},
			"wideEpBackend":          map[string]any{"type": "string", "enum": []string{"", "deepep", "nccl"}},
			"wide_ep_num_slots":      map[string]any{"type": "integer", "minimum": 0},
			"wideEpNumSlots":         map[string]any{"type": "integer", "minimum": 0},
			"max_model_len":          map[string]any{"type": "integer", "minimum": 0},
			"maxModelLen":            map[string]any{"type": "integer", "minimum": 0},
			"gpu_memory_utilization": map[string]any{"type": "number"},
			"gpuMemoryUtilization":   map[string]any{"type": "number"},
			"engine_args":            map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
			"engineArgs":             map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
		},
	}
	props := map[string]any{
		"name":                  map[string]any{"type": "string"},
		"cluster_id":            map[string]any{"type": "string"},
		"clusterId":             map[string]any{"type": "string"},
		"model":                 map[string]any{"type": "string"},
		"preset":                map[string]any{"type": "string", "enum": []string{"dynamo-agg", "dynamo-kv-router", "dynamo-disagg", "dynamo-wide-ep"}},
		"engine":                map[string]any{"type": "string", "enum": []string{"vllm", "sglang", "trtllm"}},
		"replicas":              map[string]any{"type": "integer", "minimum": 0},
		"tensor_parallel_size":  map[string]any{"type": "integer", "minimum": 0},
		"tensorParallelSize":    map[string]any{"type": "integer", "minimum": 0},
		"roles":                 map[string]any{"type": "object", "properties": map[string]any{"worker": roleSchema, "prefill": roleSchema, "decode": roleSchema}},
		"autoscaling":           map[string]any{"type": "object", "properties": map[string]any{"enabled": map[string]any{"type": "boolean"}, "min_replicas": map[string]any{"type": "integer"}, "minReplicas": map[string]any{"type": "integer"}, "max_replicas": map[string]any{"type": "integer"}, "maxReplicas": map[string]any{"type": "integer"}, "target_metric": map[string]any{"type": "string"}, "targetMetric": map[string]any{"type": "string"}, "target_value": map[string]any{"type": "number"}, "targetValue": map[string]any{"type": "number"}}},
		"model_cache_volume_id": map[string]any{"type": "string"},
		"modelCacheVolumeId":    map[string]any{"type": "string"},
		"evaluation_mode":       map[string]any{"type": "boolean"},
		"evaluationMode":        map[string]any{"type": "boolean"},
		"quantization":          map[string]any{"type": "string"},
		"model_params_billions": map[string]any{"type": "number"},
		"modelParamsBillions":   map[string]any{"type": "number"},
		"gpu_memory_gib":        map[string]any{"type": "number"},
		"gpuMemoryGiB":          map[string]any{"type": "number"},
		"runtime_class_name":    map[string]any{"type": "string"},
		"runtimeClassName":      map[string]any{"type": "string"},
	}
	if includePlan {
		props["plan_id"] = map[string]any{"type": "string"}
		props["planId"] = map[string]any{"type": "string"}
		props["expected_digest"] = map[string]any{"type": "string"}
		props["expectedDigest"] = map[string]any{"type": "string"}
	} else {
		props["estimate_run_id"] = map[string]any{"type": "string"}
		props["estimateRunId"] = map[string]any{"type": "string"}
		props["workload"] = map[string]any{"type": "object"}
		props["candidates"] = map[string]any{"type": "array"}
		props["selected_candidate_id"] = map[string]any{"type": "string"}
		props["selectedCandidateId"] = map[string]any{"type": "string"}
	}
	return props
}

func (s *Server) registerDeploymentTools() {
	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_list",
			Description: "List Dynamo deployments as concise summaries (omitting bulky manifest payloads).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id": map[string]any{"type": "string", "description": "Optional cluster ID filter."},
					"clusterId":  map[string]any{"type": "string", "description": "Alias for cluster_id."},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "List Deployments",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentList,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_plan",
			Description: "Validate roles, VRAM/KV capacity, evaluation autoscaling gate, and placement preflight; persist a frozen 30m TTL plan and return plan_id and plan_digest.",
			InputSchema: map[string]any{
				"type":                 "object",
				"properties":           deploymentSchemaProperties(false),
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Plan Deployment",
				ReadOnlyHint:    false,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentPlan,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_plan_list",
			Description: "List saved deployment plans with read-time projected lifecycle status (omitting bulky manifest payloads).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id": map[string]any{"type": "string", "description": "Optional cluster ID filter."},
					"clusterId":  map[string]any{"type": "string", "description": "Alias for cluster_id."},
					"limit":      map[string]any{"type": "integer", "minimum": 1, "maximum": store.MaxDeploymentPlanListLimit, "description": "Maximum number of saved plans to return (default 50, max 200)."},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "List Deployment Plans",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentPlanList,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_plan_get",
			Description: "Get a saved deployment plan with read-time projected lifecycle status. Omits manifest by default; pass include: [\"manifest\"] to opt in.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"plan_id": map[string]any{"type": "string"},
					"planId":  map[string]any{"type": "string"},
					"id":      map[string]any{"type": "string"},
					"include": map[string]any{
						"type":        "array",
						"items":       map[string]any{"type": "string", "enum": []string{"manifest"}},
						"description": "Optional expansions: manifest (includes rendered DynamoGraphDeployment manifest).",
					},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Get Deployment Plan",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentPlanGet,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_create",
			Description: "Create a DynamoGraphDeployment. Requires frozen plan_id and expected_digest for dynamo-disagg and dynamo-wide-ep, enforces duplicate-name locking with conflict_state, capacity, evaluation autoscaling, and placement preflight gates.",
			InputSchema: map[string]any{
				"type":                 "object",
				"properties":           deploymentSchemaProperties(true),
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Create Deployment",
				ReadOnlyHint:    false,
				DestructiveHint: false,
				IdempotentHint:  false,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentCreate,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_get",
			Description: "Get a deployment summary. Omits manifest by default; pass include with any of configuration, pods, events to opt in.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"deployment_id": map[string]any{"type": "string"},
					"deploymentId":  map[string]any{"type": "string"},
					"id":            map[string]any{"type": "string"},
					"include": map[string]any{
						"type":        "array",
						"items":       map[string]any{"type": "string", "enum": []string{"configuration", "pods", "events"}},
						"description": "Optional expansions: configuration (includes manifest), pods (untrustedText), events (untrustedText).",
					},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Get Deployment",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentGet,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_diagnose",
			Description: "Return categorized scheduling, volume mount, DRA ResourceClaim, crash/backoff, image pull, and all Warning events (<= 64 KiB, redacted, untrustedText: true).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"deployment_id": map[string]any{"type": "string"},
					"deploymentId":  map[string]any{"type": "string"},
					"id":            map[string]any{"type": "string"},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Diagnose Deployment",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentDiagnose,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_logs",
			Description: "Return bounded (<= 64 KiB), redacted pod logs marked with untrustedText: true.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"deployment_id": map[string]any{"type": "string"},
					"deploymentId":  map[string]any{"type": "string"},
					"id":            map[string]any{"type": "string"},
					"pod":           map[string]any{"type": "string"},
					"pod_name":      map[string]any{"type": "string"},
					"podName":       map[string]any{"type": "string"},
					"container":     map[string]any{"type": "string"},
					"tail_lines":    map[string]any{"type": "integer", "minimum": 1, "maximum": 2000},
					"tailLines":     map[string]any{"type": "integer", "minimum": 1, "maximum": 2000},
					"limit_bytes":   map[string]any{"type": "integer", "minimum": 1, "maximum": 65536},
					"limitBytes":    map[string]any{"type": "integer", "minimum": 1, "maximum": 65536},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Deployment Logs",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentLogs,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_runtime_config_patch",
			Description: "Diff or patch live runtime config. Defaults dry_run=true for safety; preserves valueFrom Secret env vars and blocks plaintext secrets.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"deployment_id": map[string]any{"type": "string"},
					"deploymentId":  map[string]any{"type": "string"},
					"id":            map[string]any{"type": "string"},
					"dry_run":       map[string]any{"type": "boolean", "default": true},
					"dryRun":        map[string]any{"type": "boolean", "default": true},
					"components": map[string]any{
						"type": "object",
						"additionalProperties": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"replicas":               map[string]any{"type": "integer", "minimum": 1},
								"engine_args":            map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
								"engineArgs":             map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
								"env":                    map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "string"}},
								"unset_env":              map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
								"unsetEnv":               map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
								"max_model_len":          map[string]any{"type": "integer", "minimum": 0},
								"maxModelLen":            map[string]any{"type": "integer", "minimum": 0},
								"gpu_memory_utilization": map[string]any{"type": "number"},
								"gpuMemoryUtilization":   map[string]any{"type": "number"},
							},
						},
					},
					"router_env": map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "string"}},
					"routerEnv":  map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "string"}},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Patch Deployment Runtime Config",
				ReadOnlyHint:    false,
				DestructiveHint: false,
				IdempotentHint:  false,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentRuntimeConfigPatch,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "deployment_delete",
			Description: "Delete a deployment with concurrent-safe timeout-bounded async teardown (returns status deleted or deleting while finishing in background).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"deployment_id": map[string]any{"type": "string"},
					"deploymentId":  map[string]any{"type": "string"},
					"id":            map[string]any{"type": "string"},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Delete Deployment",
				ReadOnlyHint:    false,
				DestructiveHint: true,
				IdempotentHint:  false,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleDeploymentDelete,
	})
}

func (s *Server) handleDeploymentList(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake string `json:"cluster_id"`
		ClusterIDCamel string `json:"clusterId"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	items, err := s.deployments.ListDeployments(ctx)
	if err != nil {
		return mapDomainError(err), nil
	}
	clusterFilter := firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel)
	summaries := make([]deploymentSummaryView, 0, len(items))
	for _, d := range items {
		if clusterFilter != "" && d.ClusterID != clusterFilter {
			continue
		}
		summaries = append(summaries, summarizeDeployment(d))
	}
	return ToolResultJSON(map[string]any{
		"items": summaries,
		"count": len(summaries),
	}), nil
}

func (s *Server) handleDeploymentPlan(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args deploymentRequestArgs
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	resp, err := s.deployments.PlanDeployment(ctx, args.toRequest())
	if err != nil {
		return mapDomainError(err), nil
	}
	var preflightView any
	if resp.Preflight != nil {
		preflightView = mcpPreflightFromK8s(resp.ClusterID, *resp.Preflight, false)
	}
	out := map[string]any{
		"plan_id":     resp.PlanID,
		"plan_digest": resp.PlanDigest,
		"cluster_id":  resp.ClusterID,
		"namespace":   resp.Namespace,
		"expires_at":  resp.ExpiresAt,
		"capacity":    resp.Capacity,
		"preflight":   preflightView,
		"warnings":    nonNilStrings(resp.Warnings),
	}
	if resp.Name != "" {
		out["name"] = resp.Name
	}
	if resp.Status != "" {
		out["status"] = resp.Status
	}
	if resp.EstimateRunID != "" {
		out["estimate_run_id"] = resp.EstimateRunID
	}
	if resp.SelectedCandidateID != "" {
		out["selected_candidate_id"] = resp.SelectedCandidateID
	}
	return ToolResultJSON(out), nil
}

func (s *Server) handleDeploymentPlanList(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake string `json:"cluster_id"`
		ClusterIDCamel string `json:"clusterId"`
		Limit          int    `json:"limit"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if args.Limit < 0 {
		return ToolErrorResultWithField("invalid_argument", "limit must be >= 0", "limit", "Omit limit for default (50) or pass a positive integer up to 200."), nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	clusterFilter := firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel)
	items, err := s.deployments.ListDeploymentPlans(ctx, clusterFilter, args.Limit)
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(map[string]any{
		"items": items,
		"count": len(items),
	}), nil
}

func (s *Server) handleDeploymentPlanGet(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		PlanIDSnake string   `json:"plan_id"`
		PlanIDCamel string   `json:"planId"`
		ID          string   `json:"id"`
		Include     []string `json:"include"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	wantManifest := false
	for _, rawInc := range args.Include {
		switch strings.ToLower(strings.TrimSpace(rawInc)) {
		case "manifest":
			wantManifest = true
		default:
			return ToolErrorResultWithField("invalid_argument", fmt.Sprintf("unsupported include value %q", rawInc), "include", "Allowed include values are: manifest."), nil
		}
	}
	planID := firstNonEmpty(args.PlanIDSnake, args.PlanIDCamel, args.ID)
	detail, err := s.deployments.GetDeploymentPlan(ctx, planID, wantManifest)
	if err != nil {
		return mapDomainError(err), nil
	}
	out := map[string]any{
		"id":         detail.ID,
		"clusterId":  detail.ClusterID,
		"digest":     detail.Digest,
		"status":     detail.Status,
		"isTerminal": detail.IsTerminal,
		"createdAt":  detail.CreatedAt,
		"expiresAt":  detail.ExpiresAt,
	}
	if detail.Name != "" {
		out["name"] = detail.Name
	}
	if detail.StoredStatus != "" {
		out["storedStatus"] = detail.StoredStatus
	}
	if detail.DeploymentID != "" {
		out["deploymentId"] = detail.DeploymentID
	}
	if detail.DeploymentStatus != "" {
		out["deploymentStatus"] = detail.DeploymentStatus
	}
	if detail.EstimateRunID != "" {
		out["estimateRunId"] = detail.EstimateRunID
	}
	if detail.SelectedCandidateID != "" {
		out["selectedCandidateId"] = detail.SelectedCandidateID
	}
	if detail.Model != "" {
		out["model"] = detail.Model
	}
	if detail.Preset != "" {
		out["preset"] = detail.Preset
	}
	if detail.Engine != "" {
		out["engine"] = detail.Engine
	}
	if detail.UpdatedAt != "" {
		out["updatedAt"] = detail.UpdatedAt
	}
	if detail.Request != nil {
		out["request"] = detail.Request
	}
	if detail.Capacity != nil {
		out["capacity"] = detail.Capacity
	}
	if detail.Preflight != nil {
		out["preflight"] = mcpPreflightFromK8s(detail.ClusterID, *detail.Preflight, false)
	}
	if len(detail.Workload) > 0 {
		out["workload"] = detail.Workload
	}
	if len(detail.Candidates) > 0 {
		out["candidates"] = detail.Candidates
	}
	if wantManifest {
		out["manifest"] = SanitizeOutput(detail.Manifest)
	}
	return ToolResultJSON(out), nil
}

func (s *Server) handleDeploymentCreate(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args deploymentRequestArgs
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	resp, err := s.deployments.CreateDeployment(ctx, args.toRequest(), deployment.CreateOptions{
		RequirePlanForDisagg: true,
	})
	if err != nil {
		return mapDomainError(err), nil
	}
	var preflightView any
	if resp.Preflight != nil {
		preflightView = mcpPreflightFromK8s(resp.ClusterID, *resp.Preflight, false)
	}
	out := map[string]any{
		"deployment": summarizeDeployment(resp.DeploymentRecord),
		"id":         resp.ID,
		"name":       resp.Name,
		"clusterId":  resp.ClusterID,
		"namespace":  resp.Namespace,
		"status":     resp.Status,
		"capacity":   resp.Capacity,
		"preflight":  preflightView,
		"warnings":   nonNilStrings(resp.Warnings),
	}
	return ToolResultJSON(out), nil
}

func (s *Server) handleDeploymentGet(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		DeploymentIDSnake string   `json:"deployment_id"`
		DeploymentIDCamel string   `json:"deploymentId"`
		ID                string   `json:"id"`
		Include           []string `json:"include"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	depID := firstNonEmpty(args.DeploymentIDSnake, args.DeploymentIDCamel, args.ID)
	wantConfig := false
	wantPods := false
	wantEvents := false
	for _, rawInc := range args.Include {
		inc := strings.ToLower(strings.TrimSpace(rawInc))
		switch inc {
		case "configuration":
			wantConfig = true
		case "pods":
			wantPods = true
		case "events":
			wantEvents = true
		default:
			return ToolErrorResultWithField("invalid_argument", fmt.Sprintf("unsupported include value %q", rawInc), "include", "Allowed include values are: configuration, pods, events."), nil
		}
	}

	rec, err := s.deployments.GetDeployment(ctx, depID)
	if err != nil {
		return mapDomainError(err), nil
	}

	warnings := []string{}
	liveStatus, statusErr := s.deployments.GetDeploymentStatus(ctx, rec.ID)
	if statusErr != nil {
		warnings = append(warnings, SanitizeOutput(fmt.Sprintf("live status unavailable: %v", statusErr)))
	}

	summary := summarizeDeployment(rec)
	if statusErr == nil && liveStatus.Phase != "" {
		summary.Status = liveStatus.Phase
	}
	out := map[string]any{
		"id":                 summary.ID,
		"name":               summary.Name,
		"clusterId":          summary.ClusterID,
		"namespace":          summary.Namespace,
		"model":              summary.Model,
		"preset":             summary.Preset,
		"engine":             summary.Engine,
		"replicas":           summary.Replicas,
		"tensorParallelSize": summary.TensorParallelSize,
		"status":             summary.Status,
		"endpointUrl":        summary.EndpointURL,
		"createdAt":          summary.CreatedAt,
	}
	if summary.Roles != nil {
		out["roles"] = summary.Roles
	}
	if summary.Autoscaling != nil {
		out["autoscaling"] = summary.Autoscaling
	}
	if summary.PlanID != "" {
		out["planId"] = summary.PlanID
	}
	if summary.ModelCacheVolumeID != "" {
		out["modelCacheVolumeId"] = summary.ModelCacheVolumeID
	}
	if statusErr == nil {
		liveStatus.Message = SanitizeOutput(liveStatus.Message)
		out["liveStatus"] = liveStatus
	}

	if wantConfig {
		rtCfg, cfgErr := s.deployments.GetDeploymentRuntimeConfig(ctx, rec.ID)
		if cfgErr != nil {
			return mapDomainError(cfgErr), nil
		}
		out["manifest"] = SanitizeOutput(rtCfg.Manifest)
		out["configuration"] = map[string]any{
			"source":           rtCfg.Source,
			"components":       rtCfg.Components,
			"routerEnv":        rtCfg.RouterEnv,
			"protectedEnvKeys": nonNilStrings(rtCfg.ProtectedEnvKeys),
		}
		warnings = append(warnings, rtCfg.Warnings...)
	}

	if wantPods || wantEvents {
		pods, events, peWarnings, truncated, peErr := s.deployments.InspectDeploymentPodsAndEvents(ctx, rec.ID, wantPods, wantEvents)
		if peErr != nil {
			return mapDomainError(peErr), nil
		}
		warnings = append(warnings, peWarnings...)
		if wantPods {
			b, err := json.Marshal(pods)
			if err != nil {
				return ToolErrorResult("marshal_error", err.Error(), ""), nil
			}
			out["pods"] = WrapUntrustedText("k8s:pods", string(b))
		}
		if wantEvents {
			b, err := json.Marshal(events)
			if err != nil {
				return ToolErrorResult("marshal_error", err.Error(), ""), nil
			}
			out["events"] = WrapUntrustedText("k8s:events", string(b))
		}
		if truncated {
			out["truncated"] = true
		}
	}

	if len(warnings) > 0 {
		out["warnings"] = warnings
	}
	return ToolResultJSON(out), nil
}

func (s *Server) handleDeploymentDiagnose(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		DeploymentIDSnake string `json:"deployment_id"`
		DeploymentIDCamel string `json:"deploymentId"`
		ID                string `json:"id"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	depID := firstNonEmpty(args.DeploymentIDSnake, args.DeploymentIDCamel, args.ID)
	resp, err := s.deployments.DiagnoseDeployment(ctx, depID)
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(resp), nil
}

func (s *Server) handleDeploymentLogs(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		DeploymentIDSnake string `json:"deployment_id"`
		DeploymentIDCamel string `json:"deploymentId"`
		ID                string `json:"id"`
		Pod               string `json:"pod"`
		PodNameSnake      string `json:"pod_name"`
		PodNameCamel      string `json:"podName"`
		Container         string `json:"container"`
		TailLinesSnake    int64  `json:"tail_lines"`
		TailLinesCamel    int64  `json:"tailLines"`
		LimitBytesSnake   int64  `json:"limit_bytes"`
		LimitBytesCamel   int64  `json:"limitBytes"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	depID := firstNonEmpty(args.DeploymentIDSnake, args.DeploymentIDCamel, args.ID)
	tail := args.TailLinesSnake
	if tail == 0 {
		tail = args.TailLinesCamel
	}
	limit := args.LimitBytesSnake
	if limit == 0 {
		limit = args.LimitBytesCamel
	}
	logRes, err := s.deployments.GetDeploymentLogs(ctx, depID, deployment.LogsRequest{
		Pod:        firstNonEmpty(args.Pod, args.PodNameSnake, args.PodNameCamel),
		Container:  args.Container,
		TailLines:  tail,
		LimitBytes: limit,
	})
	if err != nil {
		return mapDomainError(err), nil
	}
	wrapped := WrapUntrustedText("k8s:pod-logs", logRes.Content)
	wrapped["deploymentId"] = depID
	wrapped["podName"] = logRes.PodName
	wrapped["container"] = logRes.Container
	wrapped["bytes"] = logRes.Bytes
	wrapped["truncated"] = logRes.Truncated
	return ToolResultJSON(wrapped), nil
}

type componentPatchArg struct {
	Replicas         *int              `json:"replicas"`
	EngineArgsSnake  *[]string         `json:"engine_args"`
	EngineArgsCamel  *[]string         `json:"engineArgs"`
	Env              map[string]string `json:"env"`
	UnsetEnvSnake    []string          `json:"unset_env"`
	UnsetEnvCamel    []string          `json:"unsetEnv"`
	MaxModelLenSnake *int              `json:"max_model_len"`
	MaxModelLenCamel *int              `json:"maxModelLen"`
	GPUMemUtilSnake  *float64          `json:"gpu_memory_utilization"`
	GPUMemUtilCamel  *float64          `json:"gpuMemoryUtilization"`
}

func (s *Server) handleDeploymentRuntimeConfigPatch(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		DeploymentIDSnake string                       `json:"deployment_id"`
		DeploymentIDCamel string                       `json:"deploymentId"`
		ID                string                       `json:"id"`
		DryRunSnake       *bool                        `json:"dry_run"`
		DryRunCamel       *bool                        `json:"dryRun"`
		Components        map[string]componentPatchArg `json:"components"`
		RouterEnvSnake    map[string]string            `json:"router_env"`
		RouterEnvCamel    map[string]string            `json:"routerEnv"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	depID := firstNonEmpty(args.DeploymentIDSnake, args.DeploymentIDCamel, args.ID)
	dryRun := true
	if args.DryRunSnake != nil {
		dryRun = *args.DryRunSnake
	} else if args.DryRunCamel != nil {
		dryRun = *args.DryRunCamel
	}

	components := make(map[string]deployment.ComponentRuntimePatch, len(args.Components))
	for k, c := range args.Components {
		engineArgs := c.EngineArgsSnake
		if engineArgs == nil {
			engineArgs = c.EngineArgsCamel
		}
		unsetEnv := c.UnsetEnvSnake
		if len(unsetEnv) == 0 {
			unsetEnv = c.UnsetEnvCamel
		}
		maxModelLen := c.MaxModelLenSnake
		if maxModelLen == nil {
			maxModelLen = c.MaxModelLenCamel
		}
		gpuUtil := c.GPUMemUtilSnake
		if gpuUtil == nil {
			gpuUtil = c.GPUMemUtilCamel
		}
		components[k] = deployment.ComponentRuntimePatch{
			Replicas:             c.Replicas,
			EngineArgs:           engineArgs,
			Env:                  c.Env,
			UnsetEnv:             unsetEnv,
			MaxModelLen:          maxModelLen,
			GPUMemoryUtilization: gpuUtil,
		}
	}
	routerEnv := args.RouterEnvSnake
	if len(routerEnv) == 0 {
		routerEnv = args.RouterEnvCamel
	}

	res, err := s.deployments.PatchDeploymentRuntimeConfig(ctx, depID, deployment.RuntimeConfigPatchRequest{
		DryRun:     dryRun,
		Components: components,
		RouterEnv:  routerEnv,
	})
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(map[string]any{
		"deployment_id":      depID,
		"dry_run":            res.DryRun,
		"applied":            res.Applied,
		"changed":            res.Changed,
		"diff":               res.Diff,
		"changed_fields":     nonNilStrings(res.ChangedFields),
		"protected_env_keys": nonNilStrings(res.ProtectedEnvKeys),
		"warnings":           nonNilStrings(res.Warnings),
	}), nil
}

func (s *Server) handleDeploymentDelete(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		DeploymentIDSnake string `json:"deployment_id"`
		DeploymentIDCamel string `json:"deploymentId"`
		ID                string `json:"id"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.deployments == nil {
		return ToolErrorResult("service_unavailable", "deployment service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	depID := firstNonEmpty(args.DeploymentIDSnake, args.DeploymentIDCamel, args.ID)
	resp, _, err := s.deployments.DeleteDeployment(ctx, depID)
	if err != nil {
		if resp.Status == "deleting" {
			return ToolResultJSON(resp), nil
		}
		return mapDomainError(err), nil
	}
	return ToolResultJSON(resp), nil
}

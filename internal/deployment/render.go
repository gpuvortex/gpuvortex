// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

const (
	hfModulesCachePath     = "/tmp/hf-modules"
	hfModulesScratchVolume = "hf-modules-scratch"
	wideEPBackendDeepEP    = "deepep"
	wideEPBackendNCCL      = "nccl"
)

var nonDNSChars = regexp.MustCompile(`[^a-z0-9-]+`)

var runtimeImages = map[string]string{
	EngineVLLM:   "nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.3.2",
	EngineSGLang: "nvcr.io/nvidia/ai-dynamo/sglang-runtime:0.3.2",
	EngineTRTLLM: "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:0.3.2",
}

type normalizedDeployment struct {
	name               string
	clusterID          string
	model              string
	preset             string
	engine             string
	image              string
	quantization       string
	replicas           int
	tp                 int
	roles              DeploymentRoles
	autoscaling        *AutoscalingConfig
	modelCacheVolumeID string
	evaluationMode     bool
	runtimeClassName   string
}

type modelCacheMount struct {
	volumeID  string
	claimName string
	namespace string
	kind      string
	mountPath string
}

type canonicalPlanPayload struct {
	Name               string             `json:"name"`
	ClusterID          string             `json:"clusterId"`
	Model              string             `json:"model"`
	Preset             string             `json:"preset"`
	Engine             string             `json:"engine"`
	Quantization       string             `json:"quantization"`
	Roles              DeploymentRoles    `json:"roles"`
	Autoscaling        *AutoscalingConfig `json:"autoscaling,omitempty"`
	ModelCacheVolumeID string             `json:"modelCacheVolumeId,omitempty"`
	EvaluationMode     bool               `json:"evaluationMode,omitempty"`
	RuntimeClassName   string             `json:"runtimeClassName,omitempty"`
	Manifest           string             `json:"manifest"`
}

func validateEvaluationAutoscaling(req CreateDeploymentRequest) error {
	if req.EvaluationMode && req.Autoscaling != nil && req.Autoscaling.Enabled {
		return &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "autoscaling_disabled_for_evaluation",
			Field:   "autoscaling.enabled",
			Message: "autoscaling must be disabled when evaluationMode is enabled",
			Hint:    "Set autoscaling.enabled to false or disable evaluationMode before planning or deploying.",
		}
	}
	return nil
}

func normalizeQuantization(raw string) (string, float64, error) {
	q := strings.ToLower(strings.TrimSpace(raw))
	if q == "" {
		q = "bf16"
	}
	switch q {
	case "fp16", "bf16":
		return q, 2.0, nil
	case "fp8", "int8":
		return q, 1.0, nil
	case "int4":
		return q, 0.5, nil
	case "fp32":
		return q, 4.0, nil
	default:
		return "", 0, fmt.Errorf("unsupported quantization %q (supported: fp16, bf16, fp8, int8, int4, fp32)", raw)
	}
}

func roleGPUsPerReplica(r RoleConfig) int {
	tp := r.TensorParallelSize
	if tp < 1 {
		tp = 1
	}
	pp := r.PipelineParallelSize
	if pp < 1 {
		pp = 1
	}
	dp := r.DataParallelSize
	if dp < 1 {
		dp = 1
	}
	return tp * pp * dp
}

func isValidPreset(preset string) bool {
	return preset == PresetAggregated || preset == PresetKVRouter || preset == PresetDisaggregated || preset == PresetWideEP
}

func normalizeRoleConfig(roleName string, rc RoleConfig) (RoleConfig, error) {
	if rc.Replicas <= 0 {
		return RoleConfig{}, fmt.Errorf("%s replicas must be >= 1", roleName)
	}
	if rc.TensorParallelSize <= 0 {
		return RoleConfig{}, fmt.Errorf("%s tensorParallelSize must be >= 1", roleName)
	}
	if rc.PipelineParallelSize < 0 {
		return RoleConfig{}, fmt.Errorf("%s pipelineParallelSize must be >= 0", roleName)
	}
	if rc.DataParallelSize < 0 {
		return RoleConfig{}, fmt.Errorf("%s dataParallelSize must be >= 0", roleName)
	}
	if rc.ExpertParallelSize < 0 {
		return RoleConfig{}, fmt.Errorf("%s expertParallelSize must be >= 0", roleName)
	}
	backend := strings.ToLower(strings.TrimSpace(rc.WideEPBackend))
	if backend != "" && backend != wideEPBackendDeepEP && backend != wideEPBackendNCCL {
		return RoleConfig{}, &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "invalid_wide_ep_backend",
			Field:   roleName + ".wideEpBackend",
			Message: fmt.Sprintf("%s wideEpBackend %q is unsupported (allowed: deepep, nccl)", roleName, rc.WideEPBackend),
			Hint:    "Use deepep, nccl, or leave wideEpBackend empty.",
		}
	}
	if rc.WideEPNumSlots < 0 {
		return RoleConfig{}, &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "invalid_wide_ep_num_slots",
			Field:   roleName + ".wideEpNumSlots",
			Message: fmt.Sprintf("%s wideEpNumSlots must be >= 0", roleName),
			Hint:    "Provide a non-negative integer for wideEpNumSlots.",
		}
	}
	if rc.MaxModelLen < 0 {
		return RoleConfig{}, fmt.Errorf("%s maxModelLen must be >= 0", roleName)
	}
	if rc.GPUMemoryUtilization != 0 && (rc.GPUMemoryUtilization <= 0 || rc.GPUMemoryUtilization > 1) {
		return RoleConfig{}, fmt.Errorf("%s gpuMemoryUtilization must be in (0, 1]", roleName)
	}
	pp := rc.PipelineParallelSize
	if pp == 0 {
		pp = 1
	}
	dp := rc.DataParallelSize
	if dp == 0 {
		dp = 1
	}
	var args []string
	for _, a := range rc.EngineArgs {
		trimmed := strings.TrimSpace(a)
		if trimmed != "" {
			args = append(args, trimmed)
		}
	}
	return RoleConfig{
		Replicas:             rc.Replicas,
		TensorParallelSize:   rc.TensorParallelSize,
		PipelineParallelSize: pp,
		DataParallelSize:     dp,
		ExpertParallelSize:   rc.ExpertParallelSize,
		DPAttention:          rc.DPAttention,
		WideEPBackend:        backend,
		WideEPNumSlots:       rc.WideEPNumSlots,
		MaxModelLen:          rc.MaxModelLen,
		GPUMemoryUtilization: rc.GPUMemoryUtilization,
		EngineArgs:           args,
	}, nil
}

func validateRolesEPDivisibility(roles DeploymentRoles) error {
	checks := []struct {
		name string
		role *RoleConfig
	}{
		{"worker", roles.Worker},
		{"prefill", roles.Prefill},
		{"decode", roles.Decode},
	}
	for _, c := range checks {
		if c.role == nil || c.role.ExpertParallelSize <= 0 {
			continue
		}
		tp := c.role.TensorParallelSize
		if tp < 1 {
			tp = 1
		}
		dp := c.role.DataParallelSize
		if dp < 1 {
			dp = 1
		}
		ep := c.role.ExpertParallelSize
		epDomain := tp * dp
		if ep > epDomain || epDomain%ep != 0 {
			return &APIError{
				Status:  http.StatusUnprocessableEntity,
				Code:    "invalid_ep_divisibility",
				Field:   "roles." + c.name + ".expertParallelSize",
				Message: fmt.Sprintf("%s expertParallelSize (%d) must divide tensorParallelSize * dataParallelSize (%d * %d = %d)", c.name, ep, tp, dp, epDomain),
				Hint:    fmt.Sprintf("Set %s expertParallelSize to a divisor of %d (tp=%d * dp=%d).", c.name, epDomain, tp, dp),
			}
		}
	}
	return nil
}

func resolveRoles(preset string, flatReplicas, flatTP int, input *DeploymentRoles) (DeploymentRoles, error) {
	if input == nil || (input.Worker == nil && input.Prefill == nil && input.Decode == nil) {
		if preset == PresetDisaggregated {
			return DeploymentRoles{
				Prefill: &RoleConfig{Replicas: 1, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1},
				Decode:  &RoleConfig{Replicas: flatReplicas, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1},
			}, nil
		}
		worker := RoleConfig{Replicas: flatReplicas, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1}
		if preset == PresetWideEP {
			worker.ExpertParallelSize = worker.TensorParallelSize * worker.DataParallelSize
		}
		return DeploymentRoles{
			Worker: &worker,
		}, nil
	}

	if preset == PresetDisaggregated {
		if input.Worker != nil {
			return DeploymentRoles{}, fmt.Errorf("roles.worker is not valid for preset %q; use roles.prefill and roles.decode", preset)
		}
		prefill := RoleConfig{Replicas: 1, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1}
		if input.Prefill != nil {
			var err error
			prefill, err = normalizeRoleConfig("roles.prefill", *input.Prefill)
			if err != nil {
				return DeploymentRoles{}, err
			}
		}
		decode := RoleConfig{Replicas: flatReplicas, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1}
		if input.Decode != nil {
			var err error
			decode, err = normalizeRoleConfig("roles.decode", *input.Decode)
			if err != nil {
				return DeploymentRoles{}, err
			}
		}
		return DeploymentRoles{Prefill: &prefill, Decode: &decode}, nil
	}

	if input.Prefill != nil || input.Decode != nil {
		return DeploymentRoles{}, fmt.Errorf("roles.prefill and roles.decode are only valid for preset %q; use roles.worker", PresetDisaggregated)
	}
	worker := RoleConfig{Replicas: flatReplicas, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1}
	if input.Worker != nil {
		var err error
		worker, err = normalizeRoleConfig("roles.worker", *input.Worker)
		if err != nil {
			return DeploymentRoles{}, err
		}
	}
	if preset == PresetWideEP && worker.ExpertParallelSize == 0 {
		worker.ExpertParallelSize = worker.TensorParallelSize * worker.DataParallelSize
	}
	return DeploymentRoles{Worker: &worker}, nil
}

func normalizeAutoscaling(in *AutoscalingConfig) (*AutoscalingConfig, error) {
	if in == nil {
		return nil, nil
	}
	out := &AutoscalingConfig{
		Enabled:      in.Enabled,
		MinReplicas:  in.MinReplicas,
		MaxReplicas:  in.MaxReplicas,
		TargetMetric: strings.TrimSpace(in.TargetMetric),
		TargetValue:  in.TargetValue,
	}
	if !out.Enabled {
		return out, nil
	}
	if out.MinReplicas < 1 {
		return nil, fmt.Errorf("autoscaling.minReplicas must be >= 1 when enabled")
	}
	if out.MaxReplicas < out.MinReplicas {
		return nil, fmt.Errorf("autoscaling.maxReplicas must be >= minReplicas when enabled")
	}
	if out.TargetValue < 0 {
		return nil, fmt.Errorf("autoscaling.targetValue must be >= 0")
	}
	if out.TargetMetric == "" {
		out.TargetMetric = "kv_cache_usage"
	}
	if out.TargetValue == 0 {
		out.TargetValue = 0.8
	}
	return out, nil
}

func normalizeDeploymentRequest(req CreateDeploymentRequest) (normalizedDeployment, error) {
	if err := validateEvaluationAutoscaling(req); err != nil {
		return normalizedDeployment{}, err
	}

	model := strings.TrimSpace(req.Model)
	if model == "" {
		return normalizedDeployment{}, fmt.Errorf("model is required")
	}

	preset := req.Preset
	if preset == "" {
		preset = PresetAggregated
	}
	if !isValidPreset(preset) {
		return normalizedDeployment{}, fmt.Errorf("unsupported preset %q", preset)
	}

	engine := req.Engine
	if engine == "" {
		engine = EngineVLLM
	}
	image, ok := runtimeImages[engine]
	if !ok {
		return normalizedDeployment{}, fmt.Errorf("unsupported engine %q", engine)
	}

	quant, _, err := normalizeQuantization(req.Quantization)
	if err != nil {
		return normalizedDeployment{}, err
	}

	if req.Replicas < 0 {
		return normalizedDeployment{}, fmt.Errorf("replicas must be >= 0")
	}
	if req.TensorParallelSize < 0 {
		return normalizedDeployment{}, fmt.Errorf("tensorParallelSize must be >= 0")
	}
	flatReplicas := req.Replicas
	if flatReplicas == 0 {
		flatReplicas = 1
	}
	flatTP := req.TensorParallelSize
	if flatTP == 0 {
		flatTP = 1
	}

	roles, err := resolveRoles(preset, flatReplicas, flatTP, req.Roles)
	if err != nil {
		return normalizedDeployment{}, err
	}
	if err := validateRolesEPDivisibility(roles); err != nil {
		return normalizedDeployment{}, err
	}

	autoscaling, err := normalizeAutoscaling(req.Autoscaling)
	if err != nil {
		return normalizedDeployment{}, err
	}

	runtimeClass := strings.TrimSpace(req.RuntimeClassName)
	if strings.EqualFold(runtimeClass, "auto") {
		runtimeClass = ""
	}

	summaryReplicas := flatReplicas
	summaryTP := flatTP
	if preset == PresetDisaggregated && roles.Decode != nil {
		summaryReplicas = roles.Decode.Replicas
		summaryTP = roles.Decode.TensorParallelSize
	} else if roles.Worker != nil {
		summaryReplicas = roles.Worker.Replicas
		summaryTP = roles.Worker.TensorParallelSize
	}

	name := strings.TrimSpace(req.Name)
	if name == "" {
		name = model
	}

	return normalizedDeployment{
		name:               name,
		clusterID:          strings.TrimSpace(req.ClusterID),
		model:              model,
		preset:             preset,
		engine:             engine,
		image:              image,
		quantization:       quant,
		replicas:           summaryReplicas,
		tp:                 summaryTP,
		roles:              roles,
		autoscaling:        autoscaling,
		modelCacheVolumeID: strings.TrimSpace(req.ModelCacheVolumeID),
		evaluationMode:     req.EvaluationMode,
		runtimeClassName:   runtimeClass,
	}, nil
}

func resolveModelCacheMount(volumeID string, vol *store.VolumeRecord) *modelCacheMount {
	id := strings.TrimSpace(volumeID)
	if id == "" {
		return nil
	}
	m := &modelCacheMount{
		volumeID:  id,
		claimName: id,
		namespace: "gpuvortex-storage",
		kind:      "pvc",
		mountPath: "/models",
	}
	if vol != nil {
		if strings.TrimSpace(vol.Name) != "" {
			m.claimName = strings.TrimSpace(vol.Name)
		}
		if strings.TrimSpace(vol.Namespace) != "" {
			m.namespace = strings.TrimSpace(vol.Namespace)
		}
		if strings.TrimSpace(vol.Kind) != "" {
			m.kind = strings.TrimSpace(vol.Kind)
		}
		if strings.TrimSpace(vol.Path) != "" {
			m.mountPath = strings.TrimSpace(vol.Path)
		}
	}
	return m
}

// ComputePlanDigest computes a canonical SHA-256 digest over the normalized request and rendered manifest.
func ComputePlanDigest(req CreateDeploymentRequest, manifest string) (string, error) {
	norm, err := normalizeDeploymentRequest(req)
	if err != nil {
		return "", err
	}
	payload := canonicalPlanPayload{
		Name:               norm.name,
		ClusterID:          norm.clusterID,
		Model:              norm.model,
		Preset:             norm.preset,
		Engine:             norm.engine,
		Quantization:       norm.quantization,
		Roles:              norm.roles,
		Autoscaling:        norm.autoscaling,
		ModelCacheVolumeID: norm.modelCacheVolumeID,
		EvaluationMode:     norm.evaluationMode,
		RuntimeClassName:   norm.runtimeClassName,
		Manifest:           manifest,
	}
	canonical, err := json.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("marshal canonical plan payload: %w", err)
	}
	sum := sha256.Sum256(canonical)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// RenderDynamoGraph validates req and produces a nvidia.com/v1beta1 DynamoGraphDeployment.
func RenderDynamoGraph(req CreateDeploymentRequest, namespacePrefix string) (RenderedManifest, error) {
	norm, err := normalizeDeploymentRequest(req)
	if err != nil {
		return RenderedManifest{}, err
	}
	if namespacePrefix == "" {
		namespacePrefix = "gpuvortex-run-"
	}

	slug := sanitizeDNS(req.Name)
	if slug == "" {
		slug = sanitizeDNS(norm.model)
	}
	namespace := trimDNS(namespacePrefix+slug, 63)
	return renderDynamoGraphNormalized(req, norm, namespace)
}

// RenderDynamoGraphInNamespace validates req and renders a DynamoGraphDeployment into an explicit namespace (e.g. a claimed pool slot).
func RenderDynamoGraphInNamespace(req CreateDeploymentRequest, namespace string) (RenderedManifest, error) {
	norm, err := normalizeDeploymentRequest(req)
	if err != nil {
		return RenderedManifest{}, err
	}
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return RenderedManifest{}, fmt.Errorf("namespace is required")
	}
	return renderDynamoGraphNormalized(req, norm, trimDNS(ns, 63))
}

func renderDynamoGraphNormalized(req CreateDeploymentRequest, norm normalizedDeployment, namespace string) (RenderedManifest, error) {

	safeTaints := k8s.FilterSafeStaticTolerations(req.Tolerations)
	tolerations := buildPodTolerations(safeTaints)
	volMount := resolveModelCacheMount(norm.modelCacheVolumeID, req.ModelCacheVolume)

	components := []map[string]any{
		frontendComponent(norm.preset, tolerations),
	}
	if norm.preset == PresetDisaggregated {
		components = append(components,
			workerComponent(norm.preset, "prefill", "prefill", norm.engine, norm.image, norm.model, *norm.roles.Prefill, norm.runtimeClassName, tolerations, volMount),
			workerComponent(norm.preset, "decode", "decode", norm.engine, norm.image, norm.model, *norm.roles.Decode, norm.runtimeClassName, tolerations, volMount),
		)
	} else {
		components = append(components, workerComponent(norm.preset, "worker", "worker", norm.engine, norm.image, norm.model, *norm.roles.Worker, norm.runtimeClassName, tolerations, volMount))
	}

	labels := map[string]string{
		"app.kubernetes.io/managed-by": "gpuvortex",
		"gpuvortex.ai/preset":          norm.preset,
		"gpuvortex.ai/engine":          norm.engine,
	}
	spec := map[string]any{
		"backendFramework": norm.engine,
		"components":       components,
	}
	if norm.autoscaling != nil && norm.autoscaling.Enabled {
		labels["gpuvortex.ai/autoscaling"] = "enabled"
		spec["autoscaling"] = map[string]any{
			"enabled":      true,
			"minReplicas":  norm.autoscaling.MinReplicas,
			"maxReplicas":  norm.autoscaling.MaxReplicas,
			"targetMetric": norm.autoscaling.TargetMetric,
			"targetValue":  norm.autoscaling.TargetValue,
		}
	}

	metadata := map[string]any{
		"name":      "dynamo",
		"namespace": namespace,
		"labels":    labels,
	}
	if volMount != nil {
		metadata["annotations"] = map[string]string{
			"gpuvortex.ai/model-cache-volume":    volMount.volumeID,
			"gpuvortex.ai/model-cache-namespace": volMount.namespace,
		}
	}

	doc := map[string]any{
		"apiVersion": "nvidia.com/v1beta1",
		"kind":       "DynamoGraphDeployment",
		"metadata":   metadata,
		"spec":       spec,
	}

	raw, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return RenderedManifest{}, err
	}

	out := RenderedManifest{
		Namespace:            namespace,
		EndpointURL:          fmt.Sprintf("http://dynamo-frontend.%s.svc.cluster.local:8000", namespace),
		Manifest:             string(raw) + "\n",
		ResolvedRuntimeClass: norm.runtimeClassName,
	}
	if len(safeTaints) > 0 {
		out.AutoTolerations = safeTaints
	}
	return out, nil
}

func buildPodTolerations(taints []k8s.NodeTaint) []map[string]any {
	if len(taints) == 0 {
		return nil
	}
	out := make([]map[string]any, 0, len(taints))
	for _, t := range taints {
		if t.Value == "" {
			out = append(out, map[string]any{
				"key":      t.Key,
				"operator": "Exists",
				"effect":   t.Effect,
			})
			continue
		}
		out = append(out, map[string]any{
			"key":      t.Key,
			"operator": "Equal",
			"value":    t.Value,
			"effect":   t.Effect,
		})
	}
	return out
}

func frontendComponent(preset string, tolerations []map[string]any) map[string]any {
	env := []map[string]any{}
	if preset == PresetKVRouter {
		env = append(env, map[string]any{"name": "DYN_ROUTER_MODE", "value": "kv"})
	}
	podSpec := map[string]any{
		"containers": []map[string]any{
			{
				"name":  "main",
				"image": "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:0.3.2",
				"env":   env,
				"ports": []map[string]any{{"name": "http", "containerPort": 8000}},
			},
		},
	}
	if len(tolerations) > 0 {
		podSpec["tolerations"] = tolerations
	}
	return map[string]any{
		"name":     "Frontend",
		"type":     "frontend",
		"replicas": 1,
		"podTemplate": map[string]any{
			"spec": podSpec,
		},
	}
}

func buildRoleArgsAndEnv(preset, engine, model string, role RoleConfig) ([]string, []map[string]any) {
	args := []string{
		"--model", model,
		"--tensor-parallel-size", strconv.Itoa(role.TensorParallelSize),
	}
	env := []map[string]any{
		{
			"name": "HF_TOKEN",
			"valueFrom": map[string]any{
				"secretKeyRef": map[string]any{
					"name":     "gpuvortex-hf-token",
					"key":      "HF_TOKEN",
					"optional": true,
				},
			},
		},
	}
	if role.PipelineParallelSize > 1 {
		args = append(args, "--pipeline-parallel-size", strconv.Itoa(role.PipelineParallelSize))
	}
	if preset == PresetWideEP {
		dp := role.DataParallelSize
		if dp < 1 {
			dp = 1
		}
		ep := role.ExpertParallelSize
		if ep < 1 {
			tp := role.TensorParallelSize
			if tp < 1 {
				tp = 1
			}
			ep = tp * dp
		}
		switch engine {
		case EngineSGLang:
			args = append(args, "--dp-size", strconv.Itoa(dp))
			args = append(args, "--ep-size", strconv.Itoa(ep))
			if role.DPAttention {
				args = append(args, "--enable-dp-attention")
			}
			env = append(env, map[string]any{"name": "DYN_EXPERT_PARALLEL_SIZE", "value": strconv.Itoa(ep)})
			if role.WideEPBackend == wideEPBackendDeepEP {
				args = append(args, "--moe-a2a-backend", wideEPBackendDeepEP)
				env = append(env, map[string]any{"name": "DYN_WIDE_EP_BACKEND", "value": wideEPBackendDeepEP})
			} else if role.WideEPBackend == wideEPBackendNCCL {
				env = append(env, map[string]any{"name": "DYN_WIDE_EP_BACKEND", "value": wideEPBackendNCCL})
			}
		case EngineTRTLLM:
			if dp > 1 {
				args = append(args, "--data-parallel-size", strconv.Itoa(dp))
			}
			args = append(args, "--enable-expert-parallel", "--moe_ep_size", strconv.Itoa(ep))
			if role.DPAttention {
				env = append(env, map[string]any{"name": "DYN_DP_ATTENTION", "value": "1"})
			}
			if role.WideEPBackend != "" {
				env = append(env, map[string]any{"name": "DYN_WIDE_EP_BACKEND", "value": role.WideEPBackend})
			}
		default:
			args = append(args, "--data-parallel-size", strconv.Itoa(dp))
			args = append(args, "--enable-expert-parallel")
			if role.DPAttention {
				args = append(args, "--enable-dp-attention")
			}
			env = append(env, map[string]any{"name": "DYN_EXPERT_PARALLEL_SIZE", "value": strconv.Itoa(ep)})
			if role.WideEPBackend == wideEPBackendDeepEP {
				args = append(args, "--all2all-backend", "deepep_high_throughput")
				env = append(env, map[string]any{"name": "DYN_WIDE_EP_BACKEND", "value": wideEPBackendDeepEP})
			} else if role.WideEPBackend == wideEPBackendNCCL {
				args = append(args, "--all2all-backend", "allgather_reducescatter")
				env = append(env, map[string]any{"name": "DYN_WIDE_EP_BACKEND", "value": wideEPBackendNCCL})
			}
		}
		if role.WideEPNumSlots > 0 {
			env = append(env, map[string]any{"name": "DYN_WIDE_EP_NUM_SLOTS", "value": strconv.Itoa(role.WideEPNumSlots)})
		}
	} else {
		if role.DataParallelSize > 1 {
			args = append(args, "--data-parallel-size", strconv.Itoa(role.DataParallelSize))
		}
		if role.ExpertParallelSize > 0 {
			switch engine {
			case EngineSGLang:
				args = append(args, "--ep-size", strconv.Itoa(role.ExpertParallelSize))
				if role.ExpertParallelSize == 1 {
					args = append(args, "--enable-expert-parallel")
				} else {
					env = append(env, map[string]any{"name": "DYN_EXPERT_PARALLEL_SIZE", "value": strconv.Itoa(role.ExpertParallelSize)})
				}
			case EngineTRTLLM:
				args = append(args, "--enable-expert-parallel")
				if role.ExpertParallelSize > 1 {
					args = append(args, "--moe_ep_size", strconv.Itoa(role.ExpertParallelSize))
				}
			default:
				args = append(args, "--enable-expert-parallel")
				if role.ExpertParallelSize > 1 {
					env = append(env, map[string]any{"name": "DYN_EXPERT_PARALLEL_SIZE", "value": strconv.Itoa(role.ExpertParallelSize)})
				}
			}
		}
	}
	if role.MaxModelLen > 0 {
		switch engine {
		case EngineSGLang:
			args = append(args, "--context-length", strconv.Itoa(role.MaxModelLen))
		case EngineTRTLLM:
			args = append(args, "--max-seq-len", strconv.Itoa(role.MaxModelLen))
		default:
			args = append(args, "--max-model-len", strconv.Itoa(role.MaxModelLen))
		}
	}
	if role.GPUMemoryUtilization > 0 {
		utilStr := strconv.FormatFloat(role.GPUMemoryUtilization, 'f', -1, 64)
		switch engine {
		case EngineSGLang:
			args = append(args, "--mem-fraction-static", utilStr)
		case EngineTRTLLM:
			args = append(args, "--kv-cache-free-gpu-memory-fraction", utilStr)
		default:
			args = append(args, "--gpu-memory-utilization", utilStr)
		}
	}
	if len(role.EngineArgs) > 0 {
		args = append(args, role.EngineArgs...)
	}
	return args, env
}

func workerComponent(preset, name, compType, engine, image, model string, role RoleConfig, runtimeClassName string, tolerations []map[string]any, volMount *modelCacheMount) map[string]any {
	gpusPerReplica := strconv.Itoa(roleGPUsPerReplica(role))
	args, env := buildRoleArgsAndEnv(preset, engine, model, role)
	container := map[string]any{
		"name":  "main",
		"image": image,
		"args":  args,
		"env":   env,
		"resources": map[string]any{
			"requests": map[string]string{
				"nvidia.com/gpu": gpusPerReplica,
			},
			"limits": map[string]string{
				"nvidia.com/gpu": gpusPerReplica,
			},
		},
	}

	podSpec := map[string]any{
		"containers": []map[string]any{container},
	}
	if volMount != nil {
		mountPath := strings.TrimSpace(volMount.mountPath)
		if mountPath == "" {
			mountPath = "/models"
		}
		hubCachePath := strings.TrimRight(mountPath, "/") + "/hub"
		if mountPath == "/" {
			hubCachePath = "/hub"
		}
		env = append(env,
			map[string]any{"name": "HF_HOME", "value": mountPath},
			map[string]any{"name": "HF_HUB_CACHE", "value": hubCachePath},
			map[string]any{"name": "HF_HUB_OFFLINE", "value": "1"},
			map[string]any{"name": "TRANSFORMERS_OFFLINE", "value": "1"},
			map[string]any{"name": "HF_MODULES_CACHE", "value": hfModulesCachePath},
		)
		container["env"] = env
		container["volumeMounts"] = []map[string]any{
			{
				"name":      "model-cache",
				"mountPath": mountPath,
				"readOnly":  true,
			},
			{
				"name":      hfModulesScratchVolume,
				"mountPath": hfModulesCachePath,
				"readOnly":  false,
			},
		}
		scratchVol := map[string]any{
			"name":     hfModulesScratchVolume,
			"emptyDir": map[string]any{},
		}
		if volMount.kind == "local-disk" && mountPath != "" {
			podSpec["volumes"] = []map[string]any{
				{
					"name": "model-cache",
					"hostPath": map[string]any{
						"path": mountPath,
						"type": "DirectoryOrCreate",
					},
				},
				scratchVol,
			}
		} else {
			podSpec["volumes"] = []map[string]any{
				{
					"name": "model-cache",
					"persistentVolumeClaim": map[string]any{
						"claimName": volMount.claimName,
						"readOnly":  true,
					},
				},
				scratchVol,
			}
		}
	}
	if runtimeClassName != "" {
		podSpec["runtimeClassName"] = runtimeClassName
	}
	if len(tolerations) > 0 {
		podSpec["tolerations"] = tolerations
	}
	return map[string]any{
		"name":     name,
		"type":     compType,
		"replicas": role.Replicas,
		"podTemplate": map[string]any{
			"spec": podSpec,
		},
	}
}

func sanitizeDNS(value string) string {
	s := strings.ToLower(strings.TrimSpace(value))
	s = nonDNSChars.ReplaceAllString(s, "-")
	return strings.Trim(s, "-")
}

func trimDNS(value string, maxLen int) string {
	if len(value) <= maxLen {
		return strings.TrimRight(value, "-")
	}
	return strings.TrimRight(value[:maxLen], "-")
}

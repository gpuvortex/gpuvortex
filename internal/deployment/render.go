// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
)

var nonDNSChars = regexp.MustCompile(`[^a-z0-9-]+`)

var runtimeImages = map[string]string{
	EngineVLLM:   "nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.3.2",
	EngineSGLang: "nvcr.io/nvidia/ai-dynamo/sglang-runtime:0.3.2",
	EngineTRTLLM: "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:0.3.2",
}

type normalizedDeployment struct {
	model            string
	preset           string
	engine           string
	image            string
	replicas         int
	tp               int
	runtimeClassName string
}

func normalizeDeploymentRequest(req CreateDeploymentRequest) (normalizedDeployment, error) {
	model := strings.TrimSpace(req.Model)
	if model == "" {
		return normalizedDeployment{}, fmt.Errorf("model is required")
	}

	preset := req.Preset
	if preset == "" {
		preset = PresetAggregated
	}
	if preset != PresetAggregated && preset != PresetKVRouter && preset != PresetDisaggregated {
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

	replicas := req.Replicas
	if replicas <= 0 {
		replicas = 1
	}
	tp := req.TensorParallelSize
	if tp <= 0 {
		tp = 1
	}

	runtimeClass := strings.TrimSpace(req.RuntimeClassName)
	if strings.EqualFold(runtimeClass, "auto") {
		runtimeClass = ""
	}

	return normalizedDeployment{
		model:            model,
		preset:           preset,
		engine:           engine,
		image:            image,
		replicas:         replicas,
		tp:               tp,
		runtimeClassName: runtimeClass,
	}, nil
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

	safeTaints := k8s.FilterSafeStaticTolerations(req.Tolerations)
	tolerations := buildPodTolerations(safeTaints)

	components := []map[string]any{
		frontendComponent(norm.preset, tolerations),
	}
	if norm.preset == PresetDisaggregated {
		components = append(components,
			workerComponent("prefill", "prefill", norm.image, norm.model, 1, norm.tp, norm.runtimeClassName, tolerations),
			workerComponent("decode", "decode", norm.image, norm.model, norm.replicas, norm.tp, norm.runtimeClassName, tolerations),
		)
	} else {
		components = append(components, workerComponent("worker", "worker", norm.image, norm.model, norm.replicas, norm.tp, norm.runtimeClassName, tolerations))
	}

	doc := map[string]any{
		"apiVersion": "nvidia.com/v1beta1",
		"kind":       "DynamoGraphDeployment",
		"metadata": map[string]any{
			"name":      "dynamo",
			"namespace": namespace,
			"labels": map[string]string{
				"app.kubernetes.io/managed-by": "gpuvortex",
				"gpuvortex.ai/preset":          norm.preset,
				"gpuvortex.ai/engine":          norm.engine,
			},
		},
		"spec": map[string]any{
			"backendFramework": norm.engine,
			"components":       components,
		},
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

func workerComponent(name, compType, image, model string, replicas, tp int, runtimeClassName string, tolerations []map[string]any) map[string]any {
	podSpec := map[string]any{
		"containers": []map[string]any{
			{
				"name":  "main",
				"image": image,
				"args": []string{
					"--model", model,
					"--tensor-parallel-size", strconv.Itoa(tp),
				},
				"env": []map[string]any{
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
				},
				"resources": map[string]any{
					"limits": map[string]string{
						"nvidia.com/gpu": strconv.Itoa(tp),
					},
				},
			},
		},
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
		"replicas": replicas,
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

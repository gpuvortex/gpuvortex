// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

var nonDNSChars = regexp.MustCompile(`[^a-z0-9-]+`)

var runtimeImages = map[string]string{
	EngineVLLM:   "nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.3.2",
	EngineSGLang: "nvcr.io/nvidia/ai-dynamo/sglang-runtime:0.3.2",
	EngineTRTLLM: "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:0.3.2",
}

// RenderDynamoGraph validates req and produces a nvidia.com/v1beta1 DynamoGraphDeployment.
func RenderDynamoGraph(req CreateDeploymentRequest, namespacePrefix string) (RenderedManifest, error) {
	model := strings.TrimSpace(req.Model)
	if model == "" {
		return RenderedManifest{}, fmt.Errorf("model is required")
	}

	preset := req.Preset
	if preset == "" {
		preset = PresetAggregated
	}
	if preset != PresetAggregated && preset != PresetKVRouter && preset != PresetDisaggregated {
		return RenderedManifest{}, fmt.Errorf("unsupported preset %q", preset)
	}

	engine := req.Engine
	if engine == "" {
		engine = EngineVLLM
	}
	image, ok := runtimeImages[engine]
	if !ok {
		return RenderedManifest{}, fmt.Errorf("unsupported engine %q", engine)
	}

	replicas := req.Replicas
	if replicas <= 0 {
		replicas = 1
	}
	tp := req.TensorParallelSize
	if tp <= 0 {
		tp = 1
	}
	if namespacePrefix == "" {
		namespacePrefix = "gpuvortex-run-"
	}

	slug := sanitizeDNS(req.Name)
	if slug == "" {
		slug = sanitizeDNS(model)
	}
	namespace := trimDNS(namespacePrefix+slug, 63)

	components := []map[string]any{
		frontendComponent(preset),
	}
	if preset == PresetDisaggregated {
		components = append(components,
			workerComponent("prefill", "prefill", image, model, 1, tp),
			workerComponent("decode", "decode", image, model, replicas, tp),
		)
	} else {
		components = append(components, workerComponent("worker", "worker", image, model, replicas, tp))
	}

	doc := map[string]any{
		"apiVersion": "nvidia.com/v1beta1",
		"kind":       "DynamoGraphDeployment",
		"metadata": map[string]any{
			"name":      "dynamo",
			"namespace": namespace,
			"labels": map[string]string{
				"app.kubernetes.io/managed-by": "gpuvortex",
				"gpuvortex.ai/preset":          preset,
				"gpuvortex.ai/engine":          engine,
			},
		},
		"spec": map[string]any{
			"backendFramework": engine,
			"components":       components,
		},
	}

	raw, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return RenderedManifest{}, err
	}

	return RenderedManifest{
		Namespace:   namespace,
		EndpointURL: fmt.Sprintf("http://dynamo-frontend.%s.svc.cluster.local:8000", namespace),
		Manifest:    string(raw) + "\n",
	}, nil
}

func frontendComponent(preset string) map[string]any {
	env := []map[string]any{}
	if preset == PresetKVRouter {
		env = append(env, map[string]any{"name": "DYN_ROUTER_MODE", "value": "kv"})
	}
	return map[string]any{
		"name":     "Frontend",
		"type":     "frontend",
		"replicas": 1,
		"podTemplate": map[string]any{
			"spec": map[string]any{
				"containers": []map[string]any{
					{
						"name":  "main",
						"image": "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:0.3.2",
						"env":   env,
						"ports": []map[string]any{{"name": "http", "containerPort": 8000}},
					},
				},
			},
		},
	}
}

func workerComponent(name, compType, image, model string, replicas, tp int) map[string]any {
	return map[string]any{
		"name":     name,
		"type":     compType,
		"replicas": replicas,
		"podTemplate": map[string]any{
			"spec": map[string]any{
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
			},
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

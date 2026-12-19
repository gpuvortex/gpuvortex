// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
)

func TestRenderDynamoGraphPresets(t *testing.T) {
	tests := []struct {
		name           string
		req            CreateDeploymentRequest
		wantCompTypes  []string
		wantRouterMode bool
	}{
		{
			name: "aggregated vllm",
			req: CreateDeploymentRequest{
				Name:               "qwen-agg",
				Model:              "Qwen/Qwen3-8B",
				Preset:             PresetAggregated,
				Engine:             EngineVLLM,
				Replicas:           2,
				TensorParallelSize: 2,
			},
			wantCompTypes: []string{"frontend", "worker"},
		},
		{
			name: "kv router sglang",
			req: CreateDeploymentRequest{
				Name:   "qwen-kv",
				Model:  "Qwen/Qwen3-8B",
				Preset: PresetKVRouter,
				Engine: EngineSGLang,
			},
			wantCompTypes:  []string{"frontend", "worker"},
			wantRouterMode: true,
		},
		{
			name: "disaggregated trtllm",
			req: CreateDeploymentRequest{
				Name:     "llama-pd",
				Model:    "meta-llama/Llama-3.1-8B",
				Preset:   PresetDisaggregated,
				Engine:   EngineTRTLLM,
				Replicas: 2,
			},
			wantCompTypes: []string{"frontend", "prefill", "decode"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res, err := RenderDynamoGraph(tc.req, "gpuvortex-run-")
			if err != nil {
				t.Fatalf("unexpected render error: %v", err)
			}
			if !strings.HasPrefix(res.Namespace, "gpuvortex-run-") {
				t.Fatalf("expected gpuvortex-run- prefix, got %q", res.Namespace)
			}
			if !strings.Contains(res.Manifest, `"gpuvortex-hf-token"`) {
				t.Fatalf("expected gpuvortex-hf-token reference in manifest")
			}

			var doc struct {
				APIVersion string `json:"apiVersion"`
				Kind       string `json:"kind"`
				Spec       struct {
					Components []struct {
						Type        string `json:"type"`
						PodTemplate struct {
							Spec struct {
								Containers []struct {
									Env []struct {
										Name  string `json:"name"`
										Value string `json:"value"`
									} `json:"env"`
								} `json:"containers"`
							} `json:"spec"`
						} `json:"podTemplate"`
					} `json:"components"`
				} `json:"spec"`
			}
			if err := json.Unmarshal([]byte(res.Manifest), &doc); err != nil {
				t.Fatalf("manifest is not valid JSON: %v", err)
			}
			if doc.APIVersion != "nvidia.com/v1beta1" || doc.Kind != "DynamoGraphDeployment" {
				t.Fatalf("unexpected header: %s %s", doc.APIVersion, doc.Kind)
			}
			if len(doc.Spec.Components) != len(tc.wantCompTypes) {
				t.Fatalf("got %d components, want %d", len(doc.Spec.Components), len(tc.wantCompTypes))
			}
			for i, wantType := range tc.wantCompTypes {
				if doc.Spec.Components[i].Type != wantType {
					t.Fatalf("component[%d].type = %q, want %q", i, doc.Spec.Components[i].Type, wantType)
				}
			}

			hasKV := false
			for _, env := range doc.Spec.Components[0].PodTemplate.Spec.Containers[0].Env {
				if env.Name == "DYN_ROUTER_MODE" && env.Value == "kv" {
					hasKV = true
				}
			}
			if hasKV != tc.wantRouterMode {
				t.Fatalf("DYN_ROUTER_MODE=kv presence = %v, want %v", hasKV, tc.wantRouterMode)
			}
		})
	}
}

func TestRenderDynamoGraphValidation(t *testing.T) {
	if _, err := RenderDynamoGraph(CreateDeploymentRequest{}, "gpuvortex-run-"); err == nil {
		t.Fatal("expected error when model is missing")
	}
	if _, err := RenderDynamoGraph(CreateDeploymentRequest{Model: "org/m", Preset: "bad"}, "gpuvortex-run-"); err == nil {
		t.Fatal("expected error for invalid preset")
	}
	if _, err := RenderDynamoGraph(CreateDeploymentRequest{Model: "org/m", Engine: "bad"}, "gpuvortex-run-"); err == nil {
		t.Fatal("expected error for invalid engine")
	}
}

func TestRenderDynamoGraphRuntimeClassAndSafeTolerations(t *testing.T) {
	// Default request without runtimeClassName or tolerations omits those fields cleanly.
	clean, err := RenderDynamoGraph(CreateDeploymentRequest{
		Name:   "clean-dep",
		Model:  "Qwen/Qwen3-8B",
		Preset: PresetAggregated,
		Engine: EngineVLLM,
	}, "gpuvortex-run-")
	if err != nil {
		t.Fatalf("clean render: %v", err)
	}
	if strings.Contains(clean.Manifest, `"runtimeClassName"`) || strings.Contains(clean.Manifest, `"tolerations"`) {
		t.Fatalf("expected clean manifest without runtimeClassName or tolerations, got:\n%s", clean.Manifest)
	}

	// Explicit runtimeClassName and mixed taints: only safe static taints render (Equal / Exists).
	rendered, err := RenderDynamoGraph(CreateDeploymentRequest{
		Name:               "safe-taints",
		Model:              "Qwen/Qwen3-8B",
		Preset:             PresetDisaggregated,
		Engine:             EngineVLLM,
		Replicas:           2,
		TensorParallelSize: 2,
		RuntimeClassName:   "nvidia",
		Tolerations: []k8s.NodeTaint{
			{Key: "node.kubernetes.io/disk-pressure", Effect: "NoSchedule"},
			{Key: "node.kubernetes.io/not-ready", Effect: "NoSchedule"},
			{Key: "custom.io/evict", Effect: "NoExecute"},
			{Key: "nvidia.com/gpu", Value: "present", Effect: "NoSchedule"},
			{Key: "node-role.kubernetes.io/control-plane", Effect: "NoSchedule"},
		},
	}, "gpuvortex-run-")
	if err != nil {
		t.Fatalf("render with tolerations: %v", err)
	}
	if strings.Contains(rendered.Manifest, "disk-pressure") || strings.Contains(rendered.Manifest, "not-ready") || strings.Contains(rendered.Manifest, "NoExecute") {
		t.Fatalf("unsafe taint leaked into manifest:\n%s", rendered.Manifest)
	}
	if rendered.ResolvedRuntimeClass != "nvidia" || len(rendered.AutoTolerations) != 2 {
		t.Fatalf("unexpected resolved metadata: rc=%q tolerations=%+v", rendered.ResolvedRuntimeClass, rendered.AutoTolerations)
	}

	var doc struct {
		Spec struct {
			Components []struct {
				Type        string `json:"type"`
				PodTemplate struct {
					Spec struct {
						RuntimeClassName string `json:"runtimeClassName"`
						Tolerations      []struct {
							Key      string `json:"key"`
							Operator string `json:"operator"`
							Value    string `json:"value"`
							Effect   string `json:"effect"`
						} `json:"tolerations"`
					} `json:"spec"`
				} `json:"podTemplate"`
			} `json:"components"`
		} `json:"spec"`
	}
	if err := json.Unmarshal([]byte(rendered.Manifest), &doc); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	for _, comp := range doc.Spec.Components {
		if len(comp.PodTemplate.Spec.Tolerations) != 2 {
			t.Fatalf("expected 2 tolerations on component %s, got %+v", comp.Type, comp.PodTemplate.Spec.Tolerations)
		}
		if comp.PodTemplate.Spec.Tolerations[0].Key != "node-role.kubernetes.io/control-plane" || comp.PodTemplate.Spec.Tolerations[0].Operator != "Exists" {
			t.Fatalf("expected Exists operator for empty-value taint on %s, got %+v", comp.Type, comp.PodTemplate.Spec.Tolerations[0])
		}
		if comp.PodTemplate.Spec.Tolerations[1].Key != "nvidia.com/gpu" || comp.PodTemplate.Spec.Tolerations[1].Operator != "Equal" || comp.PodTemplate.Spec.Tolerations[1].Value != "present" {
			t.Fatalf("expected Equal operator for valued taint on %s, got %+v", comp.Type, comp.PodTemplate.Spec.Tolerations[1])
		}
		if comp.Type != "frontend" && comp.PodTemplate.Spec.RuntimeClassName != "nvidia" {
			t.Fatalf("expected runtimeClassName=nvidia on worker component %s, got %q", comp.Type, comp.PodTemplate.Spec.RuntimeClassName)
		}
		if comp.Type == "frontend" && comp.PodTemplate.Spec.RuntimeClassName != "" {
			t.Fatalf("did not expect runtimeClassName on frontend, got %q", comp.PodTemplate.Spec.RuntimeClassName)
		}
	}
}

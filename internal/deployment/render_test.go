// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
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

func TestRenderDynamoGraphIndependentDisaggRoles(t *testing.T) {
	engines := []struct {
		engine       string
		wantMaxLen   string
		wantMemFlag  string
		wantEPFlag   string
		wantEPSecond string
	}{
		{EngineVLLM, "--max-model-len", "--gpu-memory-utilization", "--enable-expert-parallel", ""},
		{EngineSGLang, "--context-length", "--mem-fraction-static", "--ep-size", "2"},
		{EngineTRTLLM, "--max-seq-len", "--kv-cache-free-gpu-memory-fraction", "--moe_ep_size", "2"},
	}

	for _, tc := range engines {
		t.Run(tc.engine, func(t *testing.T) {
			req := CreateDeploymentRequest{
				Name:   "pd-indep",
				Model:  "Qwen/Qwen3-32B",
				Preset: PresetDisaggregated,
				Engine: tc.engine,
				Roles: &DeploymentRoles{
					Prefill: &RoleConfig{
						Replicas:             2,
						TensorParallelSize:   2,
						PipelineParallelSize: 1,
						DataParallelSize:     2,
						ExpertParallelSize:   2,
						MaxModelLen:          16384,
						GPUMemoryUtilization: 0.85,
						EngineArgs:           []string{"--custom-prefill"},
					},
					Decode: &RoleConfig{
						Replicas:             3,
						TensorParallelSize:   4,
						PipelineParallelSize: 2,
						DataParallelSize:     1,
						MaxModelLen:          8192,
						GPUMemoryUtilization: 0.92,
						EngineArgs:           []string{"--custom-decode"},
					},
				},
			}
			rendered, err := RenderDynamoGraph(req, "gpuvortex-run-")
			if err != nil {
				t.Fatalf("render %s: %v", tc.engine, err)
			}

			var doc struct {
				Spec struct {
					Components []struct {
						Name        string `json:"name"`
						Type        string `json:"type"`
						Replicas    int    `json:"replicas"`
						PodTemplate struct {
							Spec struct {
								Containers []struct {
									Args      []string `json:"args"`
									Resources struct {
										Requests map[string]string `json:"requests"`
										Limits   map[string]string `json:"limits"`
									} `json:"resources"`
								} `json:"containers"`
							} `json:"spec"`
						} `json:"podTemplate"`
					} `json:"components"`
				} `json:"spec"`
			}
			if err := json.Unmarshal([]byte(rendered.Manifest), &doc); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			if len(doc.Spec.Components) != 3 {
				t.Fatalf("expected 3 components, got %d", len(doc.Spec.Components))
			}

			prefill := doc.Spec.Components[1]
			if prefill.Type != "prefill" || prefill.Replicas != 2 {
				t.Fatalf("unexpected prefill header: %+v", prefill)
			}
			pc := prefill.PodTemplate.Spec.Containers[0]
			if pc.Resources.Requests["nvidia.com/gpu"] != "4" || pc.Resources.Limits["nvidia.com/gpu"] != "4" {
				t.Fatalf("expected prefill GPU req/limit=4 (TP2*PP1*DP2), got %+v", pc.Resources)
			}
			joinedPrefill := strings.Join(pc.Args, " ")
			for _, want := range []string{"--tensor-parallel-size 2", "--data-parallel-size 2", tc.wantEPFlag, tc.wantMaxLen + " 16384", tc.wantMemFlag + " 0.85", "--custom-prefill"} {
				if !strings.Contains(joinedPrefill, want) {
					t.Fatalf("%s prefill args missing %q: %s", tc.engine, want, joinedPrefill)
				}
			}
			if tc.wantEPSecond != "" && !strings.Contains(joinedPrefill, tc.wantEPFlag+" "+tc.wantEPSecond) {
				t.Fatalf("%s prefill args missing %s %s: %s", tc.engine, tc.wantEPFlag, tc.wantEPSecond, joinedPrefill)
			}

			decode := doc.Spec.Components[2]
			if decode.Type != "decode" || decode.Replicas != 3 {
				t.Fatalf("unexpected decode header: %+v", decode)
			}
			dc := decode.PodTemplate.Spec.Containers[0]
			if dc.Resources.Requests["nvidia.com/gpu"] != "8" || dc.Resources.Limits["nvidia.com/gpu"] != "8" {
				t.Fatalf("expected decode GPU req/limit=8 (TP4*PP2*DP1), got %+v", dc.Resources)
			}
			joinedDecode := strings.Join(dc.Args, " ")
			for _, want := range []string{"--tensor-parallel-size 4", "--pipeline-parallel-size 2", tc.wantMaxLen + " 8192", tc.wantMemFlag + " 0.92", "--custom-decode"} {
				if !strings.Contains(joinedDecode, want) {
					t.Fatalf("%s decode args missing %q: %s", tc.engine, want, joinedDecode)
				}
			}
		})
	}
}

func TestRenderDynamoGraphVolumeMountAndAutoscaling(t *testing.T) {
	pvcVol := &store.VolumeRecord{
		ID:        "vol-pvc1",
		Name:      "weights-pvc",
		Namespace: "gpuvortex-storage",
		Kind:      "pvc",
		Path:      "/cache/models",
	}
	resPVC, err := RenderDynamoGraph(CreateDeploymentRequest{
		Name:               "with-pvc",
		Model:              "Qwen/Qwen3-8B",
		ModelCacheVolumeID: pvcVol.ID,
		ModelCacheVolume:   pvcVol,
		Autoscaling:        &AutoscalingConfig{Enabled: false, MinReplicas: 1, MaxReplicas: 4},
	}, "gpuvortex-run-")
	if err != nil {
		t.Fatalf("render pvc: %v", err)
	}
	if !strings.Contains(resPVC.Manifest, `"claimName": "weights-pvc"`) || !strings.Contains(resPVC.Manifest, `"readOnly": true`) || !strings.Contains(resPVC.Manifest, `"gpuvortex.ai/model-cache-volume": "vol-pvc1"`) || !strings.Contains(resPVC.Manifest, `"mountPath": "/cache/models"`) {
		t.Fatalf("missing expected PVC mount/annotations:\n%s", resPVC.Manifest)
	}
	if strings.Contains(resPVC.Manifest, `"autoscaling"`) {
		t.Fatalf("expected autoscaling omitted when disabled:\n%s", resPVC.Manifest)
	}

	localVol := &store.VolumeRecord{
		ID:        "vol-local1",
		Name:      "nvme-local",
		Namespace: "gpuvortex-storage",
		Kind:      "local-disk",
		Path:      "/mnt/nvme",
	}
	resLocal, err := RenderDynamoGraph(CreateDeploymentRequest{
		Name:               "with-local",
		Model:              "Qwen/Qwen3-8B",
		ModelCacheVolumeID: localVol.ID,
		ModelCacheVolume:   localVol,
		Autoscaling:        &AutoscalingConfig{Enabled: true, MinReplicas: 2, MaxReplicas: 6},
	}, "gpuvortex-run-")
	if err != nil {
		t.Fatalf("render local+autoscaling: %v", err)
	}
	if !strings.Contains(resLocal.Manifest, `"hostPath"`) || !strings.Contains(resLocal.Manifest, `"/mnt/nvme"`) {
		t.Fatalf("expected hostPath mount for local-disk:\n%s", resLocal.Manifest)
	}
	if !strings.Contains(resLocal.Manifest, `"gpuvortex.ai/autoscaling": "enabled"`) || !strings.Contains(resLocal.Manifest, `"maxReplicas": 6`) || !strings.Contains(resLocal.Manifest, `"targetMetric": "kv_cache_usage"`) {
		t.Fatalf("expected autoscaling block when enabled:\n%s", resLocal.Manifest)
	}
}

func TestValidationAndPlanDigest(t *testing.T) {
	// Evaluation mode rejects autoscaling.enabled=true with 422 APIError.
	_, err := RenderDynamoGraph(CreateDeploymentRequest{
		Model:          "Qwen/Qwen3-8B",
		EvaluationMode: true,
		Autoscaling:    &AutoscalingConfig{Enabled: true, MinReplicas: 1, MaxReplicas: 2},
	}, "gpuvortex-run-")
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusUnprocessableEntity || apiErr.Code != "autoscaling_disabled_for_evaluation" {
		t.Fatalf("expected 422 autoscaling_disabled_for_evaluation, got %v", err)
	}

	// Evaluation mode allows explicit autoscaling.enabled=false.
	if _, err := RenderDynamoGraph(CreateDeploymentRequest{
		Model:          "Qwen/Qwen3-8B",
		EvaluationMode: true,
		Autoscaling:    &AutoscalingConfig{Enabled: false},
	}, "gpuvortex-run-"); err != nil {
		t.Fatalf("expected eval mode with autoscaling disabled to pass, got %v", err)
	}

	invalidCases := []struct {
		name string
		req  CreateDeploymentRequest
	}{
		{"negative replicas", CreateDeploymentRequest{Model: "m", Replicas: -1}},
		{"zero role replicas", CreateDeploymentRequest{Model: "m", Roles: &DeploymentRoles{Worker: &RoleConfig{Replicas: 0, TensorParallelSize: 1}}}},
		{"zero role tp", CreateDeploymentRequest{Model: "m", Roles: &DeploymentRoles{Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 0}}}},
		{"negative pp", CreateDeploymentRequest{Model: "m", Roles: &DeploymentRoles{Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 1, PipelineParallelSize: -1}}}},
		{"bad gpu util high", CreateDeploymentRequest{Model: "m", Roles: &DeploymentRoles{Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 1, GPUMemoryUtilization: 1.5}}}},
		{"bad gpu util neg", CreateDeploymentRequest{Model: "m", Roles: &DeploymentRoles{Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 1, GPUMemoryUtilization: -0.1}}}},
		{"disagg with worker role", CreateDeploymentRequest{Model: "m", Preset: PresetDisaggregated, Roles: &DeploymentRoles{Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 1}}}},
		{"agg with prefill role", CreateDeploymentRequest{Model: "m", Preset: PresetAggregated, Roles: &DeploymentRoles{Prefill: &RoleConfig{Replicas: 1, TensorParallelSize: 1}}}},
		{"autoscale min < 1", CreateDeploymentRequest{Model: "m", Autoscaling: &AutoscalingConfig{Enabled: true, MinReplicas: 0, MaxReplicas: 2}}},
		{"autoscale max < min", CreateDeploymentRequest{Model: "m", Autoscaling: &AutoscalingConfig{Enabled: true, MinReplicas: 3, MaxReplicas: 2}}},
	}
	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := RenderDynamoGraph(tc.req, "gpuvortex-run-"); err == nil {
				t.Fatalf("expected validation error for %s", tc.name)
			}
		})
	}

	req1 := CreateDeploymentRequest{Name: "digest-test", ClusterID: "cls-1", Model: "Qwen/Qwen3-8B", Preset: PresetAggregated, Replicas: 1, TensorParallelSize: 1}
	r1, err := RenderDynamoGraph(req1, "gpuvortex-run-")
	if err != nil {
		t.Fatalf("render req1: %v", err)
	}
	d1, err := ComputePlanDigest(req1, r1.Manifest)
	if err != nil {
		t.Fatalf("digest 1: %v", err)
	}
	d1Repeat, err := ComputePlanDigest(req1, r1.Manifest)
	if err != nil || d1 != d1Repeat || !strings.HasPrefix(d1, "sha256:") {
		t.Fatalf("expected deterministic sha256 digest, got %q vs %q err=%v", d1, d1Repeat, err)
	}
	req2 := req1
	req2.Replicas = 2
	r2, _ := RenderDynamoGraph(req2, "gpuvortex-run-")
	d2, err := ComputePlanDigest(req2, r2.Manifest)
	if err != nil || d2 == d1 {
		t.Fatalf("expected digest to change when replicas change: d1=%q d2=%q err=%v", d1, d2, err)
	}
}

func TestReadOnlyModelCacheHardeningAllPresets(t *testing.T) {
	pvcVol := &store.VolumeRecord{
		ID:        "vol-ro-cache",
		Name:      "weights-ro-pvc",
		Namespace: "gpuvortex-storage",
		Kind:      "pvc",
		Path:      "/cache/models",
	}
	presets := []string{PresetAggregated, PresetKVRouter, PresetDisaggregated, PresetWideEP}

	for _, preset := range presets {
		t.Run(preset, func(t *testing.T) {
			res, err := RenderDynamoGraph(CreateDeploymentRequest{
				Name:               "cache-" + preset,
				Model:              "mistralai/Mixtral-8x7B-Instruct-v0.1",
				Preset:             preset,
				Engine:             EngineVLLM,
				Replicas:           1,
				TensorParallelSize: 2,
				ModelCacheVolumeID: pvcVol.ID,
				ModelCacheVolume:   pvcVol,
			}, "gpuvortex-run-")
			if err != nil {
				t.Fatalf("render %s: %v", preset, err)
			}

			var doc struct {
				Spec struct {
					Components []struct {
						Name        string `json:"name"`
						Type        string `json:"type"`
						PodTemplate struct {
							Spec struct {
								Volumes []struct {
									Name     string         `json:"name"`
									EmptyDir map[string]any `json:"emptyDir"`
								} `json:"volumes"`
								Containers []struct {
									Env []struct {
										Name      string         `json:"name"`
										Value     string         `json:"value"`
										ValueFrom map[string]any `json:"valueFrom"`
									} `json:"env"`
									VolumeMounts []struct {
										Name      string `json:"name"`
										MountPath string `json:"mountPath"`
										ReadOnly  bool   `json:"readOnly"`
									} `json:"volumeMounts"`
								} `json:"containers"`
							} `json:"spec"`
						} `json:"podTemplate"`
					} `json:"components"`
				} `json:"spec"`
			}
			if err := json.Unmarshal([]byte(res.Manifest), &doc); err != nil {
				t.Fatalf("unmarshal manifest: %v", err)
			}
			roleCount := 0
			for _, comp := range doc.Spec.Components {
				if comp.Type == "frontend" {
					continue
				}
				roleCount++
				ctr := comp.PodTemplate.Spec.Containers[0]
				envMap := make(map[string]string, len(ctr.Env))
				hasHFTokenSecret := false
				for _, e := range ctr.Env {
					if e.Name == "HF_TOKEN" && e.ValueFrom != nil {
						hasHFTokenSecret = true
					} else {
						envMap[e.Name] = e.Value
					}
				}
				if !hasHFTokenSecret {
					t.Fatalf("%s/%s missing preserved HF_TOKEN valueFrom secret", preset, comp.Name)
				}
				wantEnv := map[string]string{
					"HF_HOME":              "/cache/models",
					"HF_HUB_CACHE":         "/cache/models/hub",
					"HF_HUB_OFFLINE":       "1",
					"TRANSFORMERS_OFFLINE": "1",
					"HF_MODULES_CACHE":     "/tmp/hf-modules",
				}
				for k, wantV := range wantEnv {
					if envMap[k] != wantV {
						t.Fatalf("%s/%s env %s = %q, want %q", preset, comp.Name, k, envMap[k], wantV)
					}
				}

				foundCacheMount, foundScratchMount := false, false
				for _, m := range ctr.VolumeMounts {
					if m.Name == "model-cache" && m.MountPath == "/cache/models" && m.ReadOnly {
						foundCacheMount = true
					}
					if m.Name == "hf-modules-scratch" && m.MountPath == "/tmp/hf-modules" && !m.ReadOnly {
						foundScratchMount = true
					}
				}
				if !foundCacheMount || !foundScratchMount {
					t.Fatalf("%s/%s missing expected mounts: cache=%v scratch=%v mounts=%+v", preset, comp.Name, foundCacheMount, foundScratchMount, ctr.VolumeMounts)
				}

				foundScratchVol := false
				for _, v := range comp.PodTemplate.Spec.Volumes {
					if v.Name == "hf-modules-scratch" && v.EmptyDir != nil {
						foundScratchVol = true
					}
				}
				if !foundScratchVol {
					t.Fatalf("%s/%s missing hf-modules-scratch emptyDir volume: %+v", preset, comp.Name, comp.PodTemplate.Spec.Volumes)
				}
			}
			if roleCount == 0 {
				t.Fatalf("expected at least one worker role for %s", preset)
			}
		})
	}
}

func TestRenderDynamoGraphWideEPAllEngines(t *testing.T) {
	cases := []struct {
		name         string
		engine       string
		backend      string
		wantArgs     []string
		forbidArgs   []string
		wantEnv      map[string]string
	}{
		{
			name:    "vllm deepep",
			engine:  EngineVLLM,
			backend: "deepep",
			wantArgs: []string{
				"--enable-expert-parallel",
				"--data-parallel-size 2",
				"--enable-dp-attention",
				"--all2all-backend deepep_high_throughput",
			},
			wantEnv: map[string]string{
				"DYN_EXPERT_PARALLEL_SIZE": "4",
				"DYN_WIDE_EP_BACKEND":      "deepep",
				"DYN_WIDE_EP_NUM_SLOTS":    "16",
			},
		},
		{
			name:    "vllm nccl",
			engine:  EngineVLLM,
			backend: "nccl",
			wantArgs: []string{
				"--enable-expert-parallel",
				"--data-parallel-size 2",
				"--enable-dp-attention",
				"--all2all-backend allgather_reducescatter",
			},
			wantEnv: map[string]string{
				"DYN_EXPERT_PARALLEL_SIZE": "4",
				"DYN_WIDE_EP_BACKEND":      "nccl",
				"DYN_WIDE_EP_NUM_SLOTS":    "16",
			},
		},
		{
			name:    "sglang deepep",
			engine:  EngineSGLang,
			backend: "deepep",
			wantArgs: []string{
				"--ep-size 4",
				"--dp-size 2",
				"--enable-dp-attention",
				"--moe-a2a-backend deepep",
			},
			forbidArgs: []string{"--data-parallel-size"},
			wantEnv: map[string]string{
				"DYN_EXPERT_PARALLEL_SIZE": "4",
				"DYN_WIDE_EP_BACKEND":      "deepep",
				"DYN_WIDE_EP_NUM_SLOTS":    "16",
			},
		},
		{
			name:    "trtllm nccl",
			engine:  EngineTRTLLM,
			backend: "nccl",
			wantArgs: []string{
				"--enable-expert-parallel",
				"--moe_ep_size 4",
			},
			wantEnv: map[string]string{
				"DYN_DP_ATTENTION":      "1",
				"DYN_WIDE_EP_BACKEND":   "nccl",
				"DYN_WIDE_EP_NUM_SLOTS": "16",
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res, err := RenderDynamoGraph(CreateDeploymentRequest{
				Name:   "wideep-" + tc.engine,
				Model:  "mistralai/Mixtral-8x7B-Instruct-v0.1",
				Preset: PresetWideEP,
				Engine: tc.engine,
				Roles: &DeploymentRoles{
					Worker: &RoleConfig{
						Replicas:           1,
						TensorParallelSize: 2,
						DataParallelSize:   2,
						ExpertParallelSize: 4,
						DPAttention:        true,
						WideEPBackend:      tc.backend,
						WideEPNumSlots:     16,
					},
				},
			}, "gpuvortex-run-")
			if err != nil {
				t.Fatalf("render %s: %v", tc.name, err)
			}
			if !strings.Contains(res.Manifest, `"gpuvortex.ai/preset": "dynamo-wide-ep"`) {
				t.Fatalf("missing dynamo-wide-ep label:\n%s", res.Manifest)
			}

			var doc struct {
				Spec struct {
					Components []struct {
						Type        string `json:"type"`
						PodTemplate struct {
							Spec struct {
								Containers []struct {
									Args []string `json:"args"`
									Env  []struct {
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
				t.Fatalf("unmarshal: %v", err)
			}
			worker := doc.Spec.Components[1].PodTemplate.Spec.Containers[0]
			joinedArgs := strings.Join(worker.Args, " ")
			for _, want := range tc.wantArgs {
				if !strings.Contains(joinedArgs, want) {
					t.Fatalf("%s args missing %q: %s", tc.name, want, joinedArgs)
				}
			}
			for _, forbid := range tc.forbidArgs {
				if strings.Contains(joinedArgs, forbid) {
					t.Fatalf("%s args must not contain %q: %s", tc.name, forbid, joinedArgs)
				}
			}
			envMap := make(map[string]string, len(worker.Env))
			for _, e := range worker.Env {
				envMap[e.Name] = e.Value
			}
			for k, wantV := range tc.wantEnv {
				if envMap[k] != wantV {
					t.Fatalf("%s env %s = %q, want %q", tc.name, k, envMap[k], wantV)
				}
			}
		})
	}
}

func TestRenderDynamoGraphWideEPValidation(t *testing.T) {
	// Omitted preset defaults strictly to dynamo-agg, never dynamo-wide-ep.
	defaultRes, err := RenderDynamoGraph(CreateDeploymentRequest{
		Name:  "default-preset",
		Model: "Qwen/Qwen3-8B",
	}, "gpuvortex-run-")
	if err != nil {
		t.Fatalf("default render: %v", err)
	}
	if !strings.Contains(defaultRes.Manifest, `"gpuvortex.ai/preset": "dynamo-agg"`) {
		t.Fatalf("expected default preset dynamo-agg, got:\n%s", defaultRes.Manifest)
	}

	// Unknown wideEpBackend -> 422.
	_, err = RenderDynamoGraph(CreateDeploymentRequest{
		Name:   "bad-backend",
		Model:  "mistralai/Mixtral-8x7B-Instruct-v0.1",
		Preset: PresetWideEP,
		Roles: &DeploymentRoles{
			Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 2, WideEPBackend: "invalid"},
		},
	}, "gpuvortex-run-")
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusUnprocessableEntity || apiErr.Code != "invalid_wide_ep_backend" {
		t.Fatalf("expected 422 invalid_wide_ep_backend, got %v", err)
	}

	// Negative wideEpNumSlots -> 422.
	_, err = RenderDynamoGraph(CreateDeploymentRequest{
		Name:   "bad-slots",
		Model:  "mistralai/Mixtral-8x7B-Instruct-v0.1",
		Preset: PresetWideEP,
		Roles: &DeploymentRoles{
			Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 2, WideEPNumSlots: -1},
		},
	}, "gpuvortex-run-")
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusUnprocessableEntity || apiErr.Code != "invalid_wide_ep_num_slots" {
		t.Fatalf("expected 422 invalid_wide_ep_num_slots, got %v", err)
	}

	// Invalid EP divisibility -> 422.
	_, err = RenderDynamoGraph(CreateDeploymentRequest{
		Name:   "bad-ep-div",
		Model:  "mistralai/Mixtral-8x7B-Instruct-v0.1",
		Preset: PresetWideEP,
		Roles: &DeploymentRoles{
			Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 2, DataParallelSize: 2, ExpertParallelSize: 3},
		},
	}, "gpuvortex-run-")
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusUnprocessableEntity || apiErr.Code != "invalid_ep_divisibility" {
		t.Fatalf("expected 422 invalid_ep_divisibility, got %v", err)
	}
}

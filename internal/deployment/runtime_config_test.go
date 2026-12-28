// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/gpuvortex/gpuvortex/internal/store"
)

func intPtr(v int) *int           { return &v }
func floatPtr(v float64) *float64 { return &v }

func renderTestManifest(t *testing.T, preset, engine string) string {
	t.Helper()
	res, err := RenderDynamoGraph(CreateDeploymentRequest{
		Name:               "rt-test",
		Model:              "Qwen/Qwen3-8B",
		Preset:             preset,
		Engine:             engine,
		Replicas:           1,
		TensorParallelSize: 1,
	}, "gpuvortex-run-")
	if err != nil {
		t.Fatalf("RenderDynamoGraph: %v", err)
	}
	return res.Manifest
}

func TestParseAndPatchPreservesProtectedHFToken(t *testing.T) {
	manifest := renderTestManifest(t, PresetKVRouter, EngineVLLM)

	parsed, err := parseRuntimeConfigFromManifest(manifest, EngineVLLM)
	if err != nil {
		t.Fatalf("parseRuntimeConfigFromManifest: %v", err)
	}
	if len(parsed.protected) != 1 || parsed.protected[0] != "HF_TOKEN" {
		t.Fatalf("expected protected=[HF_TOKEN], got %v", parsed.protected)
	}
	if _, exposed := parsed.components["worker"].Env["HF_TOKEN"]; exposed {
		t.Fatal("protected HF_TOKEN must never appear in editable env map")
	}
	if parsed.routerEnv["DYN_ROUTER_MODE"] != "kv" {
		t.Fatalf("expected DYN_ROUTER_MODE=kv in routerEnv, got %+v", parsed.routerEnv)
	}

	args := []string{"--model", "Qwen/Qwen3-8B", "--tensor-parallel-size", "1", "--enforce-eager"}
	res, roleUpd, sumRep, err := applyRuntimeConfigPatch(manifest, EngineVLLM, RuntimeConfigPatchRequest{
		Components: map[string]ComponentRuntimePatch{
			"worker": {
				Replicas:             intPtr(2),
				EngineArgs:           &args,
				MaxModelLen:          intPtr(16384),
				GPUMemoryUtilization: floatPtr(0.88),
				Env: map[string]string{
					"VLLM_LOGGING_LEVEL": "DEBUG",
				},
				UnsetEnv: []string{"NON_EXISTENT"},
			},
		},
		RouterEnv: map[string]string{
			"DYN_ROUTER_MODE": "round-robin",
		},
	})
	if err != nil {
		t.Fatalf("applyRuntimeConfigPatch: %v", err)
	}
	if !res.Changed || res.Diff == "" || sumRep == nil || *sumRep != 2 || roleUpd["worker"].maxLen == nil || *roleUpd["worker"].maxLen != 16384 {
		t.Fatalf("unexpected patch result: changed=%v sumRep=%v roleUpd=%+v diff=%q", res.Changed, sumRep, roleUpd, res.Diff)
	}
	if !strings.Contains(res.Diff, "--- a/manifest.json") || !strings.Contains(res.Diff, "+++ b/manifest.json") || !strings.Contains(res.Diff, "@@") {
		t.Fatalf("expected standard unified diff headers, got:\n%s", res.Diff)
	}
	if !strings.Contains(res.AfterManifest, `"gpuvortex-hf-token"`) || !strings.Contains(res.AfterManifest, `"secretKeyRef"`) {
		t.Fatalf("expected gpuvortex-hf-token valueFrom preserved in patched manifest:\n%s", res.AfterManifest)
	}

	var doc map[string]any
	if err := json.Unmarshal([]byte(res.AfterManifest), &doc); err != nil {
		t.Fatalf("unmarshal after manifest: %v", err)
	}
	afterParsed, err := parseRuntimeConfigFromManifest(res.AfterManifest, EngineVLLM)
	if err != nil {
		t.Fatalf("re-parse after manifest: %v", err)
	}
	if len(afterParsed.protected) != 1 || afterParsed.protected[0] != "HF_TOKEN" {
		t.Fatalf("expected HF_TOKEN still protected after patch, got %v", afterParsed.protected)
	}
	if afterParsed.components["worker"].Env["VLLM_LOGGING_LEVEL"] != "DEBUG" {
		t.Fatalf("expected VLLM_LOGGING_LEVEL=DEBUG, got %+v", afterParsed.components["worker"].Env)
	}
	if afterParsed.routerEnv["DYN_ROUTER_MODE"] != "round-robin" {
		t.Fatalf("expected router mode updated, got %+v", afterParsed.routerEnv)
	}
	if afterParsed.components["worker"].MaxModelLen != 16384 || afterParsed.components["worker"].GPUMemoryUtilization != 0.88 {
		t.Fatalf("expected tuning flags updated, got %+v", afterParsed.components["worker"])
	}
}

func TestRuntimeConfigRejectsProtectedAndPlaintextSecrets(t *testing.T) {
	manifest := renderTestManifest(t, PresetKVRouter, EngineVLLM)

	// Overwrite HF_TOKEN -> 422 protected_env_immutable.
	_, _, _, err := applyRuntimeConfigPatch(manifest, EngineVLLM, RuntimeConfigPatchRequest{
		Components: map[string]ComponentRuntimePatch{
			"worker": {Env: map[string]string{"HF_TOKEN": "plain-value"}},
		},
	})
	assertAPIError(t, err, http.StatusUnprocessableEntity, "protected_env_immutable")

	// Unset HF_TOKEN -> 422 protected_env_immutable.
	_, _, _, err = applyRuntimeConfigPatch(manifest, EngineVLLM, RuntimeConfigPatchRequest{
		Components: map[string]ComponentRuntimePatch{
			"worker": {UnsetEnv: []string{"HF_TOKEN"}},
		},
	})
	assertAPIError(t, err, http.StatusUnprocessableEntity, "protected_env_immutable")

	secretCases := []struct {
		name  string
		patch RuntimeConfigPatchRequest
	}{
		{
			name: "hf token in plain env",
			patch: RuntimeConfigPatchRequest{
				Components: map[string]ComponentRuntimePatch{
					"worker": {Env: map[string]string{"EXTRA_FLAG": "hf_AbCdEf1234567890"}},
				},
			},
		},
		{
			name: "bearer in plain env",
			patch: RuntimeConfigPatchRequest{
				Components: map[string]ComponentRuntimePatch{
					"worker": {Env: map[string]string{"UPSTREAM_HDR": "Bearer abcdef123456"}},
				},
			},
		},
		{
			name: "url password in plain env",
			patch: RuntimeConfigPatchRequest{
				Components: map[string]ComponentRuntimePatch{
					"worker": {Env: map[string]string{"CACHE_URL": "https://user:pass@cache.internal/repo"}},
				},
			},
		},
		{
			name: "pem key in plain env",
			patch: RuntimeConfigPatchRequest{
				Components: map[string]ComponentRuntimePatch{
					"worker": {Env: map[string]string{"CERT_DATA": "-----BEGIN PRIVATE KEY-----\nabc"}},
				},
			},
		},
		{
			name: "sensitive env key with plaintext value",
			patch: RuntimeConfigPatchRequest{
				Components: map[string]ComponentRuntimePatch{
					"worker": {Env: map[string]string{"OPENAI_API_KEY": "plain-key"}},
				},
			},
		},
		{
			name: "secret flag in engineArgs",
			patch: RuntimeConfigPatchRequest{
				Components: map[string]ComponentRuntimePatch{
					"worker": {EngineArgs: &[]string{"--model", "Qwen/Qwen3-8B", "--api-key", "secret123"}},
				},
			},
		},
		{
			name: "secret in routerEnv",
			patch: RuntimeConfigPatchRequest{
				RouterEnv: map[string]string{"DYN_ROUTER_AUTH": "hf_AbCdEf1234567890"},
			},
		},
	}

	for _, tc := range secretCases {
		t.Run(tc.name, func(t *testing.T) {
			_, _, _, err := applyRuntimeConfigPatch(manifest, EngineVLLM, tc.patch)
			assertAPIError(t, err, http.StatusUnprocessableEntity, "secret_in_runtime_config")
		})
	}
}

func TestRuntimeConfigEngineSpecificFlagsAndNoOpDiff(t *testing.T) {
	cases := []struct {
		engine     string
		wantMaxLen string
		wantMem    string
	}{
		{EngineVLLM, "--max-model-len", "--gpu-memory-utilization"},
		{EngineSGLang, "--context-length", "--mem-fraction-static"},
		{EngineTRTLLM, "--max-seq-len", "--kv-cache-free-gpu-memory-fraction"},
	}

	for _, tc := range cases {
		t.Run(tc.engine, func(t *testing.T) {
			manifest := renderTestManifest(t, PresetAggregated, tc.engine)
			res, _, _, err := applyRuntimeConfigPatch(manifest, tc.engine, RuntimeConfigPatchRequest{
				Components: map[string]ComponentRuntimePatch{
					"worker": {
						MaxModelLen:          intPtr(32768),
						GPUMemoryUtilization: floatPtr(0.82),
					},
				},
			})
			if err != nil {
				t.Fatalf("patch %s: %v", tc.engine, err)
			}
			if !strings.Contains(res.AfterManifest, tc.wantMaxLen) || !strings.Contains(res.AfterManifest, tc.wantMem) {
				t.Fatalf("expected %s and %s in %s manifest:\n%s", tc.wantMaxLen, tc.wantMem, tc.engine, res.AfterManifest)
			}
			// Re-applying identical values yields no-op with empty diff.
			noop, _, _, err := applyRuntimeConfigPatch(res.AfterManifest, tc.engine, RuntimeConfigPatchRequest{
				Components: map[string]ComponentRuntimePatch{
					"worker": {
						MaxModelLen:          intPtr(32768),
						GPUMemoryUtilization: floatPtr(0.82),
					},
				},
			})
			if err != nil {
				t.Fatalf("noop patch %s: %v", tc.engine, err)
			}
			if noop.Changed || noop.Diff != "" || len(noop.ChangedFields) != 0 {
				t.Fatalf("expected no-op diff, got changed=%v fields=%v diff=%q", noop.Changed, noop.ChangedFields, noop.Diff)
			}
		})
	}
}

func TestUnifiedDiff(t *testing.T) {
	if got := UnifiedDiff("a/f", "b/f", "same\n", "same\n"); got != "" {
		t.Fatalf("expected empty diff for identical content, got %q", got)
	}
	before := "l1\nl2\nl3\nl4\nl5\n"
	after := "l1\nl2\nchanged\nl4\nl5\n"
	diff := UnifiedDiff("a/manifest.json", "b/manifest.json", before, after)
	for _, want := range []string{"--- a/manifest.json", "+++ b/manifest.json", "@@ -1,5 +1,5 @@", "-l3", "+changed"} {
		if !strings.Contains(diff, want) {
			t.Fatalf("diff missing %q:\n%s", want, diff)
		}
	}
}

func assertAPIError(t *testing.T, err error, wantStatus int, wantCode string) {
	t.Helper()
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APIError(%d, %s), got %v", wantStatus, wantCode, err)
	}
	if apiErr.Status != wantStatus || apiErr.Code != wantCode {
		t.Fatalf("got APIError(%d, %s), want (%d, %s): %s", apiErr.Status, apiErr.Code, wantStatus, wantCode, apiErr.Message)
	}
}

func TestRuntimeConfigPreservesCacheHardeningAndWideEP(t *testing.T) {
	vol := &store.VolumeRecord{
		ID:        "vol-wideep-cache",
		Name:      "wideep-pvc",
		Namespace: "gpuvortex-storage",
		Kind:      "pvc",
		Path:      "/cache/models",
	}
	rendered, err := RenderDynamoGraph(CreateDeploymentRequest{
		Name:               "wideep-rt",
		Model:              "mistralai/Mixtral-8x7B-Instruct-v0.1",
		Preset:             PresetWideEP,
		Engine:             EngineVLLM,
		ModelCacheVolumeID: vol.ID,
		ModelCacheVolume:   vol,
		Roles: &DeploymentRoles{
			Worker: &RoleConfig{
				Replicas:           1,
				TensorParallelSize: 2,
				DataParallelSize:   2,
				ExpertParallelSize: 4,
				DPAttention:        true,
				WideEPBackend:      "deepep",
				WideEPNumSlots:     16,
			},
		},
	}, "gpuvortex-run-")
	if err != nil {
		t.Fatalf("RenderDynamoGraph wide-ep: %v", err)
	}

	// Patching replicas/env/tuning preserves hf-modules-scratch, model-cache, HF_*, DYN_*, and Secret valueFrom.
	res, _, _, err := applyRuntimeConfigPatch(rendered.Manifest, EngineVLLM, RuntimeConfigPatchRequest{
		Components: map[string]ComponentRuntimePatch{
			"worker": {
				Replicas:    intPtr(2),
				MaxModelLen: intPtr(16384),
				Env:         map[string]string{"VLLM_LOGGING_LEVEL": "INFO"},
			},
		},
	})
	if err != nil {
		t.Fatalf("applyRuntimeConfigPatch: %v", err)
	}
	for _, want := range []string{
		`"name": "hf-modules-scratch"`,
		`"emptyDir": {}`,
		`"mountPath": "/tmp/hf-modules"`,
		`"name": "model-cache"`,
		`"mountPath": "/cache/models"`,
		`"HF_HOME"`,
		`"HF_HUB_CACHE"`,
		`"HF_HUB_OFFLINE"`,
		`"TRANSFORMERS_OFFLINE"`,
		`"HF_MODULES_CACHE"`,
		`"DYN_EXPERT_PARALLEL_SIZE"`,
		`"gpuvortex-hf-token"`,
		`"VLLM_LOGGING_LEVEL"`,
	} {
		if !strings.Contains(res.AfterManifest, want) {
			t.Fatalf("patched manifest missing %s:\n%s", want, res.AfterManifest)
		}
	}

	// Reject unsetting read-only model-cache HF_* env keys or clearing HF_MODULES_CACHE.
	for _, key := range []string{"HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_MODULES_CACHE"} {
		_, _, _, err := applyRuntimeConfigPatch(rendered.Manifest, EngineVLLM, RuntimeConfigPatchRequest{
			Components: map[string]ComponentRuntimePatch{
				"worker": {UnsetEnv: []string{key}},
			},
		})
		assertAPIError(t, err, http.StatusUnprocessableEntity, "protected_env_immutable")
	}
	_, _, _, err = applyRuntimeConfigPatch(rendered.Manifest, EngineVLLM, RuntimeConfigPatchRequest{
		Components: map[string]ComponentRuntimePatch{
			"worker": {Env: map[string]string{"HF_MODULES_CACHE": ""}},
		},
	})
	assertAPIError(t, err, http.StatusUnprocessableEntity, "protected_env_immutable")
}

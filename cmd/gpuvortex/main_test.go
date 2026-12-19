// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func TestRunMCPStdioCleanStdout(t *testing.T) {
	input := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"ping"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"server_info","arguments":{}}}`,
	}, "\n") + "\n"

	var outBuf, errBuf bytes.Buffer
	err := runMCPStdio(context.Background(), []string{"--store-mode=memory", "--k8s-mode=stub", "--mcp-profiles=core,storage"}, strings.NewReader(input), &outBuf, &errBuf)
	if err != nil {
		t.Fatalf("runMCPStdio: %v (stderr=%s)", err, errBuf.String())
	}

	var lines []string
	scanner := bufio.NewScanner(&outBuf)
	for scanner.Scan() {
		line := scanner.Text()
		if !json.Valid([]byte(line)) {
			t.Fatalf("stdout emitted non-JSON line: %q", line)
		}
		lines = append(lines, line)
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan stdout: %v", err)
	}
	if len(lines) != 4 {
		t.Fatalf("expected 4 JSON-RPC responses on stdout, got %d:\n%s", len(lines), strings.Join(lines, "\n"))
	}
	var infoResp struct {
		Result struct {
			IsError bool `json:"isError"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"result"`
	}
	if err := json.Unmarshal([]byte(lines[3]), &infoResp); err != nil {
		t.Fatalf("unmarshal server_info response: %v (%s)", err, lines[3])
	}
	if infoResp.Result.IsError || len(infoResp.Result.Content) != 1 {
		t.Fatalf("unexpected server_info result: %+v", infoResp.Result)
	}
	var payload struct {
		Product  string   `json:"product"`
		Version  string   `json:"version"`
		Commit   string   `json:"commit"`
		Profiles []string `json:"profiles"`
	}
	if err := json.Unmarshal([]byte(infoResp.Result.Content[0].Text), &payload); err != nil {
		t.Fatalf("unmarshal server_info payload: %v (%s)", err, infoResp.Result.Content[0].Text)
	}
	if payload.Product != "gpuvortex" || len(payload.Profiles) != 2 || payload.Profiles[0] != "core" || payload.Profiles[1] != "storage" {
		t.Fatalf("unexpected server_info payload: %+v", payload)
	}
}

func TestRunMCPStdioFullAgentChain(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "mcp-stdio.db")
	st, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore: %v", err)
	}
	if err := st.SaveCluster(ctx, store.ClusterRecord{
		ID:             "cls-stdio",
		Name:           "stdio-h100",
		Ready:          true,
		K8sVersion:     "v1.31.0-stub",
		InventoryLevel: k8s.InventoryVerified,
		GPUs:           []k8s.GPUGroup{{Vendor: "nvidia", ResourceName: "nvidia.com/gpu", NodeCount: 2, TotalGPUs: 8, AllocatableGPUs: 8}},
		CreatedAt:      time.Now().UTC(),
	}); err != nil {
		t.Fatalf("seed cluster: %v", err)
	}
	_ = st.Close()

	runChain := func(args []string, reqs []string) []map[string]any {
		t.Helper()
		var outBuf, errBuf bytes.Buffer
		err := runMCPStdio(ctx, args, strings.NewReader(strings.Join(reqs, "\n")+"\n"), &outBuf, &errBuf)
		if err != nil {
			t.Fatalf("runMCPStdio: %v (stderr=%s)", err, errBuf.String())
		}
		var out []map[string]any
		scanner := bufio.NewScanner(&outBuf)
		scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		for scanner.Scan() {
			line := scanner.Text()
			if !json.Valid([]byte(line)) {
				t.Fatalf("stdout emitted non-JSON line: %q", line)
			}
			var rpc struct {
				Result struct {
					IsError bool `json:"isError"`
					Content []struct {
						Text string `json:"text"`
					} `json:"content"`
				} `json:"result"`
			}
			if err := json.Unmarshal([]byte(line), &rpc); err != nil {
				t.Fatalf("unmarshal stdio line: %v", err)
			}
			var payload map[string]any
			if len(rpc.Result.Content) > 0 {
				_ = json.Unmarshal([]byte(rpc.Result.Content[0].Text), &payload)
				payload["_isError"] = rpc.Result.IsError
			}
			out = append(out, payload)
		}
		if err := scanner.Err(); err != nil {
			t.Fatalf("scan stdout: %v", err)
		}
		return out
	}

	baseArgs := []string{"--store-mode=sqlite", "--sqlite-path=" + dbPath, "--k8s-mode=stub", "--mcp-profiles=core,storage", "--mcp-storage-path-prefixes=/mnt/models"}

	// Batch 1: cluster_list -> placement_probe -> deployment_plan -> plan_required -> bad local-disk -> valid storage volume.
	batch1 := runChain(baseArgs, []string{
		`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"cluster_list","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"placement_probe","arguments":{"cluster_id":"cls-stdio","replicas":2,"tensor_parallel_size":2}}}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"deployment_create","arguments":{"name":"stdio-pd","cluster_id":"cls-stdio","model":"Qwen/Qwen3-8B","preset":"dynamo-disagg"}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"deployment_plan","arguments":{"name":"stdio-pd","cluster_id":"cls-stdio","model":"Qwen/Qwen3-8B","preset":"dynamo-disagg","roles":{"prefill":{"replicas":1,"tensor_parallel_size":2},"decode":{"replicas":1,"tensor_parallel_size":2}}}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"storage_volume_create","arguments":{"cluster_id":"cls-stdio","name":"bad-disk","kind":"local-disk","path":"/tmp/nope"}}}`,
		`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"storage_volume_create","arguments":{"cluster_id":"cls-stdio","name":"ok-disk","kind":"local-disk","path":"/mnt/models/stdio"}}}`,
	})
	if len(batch1) != 6 {
		t.Fatalf("expected 6 responses in batch1, got %d", len(batch1))
	}
	if batch1[0]["count"] != float64(1) || batch1[1]["fits_now"] != true {
		t.Fatalf("unexpected cluster_list/placement_probe: %+v %+v", batch1[0], batch1[1])
	}
	if batch1[2]["_isError"] != true || batch1[2]["code"] != "plan_required" {
		t.Fatalf("expected plan_required, got: %+v", batch1[2])
	}
	planID := batch1[3]["plan_id"].(string)
	planDigest := batch1[3]["plan_digest"].(string)
	if batch1[4]["_isError"] != true || batch1[4]["code"] != "storage_path_not_allowed" {
		t.Fatalf("expected storage_path_not_allowed, got: %+v", batch1[4])
	}
	volID := batch1[5]["id"].(string)

	// Batch 2: create with frozen plan -> duplicate -> get (trimmed & full) -> diagnose -> logs -> patch (dry_run/apply/protected) -> model_cache create/scan/delete -> deployment_delete.
	createArgs, _ := json.Marshal(map[string]any{"cluster_id": "cls-stdio", "plan_id": planID, "expected_digest": planDigest})
	staleArgs, _ := json.Marshal(map[string]any{"cluster_id": "cls-stdio", "plan_id": planID, "expected_digest": "sha256:stale"})
	batch2 := runChain(baseArgs, []string{
		`{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"deployment_create","arguments":` + string(staleArgs) + `}}`,
		`{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"deployment_create","arguments":` + string(createArgs) + `}}`,
		`{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"deployment_create","arguments":{"name":"stdio-pd","cluster_id":"cls-stdio","model":"Qwen/Qwen3-8B","preset":"dynamo-agg"}}}`,
		`{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"model_cache_create","arguments":{"cluster_id":"cls-stdio","volume_id":"` + volID + `","repo_id":"Qwen/Qwen3-8B","revision":"main"}}}`,
		`{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"storage_volume_scan","arguments":{"volume_id":"` + volID + `"}}}`,
	})
	if len(batch2) != 5 {
		t.Fatalf("expected 5 responses in batch2, got %d", len(batch2))
	}
	if batch2[0]["_isError"] != true || batch2[0]["code"] != "plan_stale" {
		t.Fatalf("expected plan_stale, got: %+v", batch2[0])
	}
	depID := batch2[1]["id"].(string)
	if batch2[2]["_isError"] != true || batch2[2]["code"] != "duplicate_deployment_name" {
		t.Fatalf("expected duplicate_deployment_name, got: %+v", batch2[2])
	}
	mcID := batch2[3]["id"].(string)

	batch3 := runChain(baseArgs, []string{
		`{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"deployment_get","arguments":{"deployment_id":"` + depID + `"}}}`,
		`{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"deployment_get","arguments":{"deployment_id":"` + depID + `","include":["configuration","pods","events"]}}}`,
		`{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"deployment_diagnose","arguments":{"deployment_id":"` + depID + `"}}}`,
		`{"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"deployment_logs","arguments":{"deployment_id":"` + depID + `"}}}`,
		`{"jsonrpc":"2.0","id":24,"method":"tools/call","params":{"name":"deployment_runtime_config_patch","arguments":{"deployment_id":"` + depID + `","components":{"decode":{"env":{"VLLM_LOGGING_LEVEL":"INFO"}}}}}}`,
		`{"jsonrpc":"2.0","id":25,"method":"tools/call","params":{"name":"deployment_runtime_config_patch","arguments":{"deployment_id":"` + depID + `","dry_run":false,"components":{"decode":{"env":{"VLLM_LOGGING_LEVEL":"INFO"}}}}}}`,
		`{"jsonrpc":"2.0","id":26,"method":"tools/call","params":{"name":"deployment_runtime_config_patch","arguments":{"deployment_id":"` + depID + `","components":{"decode":{"unset_env":["HF_TOKEN"]}}}}}`,
		`{"jsonrpc":"2.0","id":27,"method":"tools/call","params":{"name":"model_cache_delete","arguments":{"model_cache_id":"` + mcID + `"}}}`,
		`{"jsonrpc":"2.0","id":28,"method":"tools/call","params":{"name":"deployment_delete","arguments":{"deployment_id":"` + depID + `"}}}`,
	})
	if len(batch3) != 9 {
		t.Fatalf("expected 9 responses in batch3, got %d", len(batch3))
	}
	if _, hasManifest := batch3[0]["manifest"]; hasManifest {
		t.Fatal("trimmed deployment_get over stdio must omit manifest")
	}
	if _, hasManifest := batch3[1]["manifest"]; !hasManifest {
		t.Fatal("expanded deployment_get over stdio must include manifest")
	}
	if batch3[2]["untrustedText"] != true || batch3[3]["untrustedText"] != true {
		t.Fatalf("diagnose/logs must mark untrustedText=true: %+v %+v", batch3[2], batch3[3])
	}
	if batch3[4]["dry_run"] != true || batch3[4]["applied"] != false || batch3[5]["applied"] != true {
		t.Fatalf("patch dry_run/apply mismatch: %+v %+v", batch3[4], batch3[5])
	}
	if batch3[6]["_isError"] != true || batch3[6]["code"] != "protected_env_immutable" {
		t.Fatalf("expected protected_env_immutable, got: %+v", batch3[6])
	}
	if batch3[7]["deleted"] != true || batch3[8]["status"] != "deleted" {
		t.Fatalf("unexpected delete responses: %+v %+v", batch3[7], batch3[8])
	}

	// Verify scope_required over stdio when storage profile is omitted.
	coreOnly := runChain([]string{"--store-mode=sqlite", "--sqlite-path=" + dbPath, "--k8s-mode=stub", "--mcp-profiles=core"}, []string{
		`{"jsonrpc":"2.0","id":30,"method":"tools/call","params":{"name":"storage_volume_list","arguments":{}}}`,
	})
	if len(coreOnly) != 1 || coreOnly[0]["_isError"] != true || coreOnly[0]["code"] != "scope_required" {
		t.Fatalf("expected scope_required over stdio core-only, got: %+v", coreOnly)
	}
}

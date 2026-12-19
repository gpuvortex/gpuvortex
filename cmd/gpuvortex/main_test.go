// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"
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

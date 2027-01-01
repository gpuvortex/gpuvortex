// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func newTestServer(profiles ...string) *Server {
	return NewServer(Options{
		Profiles: profiles,
		BuildInfo: BuildInfo{
			Version: "0.3.0-test",
			Commit:  "abc1234",
		},
	})
}

func TestInitializePingListAndServerInfo(t *testing.T) {
	ctx := context.Background()
	srv := newTestServer("core")

	// Supported protocol version is echoed.
	initResp := srv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`1`),
		Method:  "initialize",
		Params:  json.RawMessage(`{"protocolVersion":"2025-06-18","clientInfo":{"name":"cli","version":"1.0"}}`),
	})
	if initResp == nil || initResp.Error != nil {
		t.Fatalf("unexpected initialize response: %+v", initResp)
	}
	initRes := initResp.Result.(InitializeResult)
	if initRes.ProtocolVersion != "2025-06-18" || initRes.ServerInfo.Name != "gpuvortex" || initRes.ServerInfo.Version != "0.3.0-test" {
		t.Fatalf("unexpected initialize result: %+v", initRes)
	}

	// Unsupported protocol version falls back to DefaultProtocolVersion.
	fallbackResp := srv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`2`),
		Method:  "initialize",
		Params:  json.RawMessage(`{"protocolVersion":"1999-01-01"}`),
	})
	if fallbackResp.Result.(InitializeResult).ProtocolVersion != DefaultProtocolVersion {
		t.Fatalf("expected fallback version %q, got %+v", DefaultProtocolVersion, fallbackResp.Result)
	}

	// Notification produces no response.
	if notifResp := srv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		Method:  "notifications/initialized",
	}); notifResp != nil {
		t.Fatalf("expected nil response for notification, got %+v", notifResp)
	}

	// Ping succeeds.
	pingResp := srv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`"p1"`),
		Method:  "ping",
	})
	if pingResp == nil || pingResp.Error != nil || string(pingResp.ID) != `"p1"` {
		t.Fatalf("unexpected ping response: %+v", pingResp)
	}

	// tools/list includes server_info with all four boolean annotation hints serialized explicitly.
	listResp := srv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`3`),
		Method:  "tools/list",
	})
	rawList, err := json.Marshal(listResp.Result)
	if err != nil {
		t.Fatalf("marshal tools/list: %v", err)
	}
	listStr := string(rawList)
	for _, want := range []string{
		`"name":"server_info"`,
		`"readOnlyHint":true`,
		`"destructiveHint":false`,
		`"idempotentHint":true`,
		`"openWorldHint":false`,
	} {
		if !strings.Contains(listStr, want) {
			t.Fatalf("expected %s in tools/list output: %s", want, listStr)
		}
	}

	// tools/call server_info returns build info and enabled profiles.
	callResp := srv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`4`),
		Method:  "tools/call",
		Params:  json.RawMessage(`{"name":"server_info","arguments":{}}`),
	})
	if callResp == nil || callResp.Error != nil {
		t.Fatalf("unexpected server_info call response: %+v", callResp)
	}
	res := callResp.Result.(CallToolResult)
	if res.IsError || len(res.Content) != 1 {
		t.Fatalf("unexpected CallToolResult: %+v", res)
	}
	var payload map[string]any
	if err := json.Unmarshal([]byte(res.Content[0].Text), &payload); err != nil {
		t.Fatalf("unmarshal server_info text: %v", err)
	}
	if payload["product"] != "gpuvortex" || payload["version"] != "0.3.0-test" || payload["commit"] != "abc1234" {
		t.Fatalf("unexpected server_info payload: %+v", payload)
	}
	if defaultSrv := NewServer(Options{}); defaultSrv.buildInfo.Version != "0.3.0" {
		t.Fatalf("expected default MCP version 0.3.0, got %q", defaultSrv.buildInfo.Version)
	}
}

func TestSafetyGuardrailsAndOutputRedaction(t *testing.T) {
	secrets := []string{
		`{"token":"hf_1234567890abcdef"}`,
		`{"nested":{"arr":["ok","sk-1234567890abcdefghij"]}}`,
		`{"header":"Bearer abcdef1234567890"}`,
		`{"apiToken":"gv-tok-0123456789abcdef.SecretPayload1234567890abcdef"}`,
		`{"key":"-----BEGIN PRIVATE KEY-----\nabc"}`,
		`{"password":"my-plain-password"}`,
		`{"env":{"HF_TOKEN":"shortval"}}`,
	}
	for _, raw := range secrets {
		err := ValidateArgumentsNoSecrets(json.RawMessage(raw))
		if err == nil {
			t.Errorf("expected secret_in_argument for %s", raw)
			continue
		}
		var se *SafetyError
		if !errors.As(err, &se) || se.Code != ErrCodeSecretInArgument {
			t.Errorf("expected SafetyError(%s) for %s, got %v", ErrCodeSecretInArgument, raw, err)
		}
		if strings.Contains(err.Error(), "SecretPayload") || strings.Contains(err.Error(), "my-plain-password") || strings.Contains(err.Error(), "hf_1234567890abcdef") {
			t.Errorf("error message leaked secret value: %v", err)
		}
	}

	safe := []string{
		``,
		`null`,
		`{"hfTokenSecretName":"hf-secret"}`,
		`{"token":"[REDACTED]"}`,
		`{"prefix":"gv-tok-0123456789abcdef"}`,
		`{"model":"Qwen/Qwen3-8B","replicas":2}`,
	}
	for _, raw := range safe {
		if err := ValidateArgumentsNoSecrets(json.RawMessage(raw)); err != nil {
			t.Errorf("expected safe arguments %s to pass, got %v", raw, err)
		}
	}

	wrapped := WrapUntrustedText("pod-logs", "failed hf_AbCdEf1234567890xyz token=gv-tok-abc.SecretValue1234567890")
	if wrapped["untrustedText"] != true || wrapped["source"] != "pod-logs" {
		t.Fatalf("unexpected wrapped metadata: %+v", wrapped)
	}
	content := wrapped["content"].(string)
	if strings.Contains(content, "hf_AbCdEf1234567890xyz") || strings.Contains(content, "SecretValue1234567890") {
		t.Fatalf("WrapUntrustedText leaked secret: %q", content)
	}

	// Server enforces secret_in_argument and sanitizes handler output as defense in depth.
	srv := newTestServer("core")
	if err := srv.Registry().Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "leaky_tool",
			Description: "test tool",
		},
		Handler: func(_ context.Context, _ json.RawMessage) (CallToolResult, error) {
			return CallToolResult{
				Content: []TextContent{{Type: "text", Text: "leaked hf_AbCdEf1234567890xyz"}},
			}, nil
		},
	}); err != nil {
		t.Fatalf("register leaky_tool: %v", err)
	}

	blocked := srv.HandleRequest(context.Background(), Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`1`),
		Method:  "tools/call",
		Params:  json.RawMessage(`{"name":"leaky_tool","arguments":{"note":"hf_AbCdEf1234567890xyz"}}`),
	})
	blockedRes := blocked.Result.(CallToolResult)
	if !blockedRes.IsError || !strings.Contains(blockedRes.Content[0].Text, ErrCodeSecretInArgument) {
		t.Fatalf("expected secret_in_argument tool error, got %+v", blockedRes)
	}

	sanitized := srv.HandleRequest(context.Background(), Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`2`),
		Method:  "tools/call",
		Params:  json.RawMessage(`{"name":"leaky_tool","arguments":{}}`),
	})
	sanitizedRes := sanitized.Result.(CallToolResult)
	if strings.Contains(sanitizedRes.Content[0].Text, "hf_AbCdEf1234567890xyz") {
		t.Fatalf("expected server to redact tool output, got %q", sanitizedRes.Content[0].Text)
	}
}

func TestProfileGating(t *testing.T) {
	ctx := context.Background()
	registerStorageTool := func(s *Server) {
		if err := s.Registry().Register(ToolDefinition{
			Profile: ProfileStorage,
			Spec: ToolSpec{
				Name:        "storage_list_test",
				Description: "storage profile tool",
			},
			Handler: func(_ context.Context, _ json.RawMessage) (CallToolResult, error) {
				return ToolResultJSON(map[string]bool{"ok": true}), nil
			},
		}); err != nil {
			t.Fatalf("register storage tool: %v", err)
		}
	}

	coreOnly := newTestServer("core")
	registerStorageTool(coreOnly)

	listCore := coreOnly.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`1`),
		Method:  "tools/list",
	}).Result.(ListToolsResult)
	for _, spec := range listCore.Tools {
		if spec.Name == "storage_list_test" {
			t.Fatal("disabled profile tool must not appear in tools/list")
		}
	}

	denied := coreOnly.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`2`),
		Method:  "tools/call",
		Params:  json.RawMessage(`{"name":"storage_list_test","arguments":{}}`),
	}).Result.(CallToolResult)
	if !denied.IsError || !strings.Contains(denied.Content[0].Text, ErrCodeScopeRequired) {
		t.Fatalf("expected scope_required tool error, got %+v", denied)
	}

	withStorage := newTestServer("core", "storage")
	registerStorageTool(withStorage)
	listStorage := withStorage.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`3`),
		Method:  "tools/list",
	}).Result.(ListToolsResult)
	found := false
	for _, spec := range listStorage.Tools {
		if spec.Name == "storage_list_test" {
			found = true
		}
	}
	if !found {
		t.Fatal("expected enabled storage tool in tools/list")
	}

	allowed := withStorage.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`4`),
		Method:  "tools/call",
		Params:  json.RawMessage(`{"name":"storage_list_test","arguments":{}}`),
	}).Result.(CallToolResult)
	if allowed.IsError || !strings.Contains(allowed.Content[0].Text, `"ok":true`) {
		t.Fatalf("expected storage tool to succeed, got %+v", allowed)
	}
}

func TestHTTPHandler(t *testing.T) {
	srv := newTestServer("core")
	h := srv.HTTPHandler()

	// GET and DELETE return 405 Method Not Allowed.
	for _, method := range []string{http.MethodGet, http.MethodDelete} {
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, httptest.NewRequest(method, "/api/mcp", nil))
		if rr.Code != http.StatusMethodNotAllowed || rr.Header().Get("Allow") != http.MethodPost {
			t.Fatalf("%s: expected 405 with Allow: POST, got %d allow=%q", method, rr.Code, rr.Header().Get("Allow"))
		}
	}

	// Notification returns 204 No Content.
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/api/mcp", strings.NewReader(`{"jsonrpc":"2.0","method":"notifications/initialized"}`)))
	if rr.Code != http.StatusNoContent {
		t.Fatalf("expected 204 for notification, got %d", rr.Code)
	}

	// Invalid JSON returns 400 parse error.
	rr = httptest.NewRecorder()
	h.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/api/mcp", strings.NewReader(`{bad`)))
	if rr.Code != http.StatusBadRequest || !strings.Contains(rr.Body.String(), "-32700") {
		t.Fatalf("expected 400 -32700 for malformed JSON, got %d %s", rr.Code, rr.Body.String())
	}

	// Body > 1 MiB returns 413.
	oversized := strings.Repeat("a", maxMCPBodyBytes+64)
	rr = httptest.NewRecorder()
	h.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/api/mcp", strings.NewReader(oversized)))
	if rr.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 for oversized body, got %d", rr.Code)
	}

	// Valid POST call returns 200.
	rr = httptest.NewRecorder()
	h.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/api/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"server_info"}}`)))
	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200 server_info result, got %d %s", rr.Code, rr.Body.String())
	}
	var httpResp struct {
		Result CallToolResult `json:"result"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &httpResp); err != nil {
		t.Fatalf("unmarshal http server_info response: %v", err)
	}
	if httpResp.Result.IsError || len(httpResp.Result.Content) != 1 {
		t.Fatalf("unexpected http server_info result: %+v", httpResp.Result)
	}
	var info map[string]any
	if err := json.Unmarshal([]byte(httpResp.Result.Content[0].Text), &info); err != nil {
		t.Fatalf("unmarshal server_info payload: %v", err)
	}
	if info["product"] != "gpuvortex" || info["version"] != "0.3.0-test" || info["commit"] != "abc1234" {
		t.Fatalf("unexpected server_info payload: %+v", info)
	}
}

func TestServeStdioPipeRoundTrip(t *testing.T) {
	srv := newTestServer("core")
	_ = srv.Registry().Register(ToolDefinition{
		Profile: ProfileStorage,
		Spec:    ToolSpec{Name: "storage_only", Description: "gated"},
		Handler: func(_ context.Context, _ json.RawMessage) (CallToolResult, error) {
			return ToolResultJSON(map[string]string{"status": "ok"}), nil
		},
	})

	inR, inW := io.Pipe()
	outR, outW := io.Pipe()

	errCh := make(chan error, 1)
	go func() {
		err := srv.ServeStdio(context.Background(), inR, outW)
		_ = outW.Close()
		errCh <- err
	}()

	requests := []string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"ping"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"server_info","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"server_info","arguments":{"token":"hf_1234567890abcdef"}}}`,
		`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"storage_only","arguments":{}}}`,
	}

	go func() {
		for _, line := range requests {
			_, _ = io.WriteString(inW, line+"\n")
		}
		_ = inW.Close()
	}()

	var lines []string
	scanner := bufio.NewScanner(outR)
	for scanner.Scan() {
		lines = append(lines, scanner.Text())
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("read stdio output: %v", err)
	}
	if err := <-errCh; err != nil {
		t.Fatalf("ServeStdio returned error: %v", err)
	}

	// Notification emits no line, so 7 inputs yield 6 JSON-RPC responses.
	if len(lines) != 6 {
		t.Fatalf("expected 6 responses, got %d:\n%s", len(lines), strings.Join(lines, "\n"))
	}
	if !strings.Contains(lines[0], `"protocolVersion":"2025-03-26"`) {
		t.Fatalf("unexpected initialize line: %s", lines[0])
	}
	if !bytes.Contains([]byte(lines[2]), []byte(`"server_info"`)) || bytes.Contains([]byte(lines[2]), []byte(`"storage_only"`)) {
		t.Fatalf("unexpected tools/list line: %s", lines[2])
	}
	var stdioInfoResp struct {
		Result CallToolResult `json:"result"`
	}
	if err := json.Unmarshal([]byte(lines[3]), &stdioInfoResp); err != nil {
		t.Fatalf("unmarshal stdio server_info line: %v (%s)", err, lines[3])
	}
	if stdioInfoResp.Result.IsError || len(stdioInfoResp.Result.Content) != 1 {
		t.Fatalf("unexpected stdio server_info result: %+v", stdioInfoResp.Result)
	}
	var stdioInfo map[string]any
	if err := json.Unmarshal([]byte(stdioInfoResp.Result.Content[0].Text), &stdioInfo); err != nil {
		t.Fatalf("unmarshal stdio server_info payload: %v", err)
	}
	if stdioInfo["product"] != "gpuvortex" || stdioInfo["version"] != "0.3.0-test" || stdioInfo["commit"] != "abc1234" {
		t.Fatalf("unexpected server_info line payload: %+v", stdioInfo)
	}
	if !strings.Contains(lines[4], ErrCodeSecretInArgument) {
		t.Fatalf("expected secret_in_argument line, got: %s", lines[4])
	}
	if !strings.Contains(lines[5], ErrCodeScopeRequired) {
		t.Fatalf("expected scope_required line, got: %s", lines[5])
	}
}

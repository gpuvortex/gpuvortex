// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package estimate

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func TestNewProviderFromConfigSelection(t *testing.T) {
	if _, ok := NewProviderFromConfig(config.Config{}).(*StubProvider); !ok {
		t.Fatal("expected empty mode to select StubProvider")
	}
	if _, ok := NewProviderFromConfig(config.Config{AISimulateMode: config.AISimulateModeStub}).(*StubProvider); !ok {
		t.Fatal("expected stub mode to select StubProvider")
	}
	if _, ok := NewProviderFromConfig(config.Config{AISimulateMode: config.AISimulateModeHTTP}).(*UnavailableProvider); !ok {
		t.Fatal("expected http mode without URL to select UnavailableProvider")
	}
	if _, ok := NewProviderFromConfig(config.Config{
		AISimulateMode:  config.AISimulateModeHTTP,
		AISimulateURL:   "http://127.0.0.1:8090",
		AISimulateToken: "tok",
	}).(*HTTPProvider); !ok {
		t.Fatal("expected http mode with URL to select HTTPProvider")
	}
	if _, ok := NewProviderFromConfig(config.Config{AISimulateMode: config.AISimulateModeSubprocess}).(*UnavailableProvider); !ok {
		t.Fatal("expected subprocess mode without bin to select UnavailableProvider")
	}
	if _, ok := NewProviderFromConfig(config.Config{
		AISimulateMode: config.AISimulateModeSubprocess,
		AISimulateBin:  "/usr/local/bin/aisimulate-bridge",
	}).(*SubprocessProvider); !ok {
		t.Fatal("expected subprocess mode with bin to select SubprocessProvider")
	}
	if _, ok := NewProviderFromConfig(config.Config{AISimulateMode: "bogus"}).(*UnavailableProvider); !ok {
		t.Fatal("expected unsupported mode to select UnavailableProvider")
	}
}

func TestHTTPProviderHappyPathAuthUnavailableOversizeCancelAndRedaction(t *testing.T) {
	const sidecarToken = "sidecar-secret-token-xyz"
	const leakedHF = "hf_1234567890abcdef"
	const leakedURL = "https://admin:topsecret@sim.local/api"

	started := make(chan struct{}, 1)
	release := make(chan struct{})
	var mode string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			if mode == "503" {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"status":"unavailable","error":"aisimulate SDK missing"}`))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","available":true,"provider":"aisimulate-bridge","runtimeProfile":"aisimulate-engine-replay-v1","detail":"ready"}`))
		case "/v1/support":
			if r.Header.Get("Authorization") != "Bearer "+sidecarToken {
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"status":"error","error":"missing bearer token"}`))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(SupportResponse{
				Supported:           true,
				Reason:              "ok",
				SupportedEngines:    []string{EngineVLLM},
				SupportedTopologies: []string{PresetAggregated, PresetDisaggregated},
				GPUSku:              "H100-80GB",
				EngineVersion:       "0.8.4",
				RuntimeProfile:      RuntimeProfileEngineReplayV1,
			})
		case "/v1/replay":
			if r.Header.Get("Authorization") != "Bearer "+sidecarToken {
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"status":"error","error":"missing bearer token"}`))
				return
			}
			switch mode {
			case "503":
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"status":"unavailable","error":"sdk not loaded"}`))
				return
			case "200-unavailable":
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"status":"unavailable","error":"native runtime unavailable"}`))
				return
			case "oversize":
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"pad":"` + strings.Repeat("a", httpProviderMaxResponseBytes+64) + `"}`))
				return
			case "leak":
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"error","error":"failed token=%s url=%s raw=%s"}`, leakedHF, leakedURL, sidecarToken)))
				return
			case "block":
				_, _ = io.Copy(io.Discard, r.Body)
				select {
				case started <- struct{}{}:
				default:
				}
				select {
				case <-r.Context().Done():
				case <-release:
				}
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(ReplayResponse{
				RuntimeProfile:         RuntimeProfileEngineReplayV1,
				Model:                  "Qwen/Qwen3-8B",
				GPUSku:                 "H100-80GB",
				Preset:                 PresetAggregated,
				Engine:                 EngineVLLM,
				EngineVersion:          "0.8.4",
				Quantization:           "bf16",
				TotalGPUs:              1,
				TTFTMs:                 33.3,
				TPOTMs:                 9.9,
				ITLMs:                  10.1,
				E2EMs:                  1280.0,
				ThroughputTokensPerSec: 1500.0,
				RequestRateRps:         11.7,
				PrefixCacheReusedRatio: 0.42,
				Warnings:               []string{},
			})
		case "/v1/recommend":
			if r.Header.Get("Authorization") != "Bearer "+sidecarToken {
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"status":"error","error":"missing bearer token"}`))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(RecommendResponse{
				RuntimeProfile: RuntimeProfileEngineReplayV1,
				Model:          "Qwen/Qwen3-8B",
				GPUSku:         "H100-80GB",
				Objective:      ObjectiveFindConfiguration,
				Strategy:       StrategyPareto,
				Candidates: []RecommendationCandidate{
					{
						Rank:   1,
						Preset: PresetAggregated,
						Engine: EngineVLLM,
						Roles:  DeploymentRoles{Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 1}},
						SLAMet: true,
					},
				},
				Warnings: []string{},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()
	defer close(release)

	provider := NewHTTPProvider(srv.URL, sidecarToken)
	ctx := context.Background()

	// Happy path across Health, Support, Replay, Recommend.
	h := provider.Health(ctx)
	if !h.Available || h.Mode != config.AISimulateModeHTTP || h.Provider != "aisimulate-bridge" {
		t.Fatalf("unexpected healthy status: %+v", h)
	}
	sup, err := provider.Support(ctx, SupportRequest{Model: "Qwen/Qwen3-8B"})
	if err != nil || !sup.Supported {
		t.Fatalf("Support failed: resp=%+v err=%v", sup, err)
	}
	rep, err := provider.Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"})
	if err != nil || rep.TTFTMs != 33.3 || rep.PrefixCacheReusedRatio != 0.42 {
		t.Fatalf("Replay failed: resp=%+v err=%v", rep, err)
	}
	rec, err := provider.Recommend(ctx, RecommendRequest{Model: "Qwen/Qwen3-8B"})
	if err != nil || len(rec.Candidates) != 1 {
		t.Fatalf("Recommend failed: resp=%+v err=%v", rec, err)
	}

	// Missing/wrong Bearer token fails with error (never falls back).
	badAuth := NewHTTPProvider(srv.URL, "wrong-token")
	if _, err := badAuth.Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"}); err == nil {
		t.Fatal("expected error for wrong bearer token")
	}

	// 503 unavailability maps to ErrProviderUnavailable and Health available=false.
	mode = "503"
	if h503 := provider.Health(ctx); h503.Available {
		t.Fatalf("expected available=false on 503 health, got %+v", h503)
	}
	if _, err := provider.Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"}); !errors.Is(err, ErrProviderUnavailable) {
		t.Fatalf("expected ErrProviderUnavailable on 503, got %v", err)
	}

	// HTTP 200 with status="unavailable" maps to ErrProviderUnavailable.
	mode = "200-unavailable"
	if _, err := provider.Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"}); !errors.Is(err, ErrProviderUnavailable) {
		t.Fatalf("expected ErrProviderUnavailable on 200 unavailable payload, got %v", err)
	}

	// Oversized (> 4 MiB) response is rejected cleanly.
	mode = "oversize"
	if _, err := provider.Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"}); err == nil || !strings.Contains(err.Error(), "exceeded") {
		t.Fatalf("expected oversize error, got %v", err)
	}

	// Error redaction strips HF token, URL credentials, and configured bearer token.
	mode = "leak"
	_, err = provider.Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"})
	if err == nil {
		t.Fatal("expected error on 500 leak response")
	}
	if strings.Contains(err.Error(), leakedHF) || strings.Contains(err.Error(), "topsecret") || strings.Contains(err.Error(), sidecarToken) || redact.ContainsPlaintextSecret(err.Error()) {
		t.Fatalf("expected redacted HTTPProvider error, got %q", err.Error())
	}

	// Context cancellation propagates cleanly and Service returns 499.
	mode = "block"
	svc := NewService(provider, store.NewMemoryStore(), ServiceOptions{
		Mode:           config.AISimulateModeHTTP,
		MaxConcurrency: 1,
		Timeout:        5 * time.Second,
	})
	cancelCtx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, callErr := svc.Replay(cancelCtx, ReplayRequest{Model: "Qwen/Qwen3-8B"})
		errCh <- callErr
	}()
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for blocking HTTP request")
	}
	cancel()
	callErr := <-errCh
	var apiErr *APIError
	if !errors.As(callErr, &apiErr) || apiErr.Status != 499 {
		t.Fatalf("expected 499 cancel error, got %v", callErr)
	}

	// Deadline exceeded propagates cleanly and Service returns 504.
	deadlineSvc := NewService(provider, store.NewMemoryStore(), ServiceOptions{
		Mode:           config.AISimulateModeHTTP,
		MaxConcurrency: 1,
		Timeout:        50 * time.Millisecond,
	})
	_, deadlineErr := deadlineSvc.Replay(context.Background(), ReplayRequest{Model: "Qwen/Qwen3-8B"})
	if !errors.As(deadlineErr, &apiErr) || apiErr.Status != http.StatusGatewayTimeout {
		t.Fatalf("expected 504 deadline error, got %v", deadlineErr)
	}

	// Connection failure maps to ErrProviderUnavailable.
	closedSrv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	closedURL := closedSrv.URL
	closedSrv.Close()
	if _, err := NewHTTPProvider(closedURL, "").Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"}); !errors.Is(err, ErrProviderUnavailable) {
		t.Fatalf("expected ErrProviderUnavailable on closed server, got %v", err)
	}
}

func writeExecScript(t *testing.T, dir, name, body string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(body), 0o755); err != nil {
		t.Fatalf("write script %s: %v", name, err)
	}
	return p
}

func writePythonWrapper(t *testing.T, dir, name, pyBody string) string {
	t.Helper()
	pythonBin, err := exec.LookPath("python3")
	if err != nil {
		t.Fatalf("python3 not found in PATH: %v", err)
	}
	pyPath := filepath.Join(dir, name+".py")
	if err := os.WriteFile(pyPath, []byte(pyBody), 0o644); err != nil {
		t.Fatalf("write python script %s: %v", name, err)
	}
	return writeExecScript(t, dir, name+".sh", fmt.Sprintf("#!/bin/sh\nexec %q %q \"$@\"\n", pythonBin, pyPath))
}

func waitForPIDGone(pid int, timeout time.Duration) bool {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		err := syscall.Kill(pid, 0)
		if errors.Is(err, syscall.ESRCH) {
			return true
		}
		time.Sleep(15 * time.Millisecond)
	}
	return errors.Is(syscall.Kill(pid, 0), syscall.ESRCH)
}

func TestSubprocessProviderRoundTripCapsMissingBinaryAndProcessGroupKill(t *testing.T) {
	dir := t.TempDir()
	ctx := context.Background()

	// 1. Missing binary returns available=false on Health and ErrProviderUnavailable on Replay.
	missing := NewSubprocessProvider(filepath.Join(dir, "does-not-exist"))
	if h := missing.Health(ctx); h.Available {
		t.Fatalf("expected available=false for missing binary, got %+v", h)
	}
	if _, err := missing.Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"}); !errors.Is(err, ErrProviderUnavailable) {
		t.Fatalf("expected ErrProviderUnavailable for missing binary, got %v", err)
	}

	// 2. Round-trip happy path + sdk_unavailable envelope via fake script.
	happyScript := writePythonWrapper(t, dir, "fake_bridge", `import json, sys
req = json.loads(sys.stdin.read())
action = req.get("action")
if action == "health":
    out = {"ok": True, "data": {"status": "ok", "available": True, "provider": "fake-stdio", "runtimeProfile": "aisimulate-engine-replay-v1", "detail": "ok"}, "error": "", "code": ""}
elif action == "support":
    out = {"ok": True, "data": {"supported": True, "supportedEngines": ["vllm"], "supportedTopologies": ["dynamo-agg"], "gpuSku": "H100-80GB", "engineVersion": "0.8.4", "runtimeProfile": "aisimulate-engine-replay-v1"}, "error": "", "code": ""}
elif action == "replay":
    model = req.get("payload", {}).get("model", "")
    if model == "sdk-missing":
        out = {"ok": False, "data": None, "error": "aisimulate SDK missing", "code": "sdk_unavailable"}
    else:
        out = {"ok": True, "data": {"runtimeProfile": "aisimulate-engine-replay-v1", "model": model, "gpuSku": "H100-80GB", "preset": "dynamo-agg", "engine": "vllm", "engineVersion": "0.8.4", "quantization": "bf16", "totalGpus": 2, "ttftMs": 22.5, "tpotMs": 8.0, "itlMs": 8.3, "e2eMs": 1040.0, "throughputTokensPerSec": 1900.0, "requestRateRps": 14.8, "prefixCacheReusedRatio": 0.5, "warnings": []}, "error": "", "code": ""}
elif action == "recommend":
    out = {"ok": True, "data": {"runtimeProfile": "aisimulate-engine-replay-v1", "model": "Qwen/Qwen3-8B", "gpuSku": "H100-80GB", "objective": "find_configuration", "strategy": "pareto", "candidates": [{"rank": 1, "preset": "dynamo-agg", "engine": "vllm", "roles": {"worker": {"replicas": 1, "tensorParallelSize": 1}}, "slaMet": True}], "warnings": []}, "error": "", "code": ""}
else:
    out = {"ok": False, "data": None, "error": "bad action", "code": "invalid_action"}
sys.stdout.write(json.dumps(out) + "\n")
`)
	sub := NewSubprocessProvider(happyScript)
	healthCtx, healthCancel := context.WithTimeout(ctx, 15*time.Second)
	defer healthCancel()
	if h := sub.Health(healthCtx); !h.Available || h.Provider != "fake-stdio" {
		t.Fatalf("unexpected subprocess health: %+v", h)
	}
	if sup, err := sub.Support(ctx, SupportRequest{Model: "Qwen/Qwen3-8B"}); err != nil || !sup.Supported {
		t.Fatalf("subprocess Support failed: resp=%+v err=%v", sup, err)
	}
	if rep, err := sub.Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"}); err != nil || rep.TTFTMs != 22.5 || rep.PrefixCacheReusedRatio != 0.5 {
		t.Fatalf("subprocess Replay failed: resp=%+v err=%v", rep, err)
	}
	if rec, err := sub.Recommend(ctx, RecommendRequest{Model: "Qwen/Qwen3-8B"}); err != nil || len(rec.Candidates) != 1 {
		t.Fatalf("subprocess Recommend failed: resp=%+v err=%v", rec, err)
	}
	if _, err := sub.Replay(ctx, ReplayRequest{Model: "sdk-missing"}); !errors.Is(err, ErrProviderUnavailable) {
		t.Fatalf("expected ErrProviderUnavailable for sdk_unavailable envelope, got %v", err)
	}

	// 3. Oversized stdin (> 1 MiB) rejected before spawning subprocess.
	if _, err := sub.Replay(ctx, ReplayRequest{Model: strings.Repeat("m", subprocessMaxStdinBytes+64)}); err == nil || !strings.Contains(err.Error(), "stdin") {
		t.Fatalf("expected stdin size cap error, got %v", err)
	}

	// 4. Oversized stdout (> 4 MiB) kills child and returns error cleanly.
	bigOutScript := writePythonWrapper(t, dir, "big_stdout", `import sys
sys.stdin.read()
sys.stdout.write("A" * (4 * 1024 * 1024 + 4096))
sys.stdout.flush()
`)
	if _, err := NewSubprocessProvider(bigOutScript).Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"}); err == nil || !strings.Contains(err.Error(), "stdout exceeded") {
		t.Fatalf("expected stdout cap error, got %v", err)
	}

	// 5. Oversized stderr (> 64 KiB) drains without deadlock and redacts secrets.
	bigErrScript := writePythonWrapper(t, dir, "big_stderr", `import sys
sys.stdin.read()
sys.stderr.write("token=hf_1234567890abcdef " + ("E" * (70 * 1024)))
sys.stderr.flush()
sys.exit(1)
`)
	_, err := NewSubprocessProvider(bigErrScript).Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"})
	if err == nil {
		t.Fatal("expected error from failing big_stderr script")
	}
	if strings.Contains(err.Error(), "hf_1234567890abcdef") || redact.ContainsPlaintextSecret(err.Error()) {
		t.Fatalf("expected redacted stderr error, got %q", err.Error())
	}

	// 6. Polite SIGTERM teardown on cancel.
	markerFile := filepath.Join(dir, "sigterm.marker")
	termScript := writeExecScript(t, dir, "trap_term.sh", fmt.Sprintf(`#!/bin/sh
trap 'touch %q; exit 0' TERM
echo ready > %q
while true; do sleep 0.05; done
`, markerFile, filepath.Join(dir, "term.ready")))
	termReady := filepath.Join(dir, "term.ready")
	cancelCtx, cancel := context.WithCancel(context.Background())
	termDone := make(chan error, 1)
	go func() {
		_, callErr := NewSubprocessProvider(termScript).Replay(cancelCtx, ReplayRequest{Model: "Qwen/Qwen3-8B"})
		termDone <- callErr
	}()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if _, statErr := os.Stat(termReady); statErr == nil {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if _, statErr := os.Stat(termReady); statErr != nil {
		cancel()
		t.Fatal("timed out waiting for trap_term.sh to start")
	}
	cancel()
	select {
	case callErr := <-termDone:
		if !errors.Is(callErr, context.Canceled) {
			t.Fatalf("expected context.Canceled on polite SIGTERM, got %v", callErr)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for polite SIGTERM teardown")
	}
	if _, statErr := os.Stat(markerFile); statErr != nil {
		t.Fatalf("expected SIGTERM marker file %s to exist: %v", markerFile, statErr)
	}

	// 7. Ignored SIGTERM escalates to SIGKILL on -pgid, killing both parent and grandchild.
	pidFile := filepath.Join(dir, "pgid.pids")
	killScript := writeExecScript(t, dir, "ignore_term.sh", fmt.Sprintf(`#!/bin/sh
trap '' TERM
sleep 30 &
child_pid=$!
echo "$$ $child_pid" > %q
while true; do sleep 0.05; done
`, pidFile))
	killCtx, killCancel := context.WithCancel(context.Background())
	killDone := make(chan error, 1)
	go func() {
		_, callErr := NewSubprocessProvider(killScript).Replay(killCtx, ReplayRequest{Model: "Qwen/Qwen3-8B"})
		killDone <- callErr
	}()
	var pidFields []string
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		raw, readErr := os.ReadFile(pidFile)
		if readErr == nil && len(strings.Fields(string(raw))) == 2 {
			pidFields = strings.Fields(string(raw))
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if len(pidFields) != 2 {
		killCancel()
		t.Fatal("timed out waiting for ignore_term.sh PID file")
	}
	parentPID, err1 := strconv.Atoi(pidFields[0])
	childPID, err2 := strconv.Atoi(pidFields[1])
	if err1 != nil || err2 != nil {
		killCancel()
		t.Fatalf("invalid PIDs in %v", pidFields)
	}
	killCancel()
	select {
	case callErr := <-killDone:
		if !errors.Is(callErr, context.Canceled) {
			t.Fatalf("expected context.Canceled on SIGKILL escalation, got %v", callErr)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for SIGKILL process-group teardown")
	}
	if !waitForPIDGone(parentPID, 1*time.Second) {
		_ = syscall.Kill(parentPID, syscall.SIGKILL)
		t.Fatalf("expected parent PID %d to be dead after process-group SIGKILL", parentPID)
	}
	if !waitForPIDGone(childPID, 1*time.Second) {
		_ = syscall.Kill(childPID, syscall.SIGKILL)
		t.Fatalf("expected grandchild PID %d to be dead after process-group SIGKILL", childPID)
	}

	// 8. Real bridge.py --stdio smoke test (no aisimulate SDK installed -> clean unavailable).
	pythonBin, err := exec.LookPath("python3")
	if err == nil {
		bridgePath, absErr := filepath.Abs(filepath.Join("..", "..", "services", "aisimulate-bridge", "bridge.py"))
		if absErr == nil {
			wrapper := writeExecScript(t, dir, "run_real_bridge.sh", fmt.Sprintf("#!/bin/sh\nexec %q %q \"$@\"\n", pythonBin, bridgePath))
			realSub := NewSubprocessProvider(wrapper)
			h := realSub.Health(healthCtx)
			if h.Available {
				t.Fatalf("unexpected available=true without aisimulate SDK installed: %+v", h)
			}
			if _, repErr := realSub.Replay(ctx, ReplayRequest{Model: "Qwen/Qwen3-8B"}); !errors.Is(repErr, ErrProviderUnavailable) {
				t.Fatalf("expected ErrProviderUnavailable from real bridge without SDK, got %v", repErr)
			}
		}
	}
}

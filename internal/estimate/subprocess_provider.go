// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package estimate

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/redact"
)

const (
	subprocessMaxStdinBytes        = 1 << 20  // 1 MiB
	subprocessMaxStdoutBytes       = 4 << 20  // 4 MiB
	subprocessMaxStderrBytes       = 64 << 10 // 64 KiB
	subprocessTermGracePeriod      = 250 * time.Millisecond
	subprocessHealthDefaultTimeout = 5 * time.Second
)

// SubprocessProvider runs the standalone AISimulate bridge binary in single-shot --stdio mode
// inside an isolated POSIX process group with strict I/O caps and SIGTERM->SIGKILL teardown.
type SubprocessProvider struct {
	binPath   string
	termGrace time.Duration
}

// NewSubprocessProvider constructs a SubprocessProvider executing binPath with --stdio.
func NewSubprocessProvider(binPath string) *SubprocessProvider {
	return &SubprocessProvider{
		binPath:   strings.TrimSpace(binPath),
		termGrace: subprocessTermGracePeriod,
	}
}

type stdioRequest struct {
	Action  string `json:"action"`
	Payload any    `json:"payload"`
}

type stdioEnvelope struct {
	OK    bool            `json:"ok"`
	Data  json.RawMessage `json:"data"`
	Error string          `json:"error"`
	Code  string          `json:"code"`
}

type cappedBuffer struct {
	mu       sync.Mutex
	limit    int
	buf      bytes.Buffer
	exceeded bool
	onExceed func()
}

func newCappedBuffer(limit int, onExceed func()) *cappedBuffer {
	return &cappedBuffer{
		limit:    limit,
		onExceed: onExceed,
	}
}

func (b *cappedBuffer) Write(p []byte) (int, error) {
	var trigger func()
	b.mu.Lock()
	remaining := b.limit - b.buf.Len()
	if remaining <= 0 {
		if !b.exceeded {
			b.exceeded = true
			trigger = b.onExceed
		}
		b.mu.Unlock()
		if trigger != nil {
			trigger()
		}
		return len(p), nil
	}
	if len(p) > remaining {
		b.buf.Write(p[:remaining])
		if !b.exceeded {
			b.exceeded = true
			trigger = b.onExceed
		}
		b.mu.Unlock()
		if trigger != nil {
			trigger()
		}
		return len(p), nil
	}
	b.buf.Write(p)
	b.mu.Unlock()
	return len(p), nil
}

func (b *cappedBuffer) Bytes() []byte {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]byte, b.buf.Len())
	copy(out, b.buf.Bytes())
	return out
}

func (b *cappedBuffer) Exceeded() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.exceeded
}

func resolveExecutable(binPath string) (string, error) {
	clean := strings.TrimSpace(binPath)
	if clean == "" {
		return "", fmt.Errorf("%w: AISimulate subprocess binary path is not configured", ErrProviderUnavailable)
	}
	if strings.ContainsRune(clean, os.PathSeparator) {
		info, err := os.Stat(clean)
		if err != nil {
			return "", fmt.Errorf("%w: %s", ErrProviderUnavailable, redact.Sanitize(err.Error()))
		}
		if info.IsDir() {
			return "", fmt.Errorf("%w: AISimulate subprocess path %q is a directory", ErrProviderUnavailable, clean)
		}
		if info.Mode()&0o111 == 0 {
			return "", fmt.Errorf("%w: AISimulate subprocess binary %q is not executable", ErrProviderUnavailable, clean)
		}
		return clean, nil
	}
	resolved, err := exec.LookPath(clean)
	if err != nil {
		return "", fmt.Errorf("%w: %s", ErrProviderUnavailable, redact.Sanitize(err.Error()))
	}
	return resolved, nil
}

func killProcessGroup(pgid int, sig syscall.Signal) {
	if pgid <= 0 {
		return
	}
	_ = syscall.Kill(-pgid, sig)
}

func isUnavailableCode(code string) bool {
	switch strings.ToLower(strings.TrimSpace(code)) {
	case "sdk_unavailable", "provider_unavailable", "unavailable":
		return true
	default:
		return false
	}
}

func (p *SubprocessProvider) invoke(ctx context.Context, action string, payload any) (stdioEnvelope, error) {
	if err := ctx.Err(); err != nil {
		return stdioEnvelope{}, err
	}

	resolvedBin, err := resolveExecutable(p.binPath)
	if err != nil {
		return stdioEnvelope{}, err
	}

	reqBytes, err := json.Marshal(stdioRequest{Action: action, Payload: payload})
	if err != nil {
		return stdioEnvelope{}, fmt.Errorf("encode AISimulate stdio request: %w", err)
	}
	reqBytes = append(reqBytes, '\n')
	if len(reqBytes) > subprocessMaxStdinBytes {
		return stdioEnvelope{}, fmt.Errorf("AISimulate subprocess stdin payload exceeded %d byte limit", subprocessMaxStdinBytes)
	}

	runCtx, cancelRun := context.WithCancel(ctx)
	defer cancelRun()

	stdoutBuf := newCappedBuffer(subprocessMaxStdoutBytes, cancelRun)
	stderrBuf := newCappedBuffer(subprocessMaxStderrBytes, nil)

	cmd := exec.Command(resolvedBin, "--stdio")
	cmd.Stdin = bytes.NewReader(reqBytes)
	cmd.Stdout = stdoutBuf
	cmd.Stderr = stderrBuf
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}

	if err := cmd.Start(); err != nil {
		if errors.Is(err, os.ErrNotExist) || errors.Is(err, exec.ErrNotFound) {
			return stdioEnvelope{}, fmt.Errorf("%w: %s", ErrProviderUnavailable, redact.Sanitize(err.Error()))
		}
		return stdioEnvelope{}, fmt.Errorf("start AISimulate subprocess: %s", redact.Sanitize(err.Error()))
	}

	pgid := cmd.Process.Pid
	waitDone := make(chan error, 1)
	go func() {
		waitDone <- cmd.Wait()
	}()

	var waitErr error
	select {
	case waitErr = <-waitDone:
	case <-runCtx.Done():
		killProcessGroup(pgid, syscall.SIGTERM)
		grace := p.termGrace
		if grace <= 0 {
			grace = subprocessTermGracePeriod
		}
		timer := time.NewTimer(grace)
		select {
		case waitErr = <-waitDone:
			timer.Stop()
		case <-timer.C:
			killProcessGroup(pgid, syscall.SIGKILL)
			waitErr = <-waitDone
		}
	}

	if stdoutBuf.Exceeded() {
		return stdioEnvelope{}, fmt.Errorf("AISimulate subprocess stdout exceeded %d byte limit", subprocessMaxStdoutBytes)
	}
	if ctxErr := classifyContextError(ctx, nil); ctxErr != nil {
		return stdioEnvelope{}, ctxErr
	}

	stderrText := redact.Sanitize(strings.TrimSpace(string(stderrBuf.Bytes())))
	rawOut := bytes.TrimSpace(stdoutBuf.Bytes())

	var env stdioEnvelope
	if len(rawOut) > 0 && json.Unmarshal(rawOut, &env) == nil {
		if !env.OK {
			detail := firstNonEmpty(
				redact.Sanitize(strings.TrimSpace(env.Error)),
				stderrText,
			)
			if detail == "" && waitErr != nil {
				detail = redact.Sanitize(waitErr.Error())
			}
			if detail == "" {
				detail = "AISimulate subprocess returned an error"
			}
			if isUnavailableCode(env.Code) {
				return stdioEnvelope{}, fmt.Errorf("%w: %s", ErrProviderUnavailable, detail)
			}
			return stdioEnvelope{}, errors.New(detail)
		}
		return env, nil
	}

	if waitErr != nil {
		if stderrText != "" {
			return stdioEnvelope{}, fmt.Errorf("AISimulate subprocess failed (%s): %s", redact.Sanitize(waitErr.Error()), stderrText)
		}
		return stdioEnvelope{}, fmt.Errorf("AISimulate subprocess failed: %s", redact.Sanitize(waitErr.Error()))
	}
	if stderrText != "" {
		return stdioEnvelope{}, fmt.Errorf("invalid JSON response from AISimulate subprocess: %s", stderrText)
	}
	return stdioEnvelope{}, errors.New("invalid or empty JSON response from AISimulate subprocess")
}

// Health verifies the configured binary exists and responds cleanly to {action: "health"}.
func (p *SubprocessProvider) Health(ctx context.Context) EstimateStatusResponse {
	base := EstimateStatusResponse{
		Mode:           config.AISimulateModeSubprocess,
		Provider:       "aisimulate-subprocess",
		Available:      false,
		RuntimeProfile: RuntimeProfileEngineReplayV1,
	}
	if _, hasDeadline := ctx.Deadline(); !hasDeadline {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, subprocessHealthDefaultTimeout)
		defer cancel()
	}

	if _, err := resolveExecutable(p.binPath); err != nil {
		base.Detail = redact.Sanitize(err.Error())
		return base
	}

	env, err := p.invoke(ctx, "health", map[string]any{})
	if err != nil {
		base.Detail = redact.Sanitize(err.Error())
		return base
	}

	var payload bridgeHealthPayload
	if len(bytes.TrimSpace(env.Data)) == 0 || json.Unmarshal(env.Data, &payload) != nil {
		base.Detail = "AISimulate subprocess returned invalid health payload"
		return base
	}
	if strings.TrimSpace(payload.RuntimeProfile) != "" {
		base.RuntimeProfile = strings.TrimSpace(payload.RuntimeProfile)
	}
	if strings.TrimSpace(payload.Provider) != "" {
		base.Provider = strings.TrimSpace(payload.Provider)
	}

	statusLower := strings.ToLower(strings.TrimSpace(payload.Status))
	detail := firstNonEmpty(
		strings.TrimSpace(payload.Detail),
		strings.TrimSpace(payload.Error),
	)
	if env.OK && statusLower != "unavailable" && (statusLower == "ok" || payload.Available) {
		base.Available = true
		if detail == "" {
			detail = "AISimulate subprocess provider ready"
		}
		base.Detail = redact.Sanitize(detail)
		return base
	}
	if detail == "" {
		detail = "AISimulate subprocess provider unavailable"
	}
	base.Detail = redact.Sanitize(detail)
	return base
}

// Support executes {action: "support"} via single-shot --stdio.
func (p *SubprocessProvider) Support(ctx context.Context, req SupportRequest) (SupportResponse, error) {
	env, err := p.invoke(ctx, "support", req)
	if err != nil {
		return SupportResponse{}, err
	}
	var resp SupportResponse
	if err := json.Unmarshal(env.Data, &resp); err != nil {
		return SupportResponse{}, fmt.Errorf("decode AISimulate subprocess support response: %s", redact.Sanitize(err.Error()))
	}
	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	return resp, nil
}

// Replay executes {action: "replay"} via single-shot --stdio.
func (p *SubprocessProvider) Replay(ctx context.Context, req ReplayRequest) (ReplayResponse, error) {
	env, err := p.invoke(ctx, "replay", req)
	if err != nil {
		return ReplayResponse{}, err
	}
	var resp ReplayResponse
	if err := json.Unmarshal(env.Data, &resp); err != nil {
		return ReplayResponse{}, fmt.Errorf("decode AISimulate subprocess replay response: %s", redact.Sanitize(err.Error()))
	}
	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	return resp, nil
}

// Recommend executes {action: "recommend"} via single-shot --stdio.
func (p *SubprocessProvider) Recommend(ctx context.Context, req RecommendRequest) (RecommendResponse, error) {
	env, err := p.invoke(ctx, "recommend", req)
	if err != nil {
		return RecommendResponse{}, err
	}
	var resp RecommendResponse
	if err := json.Unmarshal(env.Data, &resp); err != nil {
		return RecommendResponse{}, fmt.Errorf("decode AISimulate subprocess recommend response: %s", redact.Sanitize(err.Error()))
	}
	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	return resp, nil
}

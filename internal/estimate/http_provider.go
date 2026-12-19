// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package estimate

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/redact"
)

const (
	httpProviderMaxResponseBytes = 4 << 20 // 4 MiB
	httpHealthDefaultTimeout     = 5 * time.Second
)

// HTTPProvider calls the standalone AISimulate HTTP sidecar over net/http.
// It propagates caller context deadlines/cancellations and never falls back to heuristics.
type HTTPProvider struct {
	baseURL string
	token   string
	client  *http.Client
}

// NewHTTPProvider constructs an HTTPProvider targeting baseURL with an optional Bearer token.
func NewHTTPProvider(baseURL, token string) *HTTPProvider {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.DialContext = (&net.Dialer{
		Timeout:   5 * time.Second,
		KeepAlive: 30 * time.Second,
	}).DialContext

	return &HTTPProvider{
		baseURL: strings.TrimRight(strings.TrimSpace(baseURL), "/"),
		token:   strings.TrimSpace(token),
		client: &http.Client{
			Transport: transport,
		},
	}
}

type bridgeHealthPayload struct {
	Status         string `json:"status"`
	Available      bool   `json:"available"`
	Provider       string `json:"provider"`
	RuntimeProfile string `json:"runtimeProfile"`
	Detail         string `json:"detail"`
	Error          string `json:"error"`
}

type bridgeErrorProbe struct {
	Status  string `json:"status"`
	Code    string `json:"code"`
	Error   string `json:"error"`
	Message string `json:"message"`
	Detail  string `json:"detail"`
}

func (p *HTTPProvider) sanitize(msg string) string {
	out := strings.TrimSpace(msg)
	if p.token != "" {
		out = strings.ReplaceAll(out, p.token, "[REDACTED]")
	}
	return redact.Sanitize(out)
}

func (p *HTTPProvider) newRequest(ctx context.Context, method, path string, body io.Reader) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, method, p.baseURL+path, body)
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json")
	if p.token != "" {
		req.Header.Set("Authorization", "Bearer "+p.token)
	}
	return req, nil
}

func (p *HTTPProvider) readBounded(ctx context.Context, r io.Reader) ([]byte, error) {
	raw, err := io.ReadAll(io.LimitReader(r, httpProviderMaxResponseBytes+1))
	if err != nil {
		if ctxErr := classifyContextError(ctx, err); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, fmt.Errorf("read AISimulate HTTP response: %s", p.sanitize(err.Error()))
	}
	if len(raw) > httpProviderMaxResponseBytes {
		return nil, fmt.Errorf("AISimulate HTTP response exceeded %d byte limit", httpProviderMaxResponseBytes)
	}
	return raw, nil
}

func (p *HTTPProvider) extractErrorDetail(statusCode int, raw []byte) string {
	var probe bridgeErrorProbe
	if len(bytes.TrimSpace(raw)) > 0 && json.Unmarshal(raw, &probe) == nil {
		detail := firstNonEmpty(
			strings.TrimSpace(probe.Error),
			strings.TrimSpace(probe.Message),
			strings.TrimSpace(probe.Detail),
		)
		if detail != "" {
			return p.sanitize(detail)
		}
	}
	return p.sanitize(fmt.Sprintf("AISimulate sidecar returned HTTP %d", statusCode))
}

func (p *HTTPProvider) doJSON(ctx context.Context, method, path string, reqBody, dst any) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	var bodyReader io.Reader
	if reqBody != nil {
		encoded, err := json.Marshal(reqBody)
		if err != nil {
			return fmt.Errorf("encode AISimulate request: %w", err)
		}
		bodyReader = bytes.NewReader(encoded)
	}

	httpReq, err := p.newRequest(ctx, method, path, bodyReader)
	if err != nil {
		return fmt.Errorf("%w: %s", ErrProviderUnavailable, p.sanitize(err.Error()))
	}

	resp, err := p.client.Do(httpReq)
	if err != nil {
		if ctxErr := classifyContextError(ctx, err); ctxErr != nil {
			return ctxErr
		}
		return fmt.Errorf("%w: %s", ErrProviderUnavailable, p.sanitize(err.Error()))
	}
	defer resp.Body.Close()

	raw, err := p.readBounded(ctx, resp.Body)
	if err != nil {
		return err
	}

	if resp.StatusCode == http.StatusServiceUnavailable {
		return fmt.Errorf("%w: %s", ErrProviderUnavailable, p.extractErrorDetail(resp.StatusCode, raw))
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return errors.New(p.extractErrorDetail(resp.StatusCode, raw))
	}

	var probe bridgeErrorProbe
	if err := json.Unmarshal(raw, &probe); err == nil && strings.EqualFold(strings.TrimSpace(probe.Status), "unavailable") {
		detail := firstNonEmpty(
			strings.TrimSpace(probe.Error),
			strings.TrimSpace(probe.Detail),
			strings.TrimSpace(probe.Message),
			"AISimulate sidecar reported unavailable status",
		)
		return fmt.Errorf("%w: %s", ErrProviderUnavailable, p.sanitize(detail))
	}

	if dst != nil {
		if err := json.Unmarshal(raw, dst); err != nil {
			return fmt.Errorf("decode AISimulate HTTP response: %s", p.sanitize(err.Error()))
		}
	}
	return nil
}

// Health probes GET /health on the HTTP sidecar without crashing on network or SDK errors.
func (p *HTTPProvider) Health(ctx context.Context) EstimateStatusResponse {
	base := EstimateStatusResponse{
		Mode:           config.AISimulateModeHTTP,
		Provider:       "aisimulate-http",
		Available:      false,
		RuntimeProfile: RuntimeProfileEngineReplayV1,
	}
	if _, hasDeadline := ctx.Deadline(); !hasDeadline {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, httpHealthDefaultTimeout)
		defer cancel()
	}

	httpReq, err := p.newRequest(ctx, http.MethodGet, "/health", nil)
	if err != nil {
		base.Detail = p.sanitize(err.Error())
		return base
	}
	resp, err := p.client.Do(httpReq)
	if err != nil {
		base.Detail = p.sanitize(err.Error())
		return base
	}
	defer resp.Body.Close()

	raw, err := p.readBounded(ctx, resp.Body)
	if err != nil {
		base.Detail = p.sanitize(err.Error())
		return base
	}

	var payload bridgeHealthPayload
	if len(bytes.TrimSpace(raw)) == 0 || json.Unmarshal(raw, &payload) != nil {
		base.Detail = p.extractErrorDetail(resp.StatusCode, raw)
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
	if resp.StatusCode == http.StatusOK && statusLower != "unavailable" && (statusLower == "ok" || payload.Available) {
		base.Available = true
		if detail == "" {
			detail = "AISimulate HTTP sidecar ready"
		}
		base.Detail = p.sanitize(detail)
		return base
	}

	if detail == "" {
		detail = fmt.Sprintf("AISimulate HTTP sidecar unavailable (HTTP %d)", resp.StatusCode)
	}
	base.Detail = p.sanitize(detail)
	return base
}

// Support forwards capability checks to POST /v1/support.
func (p *HTTPProvider) Support(ctx context.Context, req SupportRequest) (SupportResponse, error) {
	var resp SupportResponse
	if err := p.doJSON(ctx, http.MethodPost, "/v1/support", req, &resp); err != nil {
		return SupportResponse{}, err
	}
	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	return resp, nil
}

// Replay forwards single-topology replay requests to POST /v1/replay.
func (p *HTTPProvider) Replay(ctx context.Context, req ReplayRequest) (ReplayResponse, error) {
	var resp ReplayResponse
	if err := p.doJSON(ctx, http.MethodPost, "/v1/replay", req, &resp); err != nil {
		return ReplayResponse{}, err
	}
	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	return resp, nil
}

// Recommend forwards search/recommendation requests to POST /v1/recommend.
func (p *HTTPProvider) Recommend(ctx context.Context, req RecommendRequest) (RecommendResponse, error) {
	var resp RecommendResponse
	if err := p.doJSON(ctx, http.MethodPost, "/v1/recommend", req, &resp); err != nil {
		return RecommendResponse{}, err
	}
	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	return resp, nil
}

func classifyContextError(ctx context.Context, err error) error {
	switch {
	case errors.Is(err, context.Canceled), errors.Is(ctx.Err(), context.Canceled):
		return context.Canceled
	case errors.Is(err, context.DeadlineExceeded), errors.Is(ctx.Err(), context.DeadlineExceeded):
		return context.DeadlineExceeded
	default:
		return nil
	}
}

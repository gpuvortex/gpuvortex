// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package estimate

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/redact"
)

// ErrProviderUnavailable signals that the configured AISimulate provider cannot serve requests.
var ErrProviderUnavailable = errors.New("aisimulate provider unavailable")

// Provider defines the AISimulate capability, replay, and recommendation contract.
type Provider interface {
	Health(ctx context.Context) EstimateStatusResponse
	Support(ctx context.Context, req SupportRequest) (SupportResponse, error)
	Replay(ctx context.Context, req ReplayRequest) (ReplayResponse, error)
	Recommend(ctx context.Context, req RecommendRequest) (RecommendResponse, error)
}

// UnavailableProvider cleanly reports unconfigured or unavailable external AISimulate transports
// without falling back to heuristic formulas.
type UnavailableProvider struct {
	mode   string
	target string
	detail string
}

// NewUnavailableProvider returns a Provider that reports available=false and ErrProviderUnavailable.
func NewUnavailableProvider(mode, target, detail string) *UnavailableProvider {
	cleanMode := strings.ToLower(strings.TrimSpace(mode))
	if cleanMode == "" {
		cleanMode = "unconfigured"
	}
	cleanDetail := redact.Sanitize(strings.TrimSpace(detail))
	if cleanDetail == "" {
		cleanDetail = fmt.Sprintf("AISimulate %s provider is unavailable", cleanMode)
	}
	return &UnavailableProvider{
		mode:   cleanMode,
		target: strings.TrimSpace(target),
		detail: cleanDetail,
	}
}

func (p *UnavailableProvider) Health(_ context.Context) EstimateStatusResponse {
	return EstimateStatusResponse{
		Mode:           p.mode,
		Provider:       "aisimulate-" + p.mode,
		Available:      false,
		RuntimeProfile: RuntimeProfileEngineReplayV1,
		Detail:         p.detail,
	}
}

func (p *UnavailableProvider) Support(ctx context.Context, _ SupportRequest) (SupportResponse, error) {
	if err := ctx.Err(); err != nil {
		return SupportResponse{}, err
	}
	return SupportResponse{}, fmt.Errorf("%w: %s", ErrProviderUnavailable, p.detail)
}

func (p *UnavailableProvider) Replay(ctx context.Context, _ ReplayRequest) (ReplayResponse, error) {
	if err := ctx.Err(); err != nil {
		return ReplayResponse{}, err
	}
	return ReplayResponse{}, fmt.Errorf("%w: %s", ErrProviderUnavailable, p.detail)
}

func (p *UnavailableProvider) Recommend(ctx context.Context, _ RecommendRequest) (RecommendResponse, error) {
	if err := ctx.Err(); err != nil {
		return RecommendResponse{}, err
	}
	return RecommendResponse{}, fmt.Errorf("%w: %s", ErrProviderUnavailable, p.detail)
}

// NewProviderFromConfig constructs the AISimulate Provider for the configured runtime mode.
// Empty mode defaults to StubProvider for compatibility with zero-value Config structs.
func NewProviderFromConfig(cfg config.Config) Provider {
	mode := strings.ToLower(strings.TrimSpace(cfg.AISimulateMode))
	switch mode {
	case "", config.AISimulateModeStub:
		return NewStubProvider()
	case config.AISimulateModeHTTP:
		if strings.TrimSpace(cfg.AISimulateURL) == "" {
			return NewUnavailableProvider(
				config.AISimulateModeHTTP,
				"",
				"AISimulate HTTP sidecar URL is not configured and HTTP transport is unavailable in this build",
			)
		}
		return NewUnavailableProvider(
			config.AISimulateModeHTTP,
			cfg.AISimulateURL,
			"AISimulate HTTP sidecar transport is not enabled in this build",
		)
	case config.AISimulateModeSubprocess:
		if strings.TrimSpace(cfg.AISimulateBin) == "" {
			return NewUnavailableProvider(
				config.AISimulateModeSubprocess,
				"",
				"AISimulate subprocess binary path is not configured and subprocess transport is unavailable in this build",
			)
		}
		return NewUnavailableProvider(
			config.AISimulateModeSubprocess,
			cfg.AISimulateBin,
			"AISimulate subprocess transport is not enabled in this build",
		)
	default:
		return NewUnavailableProvider(
			mode,
			"",
			fmt.Sprintf("unsupported AISimulate mode %q", mode),
		)
	}
}

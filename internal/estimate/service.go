// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package estimate

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

const (
	httpStatusClientClosedRequest = 499
	runPersistTimeout             = 5 * time.Second
)

// ServiceOptions configures admission control and execution deadlines for Service.
type ServiceOptions struct {
	Mode           string
	MaxConcurrency int
	Timeout        time.Duration
}

// Service validates AISimulate requests, enforces concurrency and timeout limits,
// maps provider failures without heuristic fallback, and persists run history.
type Service struct {
	provider       Provider
	store          store.Store
	mode           string
	maxConcurrency int
	timeout        time.Duration
	sem            chan struct{}
}

// NewService constructs a Service with safe defaults when zero-value options are passed.
func NewService(provider Provider, st store.Store, opts ServiceOptions) *Service {
	mode := strings.ToLower(strings.TrimSpace(opts.Mode))
	if mode == "" {
		mode = config.AISimulateModeStub
	}
	maxConc := opts.MaxConcurrency
	if maxConc <= 0 {
		maxConc = config.DefaultAISimulateMaxConcurrency
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = time.Duration(config.DefaultAISimulateTimeoutSeconds) * time.Second
	}
	if provider == nil {
		provider = NewUnavailableProvider(mode, "", "AISimulate provider is not configured")
	}
	return &Service{
		provider:       provider,
		store:          st,
		mode:           mode,
		maxConcurrency: maxConc,
		timeout:        timeout,
		sem:            make(chan struct{}, maxConc),
	}
}

// Status reports provider health alongside configured admission and deadline limits.
func (s *Service) Status(ctx context.Context) EstimateStatusResponse {
	st := s.provider.Health(ctx)
	if st.Mode == "" {
		st.Mode = s.mode
	}
	if st.RuntimeProfile == "" {
		st.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	st.MaxConcurrency = s.maxConcurrency
	st.TimeoutSeconds = int(s.timeout / time.Second)
	st.Detail = redact.Sanitize(st.Detail)
	return st
}

// Support checks provider capability support and persists the run record.
func (s *Service) Support(ctx context.Context, req SupportRequest) (SupportResponse, error) {
	norm, err := validateSupportRequest(req)
	if err != nil {
		return SupportResponse{}, err
	}
	release, err := s.tryAcquire()
	if err != nil {
		return SupportResponse{}, err
	}
	defer release()

	runCtx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	reqJSON := mustMarshalJSON(norm)
	resp, callErr := s.provider.Support(runCtx, norm)
	if callErr != nil {
		return SupportResponse{}, s.handleProviderError(ctx, RunKindSupport, norm.ClusterID, norm.Model, norm.EngineVersion, reqJSON, callErr)
	}

	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	if resp.SupportedEngines == nil {
		resp.SupportedEngines = []string{}
	}
	if resp.SupportedTopologies == nil {
		resp.SupportedTopologies = []string{}
	}
	resp.RunID = newID("est")
	if err := s.persistRun(ctx, EstimateRunRecord{
		ID:             resp.RunID,
		Kind:           RunKindSupport,
		ClusterID:      norm.ClusterID,
		Model:          norm.Model,
		RequestJSON:    reqJSON,
		ResultJSON:     mustMarshalJSON(resp),
		Status:         RunStatusSucceeded,
		RuntimeProfile: resp.RuntimeProfile,
		EngineVersion:  resp.EngineVersion,
		CreatedAt:      time.Now().UTC(),
	}); err != nil {
		return SupportResponse{}, err
	}
	return resp, nil
}

// Replay evaluates a concrete Dynamo deployment configuration and persists the run record.
func (s *Service) Replay(ctx context.Context, req ReplayRequest) (ReplayResponse, error) {
	norm, err := validateReplayRequest(req)
	if err != nil {
		return ReplayResponse{}, err
	}
	release, err := s.tryAcquire()
	if err != nil {
		return ReplayResponse{}, err
	}
	defer release()

	runCtx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	reqJSON := mustMarshalJSON(norm)
	resp, callErr := s.provider.Replay(runCtx, norm)
	if callErr != nil {
		return ReplayResponse{}, s.handleProviderError(ctx, RunKindReplay, norm.ClusterID, norm.Model, norm.EngineVersion, reqJSON, callErr)
	}

	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	if resp.Warnings == nil {
		resp.Warnings = []string{}
	}
	resp.RunID = newID("est")
	if err := s.persistRun(ctx, EstimateRunRecord{
		ID:             resp.RunID,
		Kind:           RunKindReplay,
		ClusterID:      norm.ClusterID,
		Model:          norm.Model,
		RequestJSON:    reqJSON,
		ResultJSON:     mustMarshalJSON(resp),
		Status:         RunStatusSucceeded,
		RuntimeProfile: resp.RuntimeProfile,
		EngineVersion:  firstNonEmpty(resp.EngineVersion, norm.EngineVersion),
		CreatedAt:      time.Now().UTC(),
	}); err != nil {
		return ReplayResponse{}, err
	}
	return resp, nil
}

// Recommend searches Dynamo-ready configurations and persists the run record.
func (s *Service) Recommend(ctx context.Context, req RecommendRequest) (RecommendResponse, error) {
	norm, err := validateRecommendRequest(req)
	if err != nil {
		return RecommendResponse{}, err
	}
	release, err := s.tryAcquire()
	if err != nil {
		return RecommendResponse{}, err
	}
	defer release()

	runCtx, cancel := context.WithTimeout(ctx, s.timeout)
	defer cancel()

	reqJSON := mustMarshalJSON(norm)
	resp, callErr := s.provider.Recommend(runCtx, norm)
	if callErr != nil {
		return RecommendResponse{}, s.handleProviderError(ctx, RunKindRecommend, norm.ClusterID, norm.Model, norm.EngineVersion, reqJSON, callErr)
	}

	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	if resp.Candidates == nil {
		resp.Candidates = []RecommendationCandidate{}
	}
	if resp.Warnings == nil {
		resp.Warnings = []string{}
	}
	resp.RunID = newID("est")
	engineVer := norm.EngineVersion
	if engineVer == "" && len(resp.Candidates) > 0 {
		engineVer = resp.Candidates[0].EngineVersion
	}
	if err := s.persistRun(ctx, EstimateRunRecord{
		ID:             resp.RunID,
		Kind:           RunKindRecommend,
		ClusterID:      norm.ClusterID,
		Model:          norm.Model,
		RequestJSON:    reqJSON,
		ResultJSON:     mustMarshalJSON(resp),
		Status:         RunStatusSucceeded,
		RuntimeProfile: resp.RuntimeProfile,
		EngineVersion:  engineVer,
		CreatedAt:      time.Now().UTC(),
	}); err != nil {
		return RecommendResponse{}, err
	}
	return resp, nil
}

// ListRuns returns persisted estimate runs ordered newest-first, optionally filtered.
func (s *Service) ListRuns(ctx context.Context, kind, clusterID string, limit int) ([]EstimateRunRecord, error) {
	if s.store == nil {
		return []EstimateRunRecord{}, nil
	}
	all, err := s.store.ListEstimateRuns(ctx)
	if err != nil {
		return nil, err
	}
	kind = strings.ToLower(strings.TrimSpace(kind))
	clusterID = strings.TrimSpace(clusterID)
	out := make([]EstimateRunRecord, 0, len(all))
	for _, r := range all {
		if kind != "" && r.Kind != kind {
			continue
		}
		if clusterID != "" && r.ClusterID != clusterID {
			continue
		}
		out = append(out, r)
		if limit > 0 && len(out) >= limit {
			break
		}
	}
	return out, nil
}

// GetRun retrieves a single persisted estimate run by ID.
func (s *Service) GetRun(ctx context.Context, id string) (EstimateRunRecord, bool, error) {
	if s.store == nil {
		return EstimateRunRecord{}, false, nil
	}
	return s.store.GetEstimateRun(ctx, id)
}

func (s *Service) tryAcquire() (func(), error) {
	select {
	case s.sem <- struct{}{}:
		return func() { <-s.sem }, nil
	default:
		return nil, &APIError{
			Status:  http.StatusTooManyRequests,
			Code:    "estimate_busy",
			Message: fmt.Sprintf("estimate capacity exhausted (maxConcurrency=%d); retry shortly", s.maxConcurrency),
		}
	}
}

func (s *Service) handleProviderError(
	parentCtx context.Context,
	kind, clusterID, model, engineVersion, reqJSON string,
	callErr error,
) error {
	sanitized := redact.Sanitize(callErr.Error())
	runStatus := RunStatusFailed
	apiErr := &APIError{
		Status:  http.StatusBadGateway,
		Code:    "estimate_provider_failed",
		Message: sanitized,
	}

	switch {
	case errors.Is(callErr, ErrProviderUnavailable):
		runStatus = RunStatusFailed
		apiErr = &APIError{
			Status:  http.StatusServiceUnavailable,
			Code:    "estimate_provider_unavailable",
			Message: sanitized,
		}
	case errors.Is(callErr, context.Canceled) || errors.Is(parentCtx.Err(), context.Canceled):
		runStatus = RunStatusCanceled
		apiErr = &APIError{
			Status:  httpStatusClientClosedRequest,
			Code:    "estimate_canceled",
			Message: "estimate request canceled by caller",
		}
	case errors.Is(callErr, context.DeadlineExceeded):
		runStatus = RunStatusFailed
		apiErr = &APIError{
			Status:  http.StatusGatewayTimeout,
			Code:    "estimate_timeout",
			Message: fmt.Sprintf("estimate execution exceeded deadline of %ds", int(s.timeout/time.Second)),
		}
	}

	_ = s.persistRun(parentCtx, EstimateRunRecord{
		ID:             newID("est"),
		Kind:           kind,
		ClusterID:      clusterID,
		Model:          model,
		RequestJSON:    reqJSON,
		ResultJSON:     "{}",
		Status:         runStatus,
		RuntimeProfile: RuntimeProfileEngineReplayV1,
		EngineVersion:  engineVersion,
		ErrorDetail:    sanitized,
		CreatedAt:      time.Now().UTC(),
	})
	return apiErr
}

func (s *Service) persistRun(parentCtx context.Context, run EstimateRunRecord) error {
	if s.store == nil {
		return nil
	}
	persistCtx, cancel := context.WithTimeout(context.WithoutCancel(parentCtx), runPersistTimeout)
	defer cancel()
	if err := s.store.CreateEstimateRun(persistCtx, run); err != nil {
		return &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: redact.Sanitize(err.Error()),
		}
	}
	return nil
}

func validateSupportRequest(req SupportRequest) (SupportRequest, error) {
	req.ClusterID = strings.TrimSpace(req.ClusterID)
	req.Model = strings.TrimSpace(req.Model)
	if req.Model == "" {
		return SupportRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "model is required"}
	}
	req.GPUSku = strings.TrimSpace(req.GPUSku)
	req.Engine = strings.ToLower(strings.TrimSpace(req.Engine))
	req.EngineVersion = strings.TrimSpace(req.EngineVersion)
	req.Quantization = strings.ToLower(strings.TrimSpace(req.Quantization))
	req.Preset = strings.ToLower(strings.TrimSpace(req.Preset))
	if req.Preset != "" && !isValidPreset(req.Preset) {
		return SupportRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_preset", Message: fmt.Sprintf("unsupported preset %q (supported: dynamo-agg, dynamo-disagg, dynamo-kv-router)", req.Preset)}
	}
	return req, nil
}

func validateReplayRequest(req ReplayRequest) (ReplayRequest, error) {
	req.ClusterID = strings.TrimSpace(req.ClusterID)
	req.Model = strings.TrimSpace(req.Model)
	if req.Model == "" {
		return ReplayRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "model is required"}
	}
	if req.GPUMemoryGiB < 0 || math.IsNaN(req.GPUMemoryGiB) || math.IsInf(req.GPUMemoryGiB, 0) {
		return ReplayRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "gpuMemoryGiB must be a finite number >= 0"}
	}
	if req.ModelParamsBillions < 0 || math.IsNaN(req.ModelParamsBillions) || math.IsInf(req.ModelParamsBillions, 0) {
		return ReplayRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "modelParamsBillions must be a finite number >= 0"}
	}
	if req.Replicas < 0 || req.TensorParallelSize < 0 {
		return ReplayRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "replicas and tensorParallelSize must be >= 0"}
	}

	req.GPUSku = strings.TrimSpace(req.GPUSku)
	req.Preset = strings.ToLower(strings.TrimSpace(req.Preset))
	if req.Preset == "" {
		req.Preset = PresetAggregated
	} else if !isValidPreset(req.Preset) {
		return ReplayRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_preset", Message: fmt.Sprintf("unsupported preset %q (supported: dynamo-agg, dynamo-disagg, dynamo-kv-router)", req.Preset)}
	}

	req.Engine = strings.ToLower(strings.TrimSpace(req.Engine))
	if req.Engine == "" {
		req.Engine = EngineVLLM
	} else if !isValidEngine(req.Engine) {
		return ReplayRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_engine", Message: fmt.Sprintf("unsupported engine %q (supported: vllm, sglang, trtllm)", req.Engine)}
	}

	req.EngineVersion = strings.TrimSpace(req.EngineVersion)
	req.Quantization = strings.ToLower(strings.TrimSpace(req.Quantization))
	if req.Quantization == "" {
		req.Quantization = "bf16"
	} else if !isValidQuantization(req.Quantization) {
		return ReplayRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: fmt.Sprintf("unsupported quantization %q (supported: fp32, bf16, fp16, fp8, int8, int4)", req.Quantization)}
	}

	wl, err := validateWorkload(req.Workload, true)
	if err != nil {
		return ReplayRequest{}, err
	}
	req.Workload = wl

	if err := validateOffload(req.Offload, []string{req.Engine}); err != nil {
		return ReplayRequest{}, err
	}
	req.Offload = cloneOffload(req.Offload)

	flatReplicas := req.Replicas
	if flatReplicas == 0 {
		flatReplicas = 1
	}
	flatTP := req.TensorParallelSize
	if flatTP == 0 {
		flatTP = 1
	}
	roles, err := validateAndNormalizeRoles(req.Preset, flatReplicas, flatTP, req.Roles)
	if err != nil {
		return ReplayRequest{}, err
	}
	req.Roles = &roles
	return req, nil
}

func validateRecommendRequest(req RecommendRequest) (RecommendRequest, error) {
	req.ClusterID = strings.TrimSpace(req.ClusterID)
	req.Model = strings.TrimSpace(req.Model)
	if req.Model == "" {
		return RecommendRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "model is required"}
	}
	if req.GPUMemoryGiB < 0 || math.IsNaN(req.GPUMemoryGiB) || math.IsInf(req.GPUMemoryGiB, 0) {
		return RecommendRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "gpuMemoryGiB must be a finite number >= 0"}
	}
	if req.ModelParamsBillions < 0 || math.IsNaN(req.ModelParamsBillions) || math.IsInf(req.ModelParamsBillions, 0) {
		return RecommendRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "modelParamsBillions must be a finite number >= 0"}
	}
	if req.MaxCandidates < 0 {
		return RecommendRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "maxCandidates must be >= 0"}
	}

	req.GPUSku = strings.TrimSpace(req.GPUSku)
	req.Objective = strings.ToLower(strings.TrimSpace(req.Objective))
	if req.Objective == "" {
		req.Objective = ObjectiveFindConfiguration
	} else if req.Objective != ObjectiveFindConfiguration && req.Objective != ObjectiveFindCapacity {
		return RecommendRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_objective", Message: fmt.Sprintf("unsupported objective %q (supported: find_configuration, find_capacity)", req.Objective)}
	}

	req.Strategy = strings.ToLower(strings.TrimSpace(req.Strategy))
	if req.Strategy == "" {
		req.Strategy = StrategyPareto
	} else if req.Strategy != StrategyPareto && req.Strategy != StrategyMinGPUs {
		return RecommendRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_strategy", Message: fmt.Sprintf("unsupported strategy %q (supported: pareto, min_gpus)", req.Strategy)}
	}

	req.Preset = strings.ToLower(strings.TrimSpace(req.Preset))
	if req.Preset != "" && !isValidPreset(req.Preset) {
		return RecommendRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_preset", Message: fmt.Sprintf("unsupported preset %q (supported: dynamo-agg, dynamo-disagg, dynamo-kv-router)", req.Preset)}
	}

	req.Engine = strings.ToLower(strings.TrimSpace(req.Engine))
	if req.Engine != "" && !isValidEngine(req.Engine) {
		return RecommendRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_engine", Message: fmt.Sprintf("unsupported engine %q (supported: vllm, sglang, trtllm)", req.Engine)}
	}

	req.EngineVersion = strings.TrimSpace(req.EngineVersion)
	req.Quantization = strings.ToLower(strings.TrimSpace(req.Quantization))
	if req.Quantization != "" && !isValidQuantization(req.Quantization) {
		return RecommendRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: fmt.Sprintf("unsupported quantization %q (supported: fp32, bf16, fp16, fp8, int8, int4)", req.Quantization)}
	}

	defaultLoad := req.Objective == ObjectiveFindConfiguration
	wl, err := validateWorkload(req.Workload, defaultLoad)
	if err != nil {
		return RecommendRequest{}, err
	}
	req.Workload = wl

	if err := validateSLA(req.SLA); err != nil {
		return RecommendRequest{}, err
	}
	space, err := validateSearchSpace(req.SearchSpace)
	if err != nil {
		return RecommendRequest{}, err
	}
	req.SearchSpace = space

	if req.Engine == "" && (req.SearchSpace == nil || len(req.SearchSpace.Engines) == 0) {
		req.Engine = EngineVLLM
	}

	if err := validateOffload(req.Offload, candidateEngines(req)); err != nil {
		return RecommendRequest{}, err
	}
	req.Offload = cloneOffload(req.Offload)
	return req, nil
}

func validateWorkload(w WorkloadConfig, defaultConcurrency bool) (WorkloadConfig, error) {
	if w.TargetConcurrency != nil && w.TargetRequestRate != nil {
		return WorkloadConfig{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "targetConcurrency and targetRequestRate are mutually exclusive",
		}
	}
	if w.InputTokens < 0 || w.OutputTokens < 0 {
		return WorkloadConfig{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "inputTokens and outputTokens must be >= 0",
		}
	}
	if w.CachedPrefixTokens < 0 {
		return WorkloadConfig{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "cachedPrefixTokens must be >= 0",
		}
	}
	if math.IsNaN(w.RandomRangeRatio) || math.IsInf(w.RandomRangeRatio, 0) || w.RandomRangeRatio < 0 || w.RandomRangeRatio > 1 {
		return WorkloadConfig{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "randomRangeRatio must be a finite number in [0, 1]",
		}
	}
	if w.TargetConcurrency != nil && *w.TargetConcurrency <= 0 {
		return WorkloadConfig{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "targetConcurrency must be >= 1",
		}
	}
	if w.TargetRequestRate != nil && (math.IsNaN(*w.TargetRequestRate) || math.IsInf(*w.TargetRequestRate, 0) || *w.TargetRequestRate <= 0) {
		return WorkloadConfig{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "targetRequestRate must be a finite number > 0",
		}
	}

	if w.InputTokens == 0 {
		w.InputTokens = 512
	}
	if w.OutputTokens == 0 {
		w.OutputTokens = 128
	}
	if w.CachedPrefixTokens > w.InputTokens {
		return WorkloadConfig{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "cachedPrefixTokens cannot exceed inputTokens",
		}
	}
	if defaultConcurrency && w.TargetConcurrency == nil && w.TargetRequestRate == nil {
		c := 16
		w.TargetConcurrency = &c
	}
	return w, nil
}

func validateOffload(offload *OffloadConfig, engines []string) error {
	if offload == nil {
		return nil
	}
	if math.IsNaN(offload.CPUKVCacheGiB) || math.IsInf(offload.CPUKVCacheGiB, 0) || offload.CPUKVCacheGiB < 0 {
		return &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "invalid_offload_config",
			Message: "offload.cpuKvCacheGiB must be a finite number >= 0",
		}
	}
	if offload.KVCacheBytesPerToken < 0 {
		return &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "invalid_offload_config",
			Message: "offload.kvCacheBytesPerToken must be >= 0",
		}
	}
	if !offload.Enabled {
		return nil
	}
	for _, eng := range engines {
		if eng != EngineVLLM {
			return &APIError{
				Status:  http.StatusUnprocessableEntity,
				Code:    "invalid_offload_config",
				Message: fmt.Sprintf("CPU KV-cache offload requires engine \"vllm\", got %q", eng),
			}
		}
	}
	if !offload.PrefixCachingEnabled {
		return &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "invalid_offload_config",
			Message: "offload.prefixCachingEnabled must be true when offload is enabled",
		}
	}
	if offload.CPUKVCacheGiB <= 0 {
		return &APIError{
			Status:  http.StatusUnprocessableEntity,
			Code:    "invalid_offload_config",
			Message: "offload.cpuKvCacheGiB must be > 0 when offload is enabled",
		}
	}
	return nil
}

func validateAndNormalizeRoles(preset string, flatReplicas, flatTP int, input *DeploymentRoles) (DeploymentRoles, error) {
	if input == nil || (input.Worker == nil && input.Prefill == nil && input.Decode == nil) {
		if preset == PresetDisaggregated {
			return DeploymentRoles{
				Prefill: &RoleConfig{Replicas: 1, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1},
				Decode:  &RoleConfig{Replicas: flatReplicas, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1},
			}, nil
		}
		return DeploymentRoles{
			Worker: &RoleConfig{Replicas: flatReplicas, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1},
		}, nil
	}
	if preset == PresetDisaggregated {
		if input.Worker != nil {
			return DeploymentRoles{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_roles", Message: fmt.Sprintf("roles.worker is not valid for preset %q; use roles.prefill and roles.decode", preset)}
		}
		prefill := RoleConfig{Replicas: 1, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1}
		if input.Prefill != nil {
			norm, err := normalizeRole("roles.prefill", *input.Prefill)
			if err != nil {
				return DeploymentRoles{}, err
			}
			prefill = norm
		}
		decode := RoleConfig{Replicas: flatReplicas, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1}
		if input.Decode != nil {
			norm, err := normalizeRole("roles.decode", *input.Decode)
			if err != nil {
				return DeploymentRoles{}, err
			}
			decode = norm
		}
		return DeploymentRoles{Prefill: &prefill, Decode: &decode}, nil
	}
	if input.Prefill != nil || input.Decode != nil {
		return DeploymentRoles{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_roles", Message: fmt.Sprintf("roles.prefill and roles.decode are only valid for preset %q; use roles.worker", PresetDisaggregated)}
	}
	worker := RoleConfig{Replicas: flatReplicas, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1}
	if input.Worker != nil {
		norm, err := normalizeRole("roles.worker", *input.Worker)
		if err != nil {
			return DeploymentRoles{}, err
		}
		worker = norm
	}
	return DeploymentRoles{Worker: &worker}, nil
}

func normalizeRole(roleName string, rc RoleConfig) (RoleConfig, error) {
	if rc.Replicas <= 0 {
		return RoleConfig{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_roles", Message: roleName + " replicas must be >= 1"}
	}
	if rc.TensorParallelSize <= 0 {
		return RoleConfig{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_roles", Message: roleName + " tensorParallelSize must be >= 1"}
	}
	if rc.PipelineParallelSize < 0 || rc.DataParallelSize < 0 || rc.ExpertParallelSize < 0 || rc.MaxModelLen < 0 {
		return RoleConfig{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_roles", Message: roleName + " parallelism and maxModelLen values must be >= 0"}
	}
	if rc.GPUMemoryUtilization != 0 && (math.IsNaN(rc.GPUMemoryUtilization) || math.IsInf(rc.GPUMemoryUtilization, 0) || rc.GPUMemoryUtilization <= 0 || rc.GPUMemoryUtilization > 1) {
		return RoleConfig{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_roles", Message: roleName + " gpuMemoryUtilization must be in (0, 1]"}
	}
	pp := rc.PipelineParallelSize
	if pp == 0 {
		pp = 1
	}
	dp := rc.DataParallelSize
	if dp == 0 {
		dp = 1
	}
	var args []string
	for _, a := range rc.EngineArgs {
		if trimmed := strings.TrimSpace(a); trimmed != "" {
			args = append(args, trimmed)
		}
	}
	return RoleConfig{
		Replicas:             rc.Replicas,
		TensorParallelSize:   rc.TensorParallelSize,
		PipelineParallelSize: pp,
		DataParallelSize:     dp,
		ExpertParallelSize:   rc.ExpertParallelSize,
		MaxModelLen:          rc.MaxModelLen,
		GPUMemoryUtilization: rc.GPUMemoryUtilization,
		EngineArgs:           args,
	}, nil
}

func validateSLA(sla *SLAConfig) error {
	if sla == nil {
		return nil
	}
	for name, val := range map[string]*float64{
		"ttftTargetMs": sla.TTFTTargetMs,
		"tpotTargetMs": sla.TPOTTargetMs,
		"itlTargetMs":  sla.ITLTargetMs,
		"e2eTargetMs":  sla.E2ETargetMs,
	} {
		if val != nil && (math.IsNaN(*val) || math.IsInf(*val, 0) || *val <= 0) {
			return &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_sla",
				Message: fmt.Sprintf("sla.%s must be a finite number > 0", name),
			}
		}
	}
	return nil
}

func validateSearchSpace(space *SearchSpaceConfig) (*SearchSpaceConfig, error) {
	if space == nil {
		return nil, nil
	}
	out := *space
	if out.MaxTotalGPUs < 0 || out.GPUsPerNode < 0 {
		return nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_search_space", Message: "searchSpace maxTotalGpus and gpusPerNode must be >= 0"}
	}
	if len(space.Presets) > 0 {
		out.Presets = make([]string, len(space.Presets))
		for i, p := range space.Presets {
			clean := strings.ToLower(strings.TrimSpace(p))
			if !isValidPreset(clean) {
				return nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_preset", Message: fmt.Sprintf("unsupported preset %q in searchSpace", p)}
			}
			out.Presets[i] = clean
		}
	}
	if len(space.Engines) > 0 {
		out.Engines = make([]string, len(space.Engines))
		for i, e := range space.Engines {
			clean := strings.ToLower(strings.TrimSpace(e))
			if !isValidEngine(clean) {
				return nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_engine", Message: fmt.Sprintf("unsupported engine %q in searchSpace", e)}
			}
			out.Engines[i] = clean
		}
	}
	if len(space.Quantizations) > 0 {
		out.Quantizations = make([]string, len(space.Quantizations))
		for i, q := range space.Quantizations {
			clean := strings.ToLower(strings.TrimSpace(q))
			if !isValidQuantization(clean) {
				return nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_search_space", Message: fmt.Sprintf("unsupported quantization %q in searchSpace", q)}
			}
			out.Quantizations[i] = clean
		}
	}
	for name, b := range map[string]*RoleSearchBounds{
		"worker":  space.Worker,
		"prefill": space.Prefill,
		"decode":  space.Decode,
	} {
		if err := validateRoleSearchBounds(name, b); err != nil {
			return nil, err
		}
	}
	return &out, nil
}

func validateRoleSearchBounds(name string, b *RoleSearchBounds) error {
	if b == nil {
		return nil
	}
	for field, ib := range map[string]IntBounds{
		"replicas":             b.Replicas,
		"tensorParallelSize":   b.TensorParallelSize,
		"pipelineParallelSize": b.PipelineParallelSize,
		"dataParallelSize":     b.DataParallelSize,
		"expertParallelSize":   b.ExpertParallelSize,
	} {
		if ib.Min < 0 || ib.Max < 0 {
			return &APIError{Status: http.StatusBadRequest, Code: "invalid_search_space", Message: fmt.Sprintf("searchSpace.%s.%s bounds must be >= 0", name, field)}
		}
		if ib.Min > 0 && ib.Max > 0 && ib.Min > ib.Max {
			return &APIError{Status: http.StatusBadRequest, Code: "invalid_search_space", Message: fmt.Sprintf("searchSpace.%s.%s min cannot exceed max", name, field)}
		}
	}
	return nil
}

func isValidPreset(p string) bool {
	return p == PresetAggregated || p == PresetKVRouter || p == PresetDisaggregated
}

func isValidEngine(e string) bool {
	_, ok := engineProfiles[e]
	return ok
}

func isValidQuantization(q string) bool {
	_, ok := quantProfiles[q]
	return ok
}

func cloneOffload(src *OffloadConfig) *OffloadConfig {
	if src == nil {
		return nil
	}
	cp := *src
	return &cp
}

func mustMarshalJSON(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return "{}"
	}
	return string(b)
}

func newID(prefix string) string {
	var buf [6]byte
	_, _ = rand.Read(buf[:])
	return prefix + "-" + hex.EncodeToString(buf[:])
}

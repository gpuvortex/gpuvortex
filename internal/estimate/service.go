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
	"sort"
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
	norm, defaultsApplied, err := validateRecommendRequest(req)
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

	if norm.SearchSpace == nil {
		norm.SearchSpace = &SearchSpaceConfig{}
	}
	serviceWarnings := make([]string, 0)
	userSpecifiedMaxGPUs := norm.SearchSpace.MaxTotalGPUs > 0
	if !userSpecifiedMaxGPUs {
		norm.SearchSpace.MaxTotalGPUs = DefaultMaxTotalGPUs
	}
	healthyGPUs, clusterKnown, clusterWarn := s.resolveClusterHealthyGPUs(runCtx, norm.ClusterID)
	if clusterWarn != "" {
		serviceWarnings = append(serviceWarnings, clusterWarn)
	}
	clusterCapacityCapped := false
	if clusterKnown && healthyGPUs > 0 && norm.SearchSpace.MaxTotalGPUs > healthyGPUs {
		prev := norm.SearchSpace.MaxTotalGPUs
		norm.SearchSpace.MaxTotalGPUs = healthyGPUs
		clusterCapacityCapped = true
		if userSpecifiedMaxGPUs {
			defaultsApplied = append(defaultsApplied, fmt.Sprintf("searchSpace.maxTotalGpus=%d (capped from %d to cluster %s healthy allocatable GPUs)", healthyGPUs, prev, norm.ClusterID))
		} else {
			defaultsApplied = append(defaultsApplied, fmt.Sprintf("searchSpace.maxTotalGpus=%d (synthetic default %d capped to cluster %s healthy allocatable GPUs)", healthyGPUs, DefaultMaxTotalGPUs, norm.ClusterID))
		}
		serviceWarnings = append(serviceWarnings, fmt.Sprintf("searchSpace.maxTotalGpus capped to %d healthy allocatable GPUs on cluster %s", healthyGPUs, norm.ClusterID))
	} else if !userSpecifiedMaxGPUs {
		defaultsApplied = append(defaultsApplied, fmt.Sprintf("searchSpace.maxTotalGpus=%d (synthetic default, not observed cluster capacity)", DefaultMaxTotalGPUs))
	}

	reqJSON := mustMarshalJSON(norm)
	resp, callErr := s.provider.Recommend(runCtx, norm)
	if callErr != nil {
		return RecommendResponse{}, s.handleProviderError(ctx, RunKindRecommend, norm.ClusterID, norm.Model, norm.EngineVersion, reqJSON, callErr)
	}

	if resp.RuntimeProfile == "" {
		resp.RuntimeProfile = RuntimeProfileEngineReplayV1
	}
	resp.Model = firstNonEmpty(resp.Model, norm.Model)
	resp.GPUSku = firstNonEmpty(resp.GPUSku, norm.GPUSku, defaultGPUSku)
	resp.Objective = firstNonEmpty(resp.Objective, norm.Objective)
	resp.Strategy = firstNonEmpty(resp.Strategy, norm.Strategy)

	excluded := append([]ExcludedCandidateSummary(nil), resp.ExcludedCandidates...)
	validCandidates := make([]RecommendationCandidate, 0, len(resp.Candidates))
	for _, rawCand := range resp.Candidates {
		cand := normalizeCandidateFields(rawCand)
		ok, reason := validateCandidateAgainstSearchSpace(cand, norm)
		if !ok {
			excluded = append(excluded, ExcludedCandidateSummary{
				Preset:    cand.Preset,
				Engine:    cand.Engine,
				TotalGPUs: maxInt(cand.TotalGPUs, totalGPUsForRoles(cand.Preset, cand.Roles)),
				Reason:    reason,
			})
			continue
		}
		cand.TotalGPUs = maxInt(cand.TotalGPUs, totalGPUsForRoles(cand.Preset, cand.Roles))
		cand.Offload = cloneOffload(cand.Offload)

		if norm.ValidateAdaptations && (cand.CapacityAdapted || clusterCapacityCapped) {
			rolesCopy := cloneRoles(cand.Roles)
			replayReq := ReplayRequest{
				ClusterID:           norm.ClusterID,
				Model:               norm.Model,
				GPUSku:              firstNonEmpty(norm.GPUSku, resp.GPUSku),
				GPUMemoryGiB:        norm.GPUMemoryGiB,
				ModelParamsBillions: norm.ModelParamsBillions,
				Preset:              cand.Preset,
				Engine:              cand.Engine,
				EngineVersion:       cand.EngineVersion,
				Quantization:        cand.Quantization,
				Roles:               &rolesCopy,
				Workload:            norm.Workload,
				Offload:             cloneOffload(cand.Offload),
			}
			replayResp, rErr := s.provider.Replay(runCtx, replayReq)
			if rErr != nil {
				if errors.Is(rErr, ErrProviderUnavailable) ||
					errors.Is(rErr, context.Canceled) ||
					errors.Is(rErr, context.DeadlineExceeded) ||
					errors.Is(ctx.Err(), context.Canceled) {
					return RecommendResponse{}, s.handleProviderError(ctx, RunKindRecommend, norm.ClusterID, norm.Model, norm.EngineVersion, reqJSON, rErr)
				}
				excluded = append(excluded, ExcludedCandidateSummary{
					Preset:    cand.Preset,
					Engine:    cand.Engine,
					TotalGPUs: cand.TotalGPUs,
					Reason:    "adaptation replay validation failed: " + redact.Sanitize(rErr.Error()),
				})
				continue
			}
			replayedMetrics := PredictedMetrics{
				TTFTMs:                 replayResp.TTFTMs,
				TPOTMs:                 replayResp.TPOTMs,
				ITLMs:                  replayResp.ITLMs,
				E2EMs:                  replayResp.E2EMs,
				ThroughputTokensPerSec: replayResp.ThroughputTokensPerSec,
				RequestRateRps:         replayResp.RequestRateRps,
				PrefixCacheReusedRatio: replayResp.PrefixCacheReusedRatio,
				RequestAccounting:      replayResp.RequestAccounting,
			}
			if hasInvalidMetrics(replayedMetrics) {
				excluded = append(excluded, ExcludedCandidateSummary{
					Preset:    cand.Preset,
					Engine:    cand.Engine,
					TotalGPUs: cand.TotalGPUs,
					Reason:    "adaptation replay returned non-finite metrics",
				})
				continue
			}
			replayedGPUs := replayResp.TotalGPUs
			if replayedGPUs <= 0 {
				replayedGPUs = cand.TotalGPUs
			}
			if norm.SearchSpace.MaxTotalGPUs > 0 && replayedGPUs > norm.SearchSpace.MaxTotalGPUs {
				excluded = append(excluded, ExcludedCandidateSummary{
					Preset:    cand.Preset,
					Engine:    cand.Engine,
					TotalGPUs: replayedGPUs,
					Reason:    fmt.Sprintf("adaptation replay totalGpus=%d exceeds maxTotalGpus=%d", replayedGPUs, norm.SearchSpace.MaxTotalGPUs),
				})
				continue
			}
			replayedSLAMet := evaluateSLA(replayedMetrics, norm.SLA)
			if norm.SLA != nil && !replayedSLAMet {
				excluded = append(excluded, ExcludedCandidateSummary{
					Preset:    cand.Preset,
					Engine:    cand.Engine,
					TotalGPUs: replayedGPUs,
					Reason:    fmt.Sprintf("adaptation replay violated SLA (%s)", firstViolatedSLA(replayedMetrics, norm.SLA)),
				})
				continue
			}
			cand.PredictedMetrics = replayedMetrics
			cand.TotalGPUs = replayedGPUs
			cand.SLAMet = replayedSLAMet
			cand.Score = 0
			cand.Notes = append(append([]string(nil), cand.Notes...), "replay-verified adapted topology")
			if ok, reason := validateCandidateAgainstSearchSpace(cand, norm); !ok {
				excluded = append(excluded, ExcludedCandidateSummary{
					Preset:    cand.Preset,
					Engine:    cand.Engine,
					TotalGPUs: cand.TotalGPUs,
					Reason:    "post-replay validation failed: " + reason,
				})
				continue
			}
		}

		cand.ScoreSource = ScoreSourceAISimulate
		cand.EstablishedOptimizations = deriveEstablishedOptimizations(cand)
		validCandidates = append(validCandidates, cand)
	}

	maxCandidates := norm.MaxCandidates
	if maxCandidates <= 0 {
		maxCandidates = defaultMaxCandidates
	}
	if maxCandidates > maxAllowedCandidates {
		maxCandidates = maxAllowedCandidates
	}

	needsScoring := false
	for _, c := range validCandidates {
		if !(c.Score > 0) || math.IsNaN(c.Score) || math.IsInf(c.Score, 0) {
			needsScoring = true
			break
		}
	}
	if needsScoring && len(validCandidates) > 0 {
		computeCandidateScores(validCandidates, norm.Strategy, norm.Objective)
	}

	resp.Candidates = finalizeCandidates(validCandidates, norm.Strategy, norm.Objective, maxCandidates, norm.JointSearch)
	if resp.Candidates == nil {
		resp.Candidates = []RecommendationCandidate{}
	}
	resp.ExcludedCandidates = excluded
	resp.DefaultsApplied = dedupeStrings(append(defaultsApplied, resp.DefaultsApplied...))

	warnings := make([]string, 0, len(serviceWarnings)+len(resp.Warnings)+1)
	warnings = append(warnings, serviceWarnings...)
	warnings = append(warnings, resp.Warnings...)
	if len(resp.Candidates) == 0 {
		warnings = append(warnings, "zero candidates satisfied the requested search space and constraints; no synthetic fallback or draft was fabricated")
	}
	resp.Warnings = dedupeStrings(warnings)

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

func (s *Service) resolveClusterHealthyGPUs(ctx context.Context, clusterID string) (int, bool, string) {
	if clusterID == "" || s.store == nil {
		return 0, false, ""
	}
	cls, ok, err := s.store.GetCluster(ctx, clusterID)
	if err != nil || !ok {
		return 0, false, ""
	}
	allocatable := 0
	for _, g := range cls.GPUs {
		if g.AllocatableGPUs > 0 {
			allocatable += g.AllocatableGPUs
		}
	}
	if cls.NodeSummary.TotalNodes > 0 {
		healthyNodes := cls.NodeSummary.ReadyNodes
		if cls.NodeSummary.SchedulableNodes < healthyNodes {
			healthyNodes = cls.NodeSummary.SchedulableNodes
		}
		if healthyNodes <= 0 {
			return 0, true, fmt.Sprintf("cluster %s reports 0 healthy schedulable nodes", clusterID)
		}
		if healthyNodes < cls.NodeSummary.TotalNodes && allocatable > 0 {
			healthy := (allocatable * healthyNodes) / cls.NodeSummary.TotalNodes
			if healthy > 0 {
				return healthy, true, ""
			}
			return 0, true, fmt.Sprintf("cluster %s reports 0 healthy allocatable GPUs after scaling by %d/%d healthy nodes", clusterID, healthyNodes, cls.NodeSummary.TotalNodes)
		}
	}
	if allocatable <= 0 {
		return 0, true, fmt.Sprintf("cluster %s reports 0 healthy allocatable GPUs", clusterID)
	}
	return allocatable, true, ""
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
		return SupportRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_preset", Message: fmt.Sprintf("unsupported preset %q (supported: dynamo-agg, dynamo-disagg, dynamo-kv-router, dynamo-wide-ep)", req.Preset)}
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
		return ReplayRequest{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_preset", Message: fmt.Sprintf("unsupported preset %q (supported: dynamo-agg, dynamo-disagg, dynamo-kv-router, dynamo-wide-ep)", req.Preset)}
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

	wl, _, err := validateWorkload(req.Workload, true)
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

func validateRecommendRequest(req RecommendRequest) (RecommendRequest, []string, error) {
	req.ClusterID = strings.TrimSpace(req.ClusterID)
	req.Model = strings.TrimSpace(req.Model)
	if req.Model == "" {
		return RecommendRequest{}, nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "model is required"}
	}
	if req.GPUMemoryGiB < 0 || math.IsNaN(req.GPUMemoryGiB) || math.IsInf(req.GPUMemoryGiB, 0) {
		return RecommendRequest{}, nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "gpuMemoryGiB must be a finite number >= 0"}
	}
	if req.ModelParamsBillions < 0 || math.IsNaN(req.ModelParamsBillions) || math.IsInf(req.ModelParamsBillions, 0) {
		return RecommendRequest{}, nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "modelParamsBillions must be a finite number >= 0"}
	}
	if req.MaxCandidates < 0 {
		return RecommendRequest{}, nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: "maxCandidates must be >= 0"}
	}

	req.GPUSku = strings.TrimSpace(req.GPUSku)
	req.Objective = strings.ToLower(strings.TrimSpace(req.Objective))
	if req.Objective == "" {
		req.Objective = ObjectiveFindConfiguration
	} else if req.Objective != ObjectiveFindConfiguration && req.Objective != ObjectiveFindCapacity {
		return RecommendRequest{}, nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_objective", Message: fmt.Sprintf("unsupported objective %q (supported: find_configuration, find_capacity)", req.Objective)}
	}

	req.Strategy = strings.ToLower(strings.TrimSpace(req.Strategy))
	if req.Strategy == "" {
		req.Strategy = StrategyPareto
	} else if !isValidStrategy(req.Strategy) {
		return RecommendRequest{}, nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_strategy", Message: fmt.Sprintf("unsupported strategy %q (supported: pareto, min_gpus, throughput_per_gpu, e2e_latency, throughput)", req.Strategy)}
	}

	req.Preset = strings.ToLower(strings.TrimSpace(req.Preset))
	if req.Preset != "" && !isValidPreset(req.Preset) {
		return RecommendRequest{}, nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_preset", Message: fmt.Sprintf("unsupported preset %q (supported: dynamo-agg, dynamo-disagg, dynamo-kv-router, dynamo-wide-ep)", req.Preset)}
	}

	req.Engine = strings.ToLower(strings.TrimSpace(req.Engine))
	if req.Engine != "" && !isValidEngine(req.Engine) {
		return RecommendRequest{}, nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_engine", Message: fmt.Sprintf("unsupported engine %q (supported: vllm, sglang, trtllm)", req.Engine)}
	}

	req.EngineVersion = strings.TrimSpace(req.EngineVersion)
	req.Quantization = strings.ToLower(strings.TrimSpace(req.Quantization))
	if req.Quantization != "" && !isValidQuantization(req.Quantization) {
		return RecommendRequest{}, nil, &APIError{Status: http.StatusBadRequest, Code: "invalid_request", Message: fmt.Sprintf("unsupported quantization %q (supported: fp32, bf16, fp16, fp8, int8, int4)", req.Quantization)}
	}

	wl, defaultsApplied, err := validateWorkload(req.Workload, true)
	if err != nil {
		return RecommendRequest{}, nil, err
	}
	req.Workload = wl

	if err := validateSLA(req.SLA); err != nil {
		return RecommendRequest{}, nil, err
	}
	space, err := validateSearchSpace(req.SearchSpace)
	if err != nil {
		return RecommendRequest{}, nil, err
	}
	req.SearchSpace = space

	if req.Engine == "" && (req.SearchSpace == nil || len(req.SearchSpace.Engines) == 0) {
		req.Engine = EngineVLLM
	}

	if err := validateOffload(req.Offload, candidateEngines(req)); err != nil {
		return RecommendRequest{}, nil, err
	}
	req.Offload = cloneOffload(req.Offload)
	return req, defaultsApplied, nil
}

func validateWorkload(w WorkloadConfig, defaultConcurrency bool) (WorkloadConfig, []string, error) {
	if w.TargetConcurrency != nil && w.TargetRequestRate != nil {
		return WorkloadConfig{}, nil, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "targetConcurrency and targetRequestRate are mutually exclusive",
		}
	}
	if w.InputTokens < 0 || w.OutputTokens < 0 {
		return WorkloadConfig{}, nil, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "inputTokens and outputTokens must be >= 0",
		}
	}
	if w.CachedPrefixTokens < 0 {
		return WorkloadConfig{}, nil, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "cachedPrefixTokens must be >= 0",
		}
	}
	if math.IsNaN(w.RandomRangeRatio) || math.IsInf(w.RandomRangeRatio, 0) || w.RandomRangeRatio < 0 || w.RandomRangeRatio > 1 {
		return WorkloadConfig{}, nil, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "randomRangeRatio must be a finite number in [0, 1]",
		}
	}
	if w.TargetConcurrency != nil && *w.TargetConcurrency <= 0 {
		return WorkloadConfig{}, nil, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "targetConcurrency must be >= 1",
		}
	}
	if w.TargetRequestRate != nil && (math.IsNaN(*w.TargetRequestRate) || math.IsInf(*w.TargetRequestRate, 0) || *w.TargetRequestRate <= 0) {
		return WorkloadConfig{}, nil, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "targetRequestRate must be a finite number > 0",
		}
	}

	var defaults []string
	if w.InputTokens == 0 {
		w.InputTokens = DefaultInputTokens
		defaults = append(defaults, fmt.Sprintf("workload.inputTokens=%d (synthetic default, not observed traffic)", DefaultInputTokens))
	}
	if w.OutputTokens == 0 {
		w.OutputTokens = DefaultOutputTokens
		defaults = append(defaults, fmt.Sprintf("workload.outputTokens=%d (synthetic default, not observed traffic)", DefaultOutputTokens))
	}
	if w.CachedPrefixTokens == 0 {
		w.CachedPrefixTokens = DefaultCachedPrefixTokens
		defaults = append(defaults, fmt.Sprintf("workload.cachedPrefixTokens=%d (synthetic default, not observed traffic)", DefaultCachedPrefixTokens))
	}
	if w.CachedPrefixTokens > w.InputTokens {
		return WorkloadConfig{}, nil, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_workload",
			Message: "cachedPrefixTokens cannot exceed inputTokens",
		}
	}
	if defaultConcurrency && w.TargetConcurrency == nil && w.TargetRequestRate == nil {
		c := DefaultTargetConcurrency
		w.TargetConcurrency = &c
		defaults = append(defaults, fmt.Sprintf("workload.targetConcurrency=%d (synthetic default, not observed traffic)", DefaultTargetConcurrency))
	}
	return w, defaults, nil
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
		worker := RoleConfig{Replicas: flatReplicas, TensorParallelSize: flatTP, PipelineParallelSize: 1, DataParallelSize: 1}
		if preset == PresetWideEP {
			worker.ExpertParallelSize = worker.TensorParallelSize * worker.DataParallelSize
		}
		return DeploymentRoles{
			Worker: &worker,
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
	if preset == PresetWideEP && worker.ExpertParallelSize == 0 {
		worker.ExpertParallelSize = worker.TensorParallelSize * worker.DataParallelSize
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
	backend := strings.ToLower(strings.TrimSpace(rc.WideEPBackend))
	if backend != "" && backend != "deepep" && backend != "nccl" {
		return RoleConfig{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_roles", Message: fmt.Sprintf("%s wideEpBackend %q is unsupported (allowed: deepep, nccl)", roleName, rc.WideEPBackend)}
	}
	if rc.WideEPNumSlots < 0 {
		return RoleConfig{}, &APIError{Status: http.StatusBadRequest, Code: "invalid_roles", Message: roleName + " wideEpNumSlots must be >= 0"}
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
		DPAttention:          rc.DPAttention,
		WideEPBackend:        backend,
		WideEPNumSlots:       rc.WideEPNumSlots,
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

func isValidStrategy(s string) bool {
	switch s {
	case StrategyPareto, StrategyMinGPUs, StrategyThroughputPerGPU, StrategyE2ELatency, StrategyThroughput:
		return true
	default:
		return false
	}
}

func isValidPreset(p string) bool {
	return p == PresetAggregated || p == PresetKVRouter || p == PresetDisaggregated || p == PresetWideEP
}

func isValidEngine(e string) bool {
	_, ok := engineProfiles[e]
	return ok
}

func isValidQuantization(q string) bool {
	_, ok := quantProfiles[q]
	return ok
}

func normalizeCandidateFields(c RecommendationCandidate) RecommendationCandidate {
	c.Preset = strings.ToLower(strings.TrimSpace(c.Preset))
	c.Engine = strings.ToLower(strings.TrimSpace(c.Engine))
	c.Quantization = strings.ToLower(strings.TrimSpace(c.Quantization))
	c.EngineVersion = strings.TrimSpace(c.EngineVersion)
	return c
}

func validateCandidateAgainstSearchSpace(cand RecommendationCandidate, req RecommendRequest) (bool, string) {
	if !isValidPreset(cand.Preset) {
		return false, fmt.Sprintf("invalid preset %q", cand.Preset)
	}
	if req.SearchSpace != nil && len(req.SearchSpace.Presets) > 0 {
		if !containsString(req.SearchSpace.Presets, cand.Preset) {
			return false, fmt.Sprintf("preset %q is outside searchSpace.presets", cand.Preset)
		}
	} else if cand.Preset == PresetWideEP && req.Preset != PresetWideEP {
		return false, "preset \"dynamo-wide-ep\" requires explicit opt-in via preset or searchSpace.presets"
	} else if !req.JointSearch && req.Preset != "" && cand.Preset != req.Preset {
		return false, fmt.Sprintf("preset %q does not match requested preset %q", cand.Preset, req.Preset)
	}

	if !isValidEngine(cand.Engine) {
		return false, fmt.Sprintf("invalid engine %q", cand.Engine)
	}
	if req.SearchSpace != nil && len(req.SearchSpace.Engines) > 0 {
		if !containsString(req.SearchSpace.Engines, cand.Engine) {
			return false, fmt.Sprintf("engine %q is outside searchSpace.engines", cand.Engine)
		}
	} else if req.Engine != "" && cand.Engine != req.Engine {
		return false, fmt.Sprintf("engine %q does not match requested engine %q", cand.Engine, req.Engine)
	}

	if cand.Quantization != "" {
		if !isValidQuantization(cand.Quantization) {
			return false, fmt.Sprintf("invalid quantization %q", cand.Quantization)
		}
		if req.SearchSpace != nil && len(req.SearchSpace.Quantizations) > 0 {
			if !containsString(req.SearchSpace.Quantizations, cand.Quantization) {
				return false, fmt.Sprintf("quantization %q is outside searchSpace.quantizations", cand.Quantization)
			}
		} else if req.Quantization != "" && cand.Quantization != req.Quantization {
			return false, fmt.Sprintf("quantization %q does not match requested quantization %q", cand.Quantization, req.Quantization)
		}
	}

	var gpusPerNode, maxTotalGPUs int
	var workerBounds, prefillBounds, decodeBounds *RoleSearchBounds
	if req.SearchSpace != nil {
		gpusPerNode = req.SearchSpace.GPUsPerNode
		maxTotalGPUs = req.SearchSpace.MaxTotalGPUs
		workerBounds = req.SearchSpace.Worker
		prefillBounds = req.SearchSpace.Prefill
		decodeBounds = req.SearchSpace.Decode
	}

	if cand.Preset == PresetDisaggregated {
		if cand.Roles.Worker != nil || cand.Roles.Prefill == nil || cand.Roles.Decode == nil {
			return false, "dynamo-disagg requires prefill and decode roles without worker role"
		}
		if ok, reason := checkRoleBounds("prefill", cand.Roles.Prefill, prefillBounds, gpusPerNode); !ok {
			return false, reason
		}
		if ok, reason := checkRoleBounds("decode", cand.Roles.Decode, decodeBounds, gpusPerNode); !ok {
			return false, reason
		}
	} else {
		if cand.Roles.Prefill != nil || cand.Roles.Decode != nil || cand.Roles.Worker == nil {
			return false, fmt.Sprintf("%s requires worker role without prefill/decode roles", cand.Preset)
		}
		if ok, reason := checkRoleBounds("worker", cand.Roles.Worker, workerBounds, gpusPerNode); !ok {
			return false, reason
		}
	}

	effectiveTotal := maxInt(cand.TotalGPUs, totalGPUsForRoles(cand.Preset, cand.Roles))
	if effectiveTotal <= 0 {
		return false, "totalGpus must be > 0"
	}
	if maxTotalGPUs > 0 && effectiveTotal > maxTotalGPUs {
		return false, fmt.Sprintf("totalGpus=%d exceeds maxTotalGpus=%d", effectiveTotal, maxTotalGPUs)
	}

	if cand.Offload != nil {
		if math.IsNaN(cand.Offload.CPUKVCacheGiB) || math.IsInf(cand.Offload.CPUKVCacheGiB, 0) || cand.Offload.CPUKVCacheGiB < 0 {
			return false, "offload.cpuKvCacheGiB must be a finite number >= 0"
		}
		if cand.Offload.KVCacheBytesPerToken < 0 {
			return false, "offload.kvCacheBytesPerToken must be >= 0"
		}
		if cand.Offload.Enabled {
			if req.Offload != nil && !req.Offload.Enabled {
				return false, "offload was explicitly disabled in request"
			}
			if cand.Engine != EngineVLLM {
				return false, fmt.Sprintf("CPU KV-cache offload requires engine \"vllm\", got %q", cand.Engine)
			}
			if !cand.Offload.PrefixCachingEnabled {
				return false, "CPU KV-cache offload requires prefixCachingEnabled=true"
			}
			if cand.Offload.CPUKVCacheGiB <= 0 {
				return false, "CPU KV-cache offload requires cpuKvCacheGiB > 0"
			}
		}
	}

	if hasInvalidMetrics(cand.PredictedMetrics) {
		return false, "predictedMetrics contains non-finite values"
	}
	return true, ""
}

func checkRoleBounds(roleName string, rc *RoleConfig, bounds *RoleSearchBounds, gpusPerNode int) (bool, string) {
	if rc == nil {
		return false, fmt.Sprintf("missing %s role", roleName)
	}
	if rc.Replicas < 1 {
		return false, fmt.Sprintf("%s.replicas=%d must be >= 1", roleName, rc.Replicas)
	}
	if rc.TensorParallelSize < 1 {
		return false, fmt.Sprintf("%s.tensorParallelSize=%d must be >= 1", roleName, rc.TensorParallelSize)
	}
	if rc.PipelineParallelSize < 0 || rc.DataParallelSize < 0 || rc.ExpertParallelSize < 0 {
		return false, fmt.Sprintf("%s parallelism values must be >= 0", roleName)
	}
	if gpusPerNode > 0 && rc.TensorParallelSize > gpusPerNode {
		return false, fmt.Sprintf("%s.tensorParallelSize=%d exceeds gpusPerNode=%d", roleName, rc.TensorParallelSize, gpusPerNode)
	}
	if bounds == nil {
		return true, ""
	}
	pp := defaultMinOne(rc.PipelineParallelSize)
	dp := defaultMinOne(rc.DataParallelSize)
	ep := rc.ExpertParallelSize
	for _, check := range []struct {
		field string
		val   int
		b     IntBounds
	}{
		{"replicas", rc.Replicas, bounds.Replicas},
		{"tensorParallelSize", rc.TensorParallelSize, bounds.TensorParallelSize},
		{"pipelineParallelSize", pp, bounds.PipelineParallelSize},
		{"dataParallelSize", dp, bounds.DataParallelSize},
		{"expertParallelSize", ep, bounds.ExpertParallelSize},
	} {
		if check.b.Min > 0 && check.val < check.b.Min {
			return false, fmt.Sprintf("%s.%s=%d is below min=%d", roleName, check.field, check.val, check.b.Min)
		}
		if check.b.Max > 0 && check.val > check.b.Max {
			return false, fmt.Sprintf("%s.%s=%d exceeds max=%d", roleName, check.field, check.val, check.b.Max)
		}
	}
	return true, ""
}

func hasInvalidMetrics(m PredictedMetrics) bool {
	for _, v := range []float64{
		m.TTFTMs,
		m.TPOTMs,
		m.ITLMs,
		m.E2EMs,
		m.ThroughputTokensPerSec,
		m.RequestRateRps,
		m.PrefixCacheReusedRatio,
	} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return true
		}
	}
	return false
}

func totalGPUsForRoles(preset string, roles DeploymentRoles) int {
	if preset == PresetDisaggregated {
		if roles.Prefill == nil || roles.Decode == nil {
			return 0
		}
		return maxInt(roles.Prefill.Replicas, 1)*roleGPUs(roles.Prefill) +
			maxInt(roles.Decode.Replicas, 1)*roleGPUs(roles.Decode)
	}
	if roles.Worker == nil {
		return 0
	}
	return maxInt(roles.Worker.Replicas, 1) * roleGPUs(roles.Worker)
}

func deriveEstablishedOptimizations(cand RecommendationCandidate) []string {
	set := make(map[string]struct{})
	hasOffload := cand.Offload != nil &&
		cand.Offload.Enabled &&
		cand.Engine == EngineVLLM &&
		cand.Offload.PrefixCachingEnabled &&
		!math.IsNaN(cand.Offload.CPUKVCacheGiB) &&
		!math.IsInf(cand.Offload.CPUKVCacheGiB, 0) &&
		cand.Offload.CPUKVCacheGiB > 0
	hasPrefixCaching := cand.Offload != nil && cand.Offload.PrefixCachingEnabled

	if cand.Preset == PresetKVRouter {
		set["kv_aware_routing"] = struct{}{}
	}
	if cand.Preset == PresetDisaggregated {
		set["disaggregated_prefill_decode"] = struct{}{}
	}
	if hasOffload {
		set["prefix_caching"] = struct{}{}
		set["cpu_kv_offload"] = struct{}{}
	} else if hasPrefixCaching {
		set["prefix_caching"] = struct{}{}
	}
	switch cand.Quantization {
	case "fp8", "int8", "int4":
		set["quantization_"+cand.Quantization] = struct{}{}
	}
	hasEP, hasDP := false, false
	for _, r := range []*RoleConfig{cand.Roles.Worker, cand.Roles.Prefill, cand.Roles.Decode} {
		if r == nil {
			continue
		}
		if r.ExpertParallelSize > 1 {
			hasEP = true
		}
		if r.DataParallelSize > 1 {
			hasDP = true
		}
	}
	if hasEP {
		set["expert_parallelism"] = struct{}{}
	}
	if hasDP {
		set["data_parallelism"] = struct{}{}
	}

	for _, raw := range cand.EstablishedOptimizations {
		opt := strings.ToLower(strings.TrimSpace(raw))
		if opt == "" {
			continue
		}
		switch opt {
		case "cpu_kv_offload":
			if !hasOffload {
				continue
			}
		case "prefix_caching":
			if !hasPrefixCaching && !hasOffload {
				continue
			}
		case "disaggregated_prefill_decode":
			if cand.Preset != PresetDisaggregated {
				continue
			}
		case "kv_aware_routing":
			if cand.Preset != PresetKVRouter {
				continue
			}
		case "expert_parallelism":
			if !hasEP {
				continue
			}
		case "data_parallelism":
			if !hasDP {
				continue
			}
		}
		if strings.HasPrefix(opt, "quantization_") && opt != "quantization_"+cand.Quantization {
			continue
		}
		set[opt] = struct{}{}
	}

	if len(set) == 0 {
		return nil
	}
	out := make([]string, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func cloneRoles(src DeploymentRoles) DeploymentRoles {
	var out DeploymentRoles
	if src.Worker != nil {
		cp := *src.Worker
		if len(src.Worker.EngineArgs) > 0 {
			cp.EngineArgs = append([]string(nil), src.Worker.EngineArgs...)
		}
		out.Worker = &cp
	}
	if src.Prefill != nil {
		cp := *src.Prefill
		if len(src.Prefill.EngineArgs) > 0 {
			cp.EngineArgs = append([]string(nil), src.Prefill.EngineArgs...)
		}
		out.Prefill = &cp
	}
	if src.Decode != nil {
		cp := *src.Decode
		if len(src.Decode.EngineArgs) > 0 {
			cp.EngineArgs = append([]string(nil), src.Decode.EngineArgs...)
		}
		out.Decode = &cp
	}
	return out
}

func cloneOffload(src *OffloadConfig) *OffloadConfig {
	if src == nil {
		return nil
	}
	cp := *src
	return &cp
}

func containsString(items []string, target string) bool {
	for _, item := range items {
		if item == target {
			return true
		}
	}
	return false
}

func dedupeStrings(items []string) []string {
	if len(items) == 0 {
		return []string{}
	}
	seen := make(map[string]struct{}, len(items))
	out := make([]string, 0, len(items))
	for _, item := range items {
		trimmed := strings.TrimSpace(item)
		if trimmed == "" {
			continue
		}
		if _, exists := seen[trimmed]; exists {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	return out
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

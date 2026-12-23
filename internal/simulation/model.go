// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import "github.com/gpuvortex/gpuvortex/internal/store"

// Simulation lifecycle status constants.
const (
	StatusPending   = "pending"
	StatusStarting  = "starting"
	StatusRunning   = "running"
	StatusSucceeded = "succeeded"
	StatusFailed    = "failed"
	StatusStopped   = "stopped"
)

// Shared persistence types aliased to avoid duplication across packages.
type SimulationConfig = store.SimulationConfig
type ClientMetrics = store.ClientMetrics
type SimulationRunRecord = store.SimulationRun

// TraceDataset describes a built-in deterministic workload trace profile for AIPerf benchmarking.
type TraceDataset struct {
	ID                   string  `json:"id"`
	Name                 string  `json:"name"`
	Description          string  `json:"description"`
	Category             string  `json:"category"`
	InputTokensMean      int     `json:"inputTokensMean"`
	InputTokensStdDev    int     `json:"inputTokensStdDev"`
	InputTokensMin       int     `json:"inputTokensMin"`
	InputTokensMax       int     `json:"inputTokensMax"`
	OutputTokensMean     int     `json:"outputTokensMean"`
	OutputTokensStdDev   int     `json:"outputTokensStdDev"`
	OutputTokensMin      int     `json:"outputTokensMin"`
	OutputTokensMax      int     `json:"outputTokensMax"`
	DefaultConcurrency   int     `json:"defaultConcurrency"`
	DefaultRequestCount  int     `json:"defaultRequestCount"`
	PrefixShareRatio     float64 `json:"prefixShareRatio"`
	StreamingRecommended bool    `json:"streamingRecommended"`
}

// CreateSimulationRequest defines the HTTP payload for POST /api/v1/simulations.
type CreateSimulationRequest struct {
	DeploymentID          string `json:"deploymentId"`
	TraceID               string `json:"traceId"`
	Concurrency           int    `json:"concurrency,omitempty"`
	RequestCount          int    `json:"requestCount,omitempty"`
	InputTokens           int    `json:"inputTokens,omitempty"`
	OutputTokens          int    `json:"outputTokens,omitempty"`
	Streaming             *bool  `json:"streaming,omitempty"`
	TargetURL             string `json:"targetUrl,omitempty"`
	StartupTimeoutSeconds int    `json:"startupTimeoutSeconds,omitempty"`
}

// APIError carries an explicit HTTP status code, machine-readable error code, optional field, and hint.
type APIError struct {
	Status  int
	Code    string
	Message string
	Field   string
	Hint    string
}

func (e *APIError) Error() string {
	return e.Message
}

func isTerminalStatus(status string) bool {
	switch status {
	case StatusSucceeded, StatusFailed, StatusStopped:
		return true
	default:
		return false
	}
}

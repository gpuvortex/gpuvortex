// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/store"
)

// StubRunner executes deterministic zero-GPU simulations in memory without writing to disk.
type StubRunner struct {
	store     store.Store
	stepDelay time.Duration

	mu     sync.Mutex
	active map[string]*activeSimulation
}

// NewStubRunner creates a StubRunner for local development and tests.
func NewStubRunner(st store.Store) *StubRunner {
	return &StubRunner{
		store:     st,
		stepDelay: 0,
		active:    make(map[string]*activeSimulation),
	}
}

// SetStepDelay configures an optional delay per lifecycle step (useful for stop-cancellation tests).
func (r *StubRunner) SetStepDelay(d time.Duration) {
	if d < 0 {
		return
	}
	r.mu.Lock()
	r.stepDelay = d
	r.mu.Unlock()
}

func (r *StubRunner) currentStepDelay() time.Duration {
	r.mu.Lock()
	d := r.stepDelay
	r.mu.Unlock()
	return d
}

// Start runs a deterministic simulation asynchronously and honors Stop promptly.
func (r *StubRunner) Start(ctx context.Context, req RunRequest) error {
	runID := req.Run.ID
	if runID == "" {
		return errors.New("simulation run id is required")
	}
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}

	runCtx, cancel := context.WithCancel(context.Background())
	entry := &activeSimulation{
		cancel: cancel,
		done:   make(chan struct{}),
	}
	r.mu.Lock()
	if _, exists := r.active[runID]; exists {
		r.mu.Unlock()
		cancel()
		return fmt.Errorf("simulation run %q is already active", runID)
	}
	r.active[runID] = entry
	r.mu.Unlock()

	go func() {
		defer func() {
			cancel()
			r.mu.Lock()
			delete(r.active, runID)
			r.mu.Unlock()
			close(entry.done)
		}()
		r.execute(runCtx, req)
	}()
	return nil
}

// Stop cancels an active stub simulation run and waits for it to transition to stopped.
func (r *StubRunner) Stop(ctx context.Context, runID string) error {
	r.mu.Lock()
	entry, ok := r.active[runID]
	r.mu.Unlock()
	if !ok {
		return nil
	}
	entry.cancel()
	if ctx == nil {
		ctx = context.Background()
	}
	select {
	case <-entry.done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Wait blocks until an active stub simulation completes (used primarily by tests).
func (r *StubRunner) Wait(ctx context.Context, runID string) error {
	r.mu.Lock()
	entry, ok := r.active[runID]
	r.mu.Unlock()
	if !ok {
		return nil
	}
	select {
	case <-entry.done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (r *StubRunner) execute(runCtx context.Context, req RunRequest) {
	run := req.Run
	delay := r.currentStepDelay()

	run.Status = StatusStarting
	run.StartedAt = time.Now().UTC().Format(time.RFC3339Nano)
	r.persist(run)

	if !sleepWithContext(runCtx, delay) {
		r.finishStopped(&run)
		return
	}

	run.Status = StatusRunning
	r.persist(run)

	if !sleepWithContext(runCtx, delay) {
		r.finishStopped(&run)
		return
	}

	metrics := ComputeDeterministicStubMetrics(req.Deployment, run.Config, req.Trace)
	run.ClientMetrics = &metrics
	run.Artifacts = []string{}
	run.Status = StatusSucceeded
	run.FailureDetail = ""
	run.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
	r.persist(run)
}

func (r *StubRunner) finishStopped(run *SimulationRunRecord) {
	run.Status = StatusStopped
	run.FailureDetail = "simulation stopped by operator"
	run.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
	r.persist(*run)
}

func (r *StubRunner) persist(run SimulationRunRecord) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, _ = r.store.UpdateSimulationRun(ctx, run)
}

func sleepWithContext(ctx context.Context, d time.Duration) bool {
	if ctx.Err() != nil {
		return false
	}
	if d <= 0 {
		return true
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

// ComputeDeterministicStubMetrics produces plausible, deterministic client-side metrics scaled by
// trace token lengths, shared prefix ratio, concurrency, deployment parallelism, and Dynamo preset.
func ComputeDeterministicStubMetrics(dep store.DeploymentRecord, cfg SimulationConfig, trace TraceDataset) ClientMetrics {
	inputTokens := cfg.InputTokens
	if inputTokens <= 0 {
		inputTokens = trace.InputTokensMean
	}
	if inputTokens <= 0 {
		inputTokens = 1024
	}
	outputTokens := cfg.OutputTokens
	if outputTokens <= 0 {
		outputTokens = trace.OutputTokensMean
	}
	if outputTokens <= 0 {
		outputTokens = 256
	}
	concurrency := cfg.Concurrency
	if concurrency <= 0 {
		concurrency = trace.DefaultConcurrency
	}
	if concurrency <= 0 {
		concurrency = 8
	}
	reqCount := cfg.RequestCount
	if reqCount <= 0 {
		reqCount = trace.DefaultRequestCount
	}
	if reqCount <= 0 {
		reqCount = 32
	}

	replicas := dep.Replicas
	if replicas <= 0 {
		replicas = 1
	}
	tp := dep.TensorPar
	if tp <= 0 {
		tp = 1
	}

	// Preset scaling models Dynamo routing and prefill/decode disaggregation gains.
	ttftPresetFactor := 1.0
	tpotPresetFactor := 1.0
	prefixBenefit := 0.0
	switch dep.Preset {
	case "dynamo-kv-router":
		ttftPresetFactor = 0.86
		tpotPresetFactor = 0.96
		prefixBenefit = trace.PrefixShareRatio * 0.40
	case "dynamo-disagg":
		ttftPresetFactor = 0.72
		tpotPresetFactor = 0.78
		prefixBenefit = trace.PrefixShareRatio * 0.28
	}

	capacityFactor := math.Sqrt(float64(replicas * tp))
	effectiveInput := float64(inputTokens) * (1.0 - prefixBenefit)
	queuePressure := 1.0 + math.Max(0, float64(concurrency)/float64(replicas)-4.0)*0.045

	ttftAvg := (18.0 + (effectiveInput/1000.0)*14.5) * ttftPresetFactor * queuePressure / math.Pow(capacityFactor, 0.35)
	if !cfg.Streaming {
		ttftAvg *= 1.15
	}
	tpotAvg := (10.5 + float64(outputTokens)/1024.0*2.1 + float64(inputTokens)/16384.0*3.2) * tpotPresetFactor * (1.0 + math.Log2(float64(concurrency)+1.0)*0.05) / math.Pow(capacityFactor, 0.45)

	e2eAvg := ttftAvg + tpotAvg*float64(outputTokens)
	requestRate := float64(concurrency) / (e2eAvg / 1000.0)
	throughput := requestRate * float64(outputTokens)

	return ClientMetrics{
		TTFTAvgMs:              round2(ttftAvg),
		TTFTP95Ms:              round2(ttftAvg * 1.48),
		TTFTP99Ms:              round2(ttftAvg * 1.82),
		TPOTAvgMs:              round2(tpotAvg),
		TPOTP95Ms:              round2(tpotAvg * 1.28),
		TPOTP99Ms:              round2(tpotAvg * 1.52),
		E2EAvgMs:               round2(e2eAvg),
		E2EP95Ms:               round2(e2eAvg * 1.31),
		E2EP99Ms:               round2(e2eAvg * 1.56),
		OutputThroughputTokSec: round2(throughput),
		RequestRateRps:         round2(requestRate),
		CompletedRequests:      reqCount,
		FailedRequests:         0,
		ErrorRate:              0,
	}
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}

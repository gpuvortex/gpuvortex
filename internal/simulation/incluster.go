// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

const (
	defaultRunnerCleanupTimeout = 30 * time.Second
	defaultRunnerPollInterval   = 250 * time.Millisecond
	aiperfArtifactDirInPod      = "/tmp/aiperf-artifacts"
)

// InClusterOptions configures InClusterRunner behavior.
type InClusterOptions struct {
	AIPerfImage           string
	DefaultStartupTimeout time.Duration
	DataDir               string
	PollInterval          time.Duration
	CleanupTimeout        time.Duration
}

// InClusterRunner launches ephemeral AIPerf 0.14.0 runner Pods inside the target deployment namespace.
type InClusterRunner struct {
	store          store.Store
	k8s            k8s.ClusterClient
	aiperfImage    string
	startupTimeout time.Duration
	dataDir        string
	pollInterval   time.Duration
	cleanupTimeout time.Duration

	mu     sync.Mutex
	active map[string]*activeSimulation
}

type activeSimulation struct {
	cancel context.CancelFunc
	done   chan struct{}
}

// NewInClusterRunner creates an InClusterRunner with safe defaults.
func NewInClusterRunner(st store.Store, client k8s.ClusterClient, opts InClusterOptions) *InClusterRunner {
	img := strings.TrimSpace(opts.AIPerfImage)
	if img == "" {
		img = config.DefaultAIPerfImage
	}
	timeout := opts.DefaultStartupTimeout
	if timeout <= 0 {
		timeout = config.DefaultSimulationStartupTimeoutSeconds * time.Second
	}
	dataDir := strings.TrimSpace(opts.DataDir)
	if dataDir == "" {
		dataDir = config.DefaultSimulationDataDir
	}
	poll := opts.PollInterval
	if poll <= 0 {
		poll = defaultRunnerPollInterval
	}
	cleanup := opts.CleanupTimeout
	if cleanup <= 0 {
		cleanup = defaultRunnerCleanupTimeout
	}
	return &InClusterRunner{
		store:          st,
		k8s:            client,
		aiperfImage:    img,
		startupTimeout: timeout,
		dataDir:        dataDir,
		pollInterval:   poll,
		cleanupTimeout: cleanup,
		active:         make(map[string]*activeSimulation),
	}
}

// Start launches the in-cluster runner Pod asynchronously and tracks it for cancellation and cleanup.
func (r *InClusterRunner) Start(ctx context.Context, req RunRequest) error {
	runID := strings.TrimSpace(req.Run.ID)
	if runID == "" {
		return errors.New("simulation run id is required")
	}
	baseCtx := context.Background()
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	runCtx, cancel := context.WithCancel(baseCtx)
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

// Stop cancels an active simulation run and waits briefly for its Pod cleanup defer to finish.
func (r *InClusterRunner) Stop(ctx context.Context, runID string) error {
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

// Wait blocks until an active run finishes (used primarily by tests).
func (r *InClusterRunner) Wait(ctx context.Context, runID string) error {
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

func (r *InClusterRunner) execute(runCtx context.Context, req RunRequest) {
	run := req.Run
	podName := runnerPodName(run.ID)
	ns := run.Namespace
	kubeconfig := req.Cluster.Kubeconfig
	startedAt := time.Now().UTC().Format(time.RFC3339Nano)

	run.Status = StatusStarting
	run.RunnerPodName = podName
	run.StartedAt = startedAt
	r.persistRun(run)

	startupTimeout := req.StartupTimeout
	if startupTimeout <= 0 {
		startupTimeout = r.startupTimeout
	}

	var tolerations []k8s.NodeTaint
	if preflight, err := r.k8s.CheckPlacementPreflight(runCtx, kubeconfig, k8s.PlacementPreflightRequest{
		Replicas:           1,
		TensorParallelSize: 1,
		RequireGPU:         false,
	}); err == nil {
		tolerations = k8s.FilterSafeStaticTolerations(preflight.AutoTolerations)
	}

	podReq := buildAIPerfPodRequest(podName, ns, r.aiperfImage, req, tolerations)

	// Always clean up the runner Pod using a detached bounded context even on error, timeout, or stop.
	podCreated := false
	defer func() {
		if !podCreated {
			return
		}
		cleanupCtx, cancel := context.WithTimeout(context.Background(), r.cleanupTimeout)
		defer cancel()
		_ = r.k8s.DeletePod(cleanupCtx, kubeconfig, ns, podName)
	}()

	if _, err := r.k8s.CreateRunnerPod(runCtx, kubeconfig, podReq); err != nil {
		if errors.Is(runCtx.Err(), context.Canceled) {
			r.finishStopped(&run, "stopped before runner pod creation completed")
			return
		}
		r.finishFailed(&run, "create runner pod failed: "+err.Error())
		return
	}
	podCreated = true

	if runCtx.Err() != nil {
		r.finishStopped(&run, "simulation stopped during startup")
		return
	}

	startedStatus, waitErr := r.k8s.WaitRunnerStarted(runCtx, kubeconfig, ns, podName, startupTimeout)
	if waitErr != nil {
		// Never copy artifacts if the runner container never entered Running state.
		if errors.Is(runCtx.Err(), context.Canceled) {
			r.finishStopped(&run, "simulation stopped while waiting for runner container to start")
			return
		}
		detail := strings.TrimSpace(startedStatus.FailureDetail)
		if detail == "" {
			detail = waitErr.Error()
		}
		r.finishFailed(&run, detail)
		return
	}
	if !startedStatus.RunnerContainerRunning && !(startedStatus.RunnerContainerTerminated && startedStatus.ExitCode == 0) {
		detail := strings.TrimSpace(startedStatus.FailureDetail)
		if detail == "" {
			detail = fmt.Sprintf("runner container %q never entered Running state", k8s.RunnerContainerName)
		}
		r.finishFailed(&run, detail)
		return
	}

	run.Status = StatusRunning
	r.persistRun(run)

	exitCode, failDetail, stopped := r.waitForRunnerCompletion(runCtx, kubeconfig, ns, podName, startedStatus)
	if stopped {
		r.finishStopped(&run, "simulation stopped by operator")
		return
	}
	if exitCode != 0 || failDetail != "" {
		if failDetail == "" {
			failDetail = fmt.Sprintf("runner container exited with code %d", exitCode)
		}
		r.finishFailed(&run, failDetail)
		return
	}

	dataDir := strings.TrimSpace(req.DataDir)
	if dataDir == "" {
		dataDir = r.dataDir
	}
	destDir, err := safeRunArtifactDir(dataDir, run.ID)
	if err != nil {
		r.finishFailed(&run, "invalid artifact destination directory: "+err.Error())
		return
	}
	copied, copyErr := r.k8s.CopyPodArtifacts(runCtx, kubeconfig, ns, podName, destDir)
	if copyErr != nil {
		if errors.Is(runCtx.Err(), context.Canceled) {
			r.finishStopped(&run, "simulation stopped while collecting artifacts")
			return
		}
		r.finishFailed(&run, "copy runner artifacts failed: "+copyErr.Error())
		return
	}
	if copied == nil {
		copied = []string{}
	}
	run.Artifacts = copied

	if metrics, ok := loadMetricsFromArtifacts(destDir, copied); ok {
		run.ClientMetrics = &metrics
	}

	run.Status = StatusSucceeded
	run.FailureDetail = ""
	run.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
	r.persistRun(run)
}

func (r *InClusterRunner) waitForRunnerCompletion(
	runCtx context.Context,
	kubeconfig, namespace, podName string,
	started k8s.RunnerPodStatus,
) (exitCode int32, failDetail string, stopped bool) {
	if started.RunnerContainerTerminated {
		return started.ExitCode, started.FailureDetail, false
	}

	timer := time.NewTimer(r.pollInterval)
	defer timer.Stop()

	for {
		pods, err := r.k8s.ListPods(runCtx, kubeconfig, namespace)
		if err == nil {
			for _, pod := range pods {
				if pod.Name != podName {
					continue
				}
				for _, ctr := range pod.Containers {
					if ctr.Name != k8s.RunnerContainerName {
						continue
					}
					if ctr.State == "terminated" {
						if ctr.ExitCode == 0 && ctr.Reason != "OOMKilled" && pod.Phase != "Failed" {
							return 0, "", false
						}
						detail := r.collectRuntimeFailureDetail(kubeconfig, namespace, podName, pod, ctr)
						return ctr.ExitCode, detail, false
					}
				}
				if pod.Phase == "Succeeded" {
					return 0, "", false
				}
				if pod.Phase == "Failed" {
					detail := r.collectRuntimeFailureDetail(kubeconfig, namespace, podName, pod, k8s.ContainerDiagnostic{})
					return 1, detail, false
				}
			}
		}

		select {
		case <-runCtx.Done():
			return 0, "", true
		case <-timer.C:
			timer.Reset(r.pollInterval)
		}
	}
}

func (r *InClusterRunner) collectRuntimeFailureDetail(
	kubeconfig, namespace, podName string,
	pod k8s.PodDiagnostic,
	ctr k8s.ContainerDiagnostic,
) string {
	parts := []string{fmt.Sprintf("runner pod failed (phase=%s)", pod.Phase)}
	if ctr.Reason != "" || ctr.Message != "" {
		parts = append(parts, fmt.Sprintf("container/%s %s (exitCode=%d): %s", k8s.RunnerContainerName, ctr.Reason, ctr.ExitCode, ctr.Message))
	}
	diagCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if events, err := r.k8s.ListEvents(diagCtx, kubeconfig, namespace); err == nil {
		count := 0
		for _, ev := range events {
			if ev.InvolvedName != podName {
				continue
			}
			parts = append(parts, fmt.Sprintf("event/%s %s: %s", ev.Type, ev.Reason, ev.Message))
			count++
			if count >= 3 {
				break
			}
		}
	}
	if logs, err := r.k8s.GetPodLogs(diagCtx, kubeconfig, namespace, podName, k8s.RunnerContainerName, 100, 16384); err == nil && strings.TrimSpace(logs.Content) != "" {
		parts = append(parts, strings.TrimSpace(logs.Content))
	}
	return redact.Sanitize(strings.Join(parts, "; "))
}

func (r *InClusterRunner) finishFailed(run *SimulationRunRecord, detail string) {
	run.Status = StatusFailed
	run.FailureDetail = redact.Sanitize(detail)
	run.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
	r.persistRun(*run)
}

func (r *InClusterRunner) finishStopped(run *SimulationRunRecord, reason string) {
	run.Status = StatusStopped
	run.FailureDetail = redact.Sanitize(reason)
	run.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
	r.persistRun(*run)
}

func (r *InClusterRunner) persistRun(run SimulationRunRecord) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, _ = r.store.UpdateSimulationRun(ctx, run)
}

func buildAIPerfPodRequest(podName, namespace, image string, req RunRequest, tolerations []k8s.NodeTaint) k8s.RunnerPodRequest {
	cfg := req.Run.Config
	inputMean := cfg.InputTokens
	if inputMean <= 0 {
		inputMean = req.Trace.InputTokensMean
	}
	outputMean := cfg.OutputTokens
	if outputMean <= 0 {
		outputMean = req.Trace.OutputTokensMean
	}
	inStdDev := req.Trace.InputTokensStdDev
	if inStdDev <= 0 {
		inStdDev = maxInt(1, inputMean/8)
	}
	outStdDev := req.Trace.OutputTokensStdDev
	if outStdDev <= 0 {
		outStdDev = maxInt(1, outputMean/8)
	}
	streamingFlag := "false"
	if cfg.Streaming {
		streamingFlag = "true"
	}

	env := map[string]string{
		"AIPERF_URL":                  cfg.TargetURL,
		"AIPERF_MODEL":                req.Deployment.Model,
		"AIPERF_TRACE_ID":             cfg.TraceID,
		"AIPERF_CONCURRENCY":          strconv.Itoa(cfg.Concurrency),
		"AIPERF_REQUEST_COUNT":        strconv.Itoa(cfg.RequestCount),
		"AIPERF_INPUT_TOKENS_MEAN":    strconv.Itoa(inputMean),
		"AIPERF_INPUT_TOKENS_STDDEV":  strconv.Itoa(inStdDev),
		"AIPERF_OUTPUT_TOKENS_MEAN":   strconv.Itoa(outputMean),
		"AIPERF_OUTPUT_TOKENS_STDDEV": strconv.Itoa(outStdDev),
		"AIPERF_STREAMING":            streamingFlag,
		"AIPERF_ARTIFACT_DIR":         aiperfArtifactDirInPod,
	}

	script := fmt.Sprintf(`set -eu
mkdir -p "$AIPERF_ARTIFACT_DIR"
stream_arg=""
if [ "$AIPERF_STREAMING" = "true" ]; then
  stream_arg="--streaming"
fi
aiperf profile \
  --model "$AIPERF_MODEL" \
  --endpoint-type chat \
  --url "$AIPERF_URL" \
  --concurrency "$AIPERF_CONCURRENCY" \
  --request-count "$AIPERF_REQUEST_COUNT" \
  --synthetic-input-tokens-mean "$AIPERF_INPUT_TOKENS_MEAN" \
  --synthetic-input-tokens-stddev "$AIPERF_INPUT_TOKENS_STDDEV" \
  --output-tokens-mean "$AIPERF_OUTPUT_TOKENS_MEAN" \
  --output-tokens-stddev "$AIPERF_OUTPUT_TOKENS_STDDEV" \
  --artifact-dir "$AIPERF_ARTIFACT_DIR" \
  $stream_arg
echo "%s"
tar -C "$AIPERF_ARTIFACT_DIR" -czf - . | base64 | tr -d '\n'
echo ""
echo "%s"
`, k8s.ArtifactTarGzBeginMarker, k8s.ArtifactTarGzEndMarker)

	return k8s.RunnerPodRequest{
		Name:              podName,
		Namespace:         namespace,
		Image:             image,
		Command:           []string{"sh", "-eu", "-c"},
		Args:              []string{script},
		Env:               env,
		StaticTolerations: tolerations,
		Labels: map[string]string{
			"gpuvortex.ai/simulation-id": sanitizeK8sLabel(req.Run.ID),
			"gpuvortex.ai/deployment-id": sanitizeK8sLabel(req.Deployment.ID),
		},
	}
}

func runnerPodName(runID string) string {
	cleaned := strings.ToLower(strings.TrimSpace(runID))
	var b strings.Builder
	b.WriteString("gv-sim-")
	for i := 0; i < len(cleaned); i++ {
		ch := cleaned[i]
		if (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '-' {
			b.WriteByte(ch)
		} else {
			b.WriteByte('-')
		}
	}
	name := strings.TrimRight(b.String(), "-")
	if len(name) > 63 {
		name = strings.TrimRight(name[:63], "-")
	}
	if name == "gv-sim" || name == "" {
		return "gv-sim-run"
	}
	return name
}

func sanitizeK8sLabel(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_' || ch == '.' {
			b.WriteByte(ch)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), "-_.")
	if len(out) > 63 {
		out = strings.TrimRight(out[:63], "-_.")
	}
	return out
}

func safeRunArtifactDir(baseDir, runID string) (string, error) {
	id := strings.TrimSpace(runID)
	if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, `/\`) || strings.ContainsRune(id, '\x00') {
		return "", fmt.Errorf("unsafe simulation run id %q", runID)
	}
	absBase, err := filepath.Abs(baseDir)
	if err != nil {
		return "", err
	}
	target := filepath.Join(absBase, id)
	rel, err := filepath.Rel(absBase, target)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("artifact directory escapes base dir %q", baseDir)
	}
	return target, nil
}

func loadMetricsFromArtifacts(destDir string, relFiles []string) (ClientMetrics, bool) {
	// Prefer profile_export_aiperf.json if present, then any JSON file.
	candidates := make([]string, 0, len(relFiles))
	for _, f := range relFiles {
		if filepath.Base(f) == "profile_export_aiperf.json" {
			candidates = append([]string{f}, candidates...)
			continue
		}
		if strings.HasSuffix(strings.ToLower(f), ".json") {
			candidates = append(candidates, f)
		}
	}
	for _, rel := range candidates {
		cleanRel, err := k8s.ValidateArtifactRelativePath(rel)
		if err != nil {
			continue
		}
		data, err := os.ReadFile(filepath.Join(destDir, filepath.FromSlash(cleanRel)))
		if err != nil {
			continue
		}
		if metrics, err := ParseAIPerfMetrics(data); err == nil {
			return metrics, true
		}
	}
	return ClientMetrics{}, false
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

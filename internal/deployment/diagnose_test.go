// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"strings"
	"testing"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
)

func TestBuildDiagnosticsClassificationRedactionAndBudget(t *testing.T) {
	status := k8s.DynamoDeploymentStatus{Name: "dynamo", Namespace: "gpuvortex-run-test", Phase: "degraded"}
	pods := []k8s.PodDiagnostic{
		{
			Name:  "dynamo-prefill-0",
			Role:  "prefill",
			Phase: "Pending",
			Ready: false,
			Conditions: []k8s.PodCondition{
				{Type: "PodScheduled", Status: "False", Reason: "Unschedulable", Message: "0/2 nodes available: insufficient nvidia.com/gpu token=abc123"},
			},
		},
		{
			Name:  "dynamo-decode-0",
			Role:  "decode",
			Phase: "Running",
			Ready: false,
			Containers: []k8s.ContainerDiagnostic{
				{Name: "main", State: "waiting", Reason: "CrashLoopBackOff", RestartCount: 4, Message: "last termination: OOMKilled (exit code 137) Bearer secret-token"},
				{Name: "sidecar", State: "waiting", Reason: "ImagePullBackOff", Message: "pull failed https://u:p@reg.internal/img"},
			},
		},
	}
	events := []k8s.ClusterEvent{
		{Type: "Warning", Reason: "FailedMount", InvolvedKind: "Pod", InvolvedName: "dynamo-decode-0", Count: 2, Message: "MountVolume.SetUp failed for volume model-cache"},
		{Type: "Warning", Reason: "ClaimAllocationFailed", InvolvedKind: "ResourceClaim", InvolvedName: "gpu-claim", Count: 1, Message: "DRA claim allocation denied hf_secrettoken12345"},
		{Type: "Warning", Reason: "ErrImagePull", InvolvedKind: "Pod", InvolvedName: "dynamo-decode-0", Count: 1, Message: "Failed to pull image"},
		{Type: "Warning", Reason: "BackOff", InvolvedKind: "Pod", InvolvedName: "dynamo-decode-0", Count: 3, Message: "Back-off restarting container main"},
		{Type: "Warning", Reason: "CustomPolicyViolation", InvolvedKind: "Pod", InvolvedName: "dynamo-decode-0", Count: 1, Message: "arbitrary warning event preserved"},
		{Type: "Normal", Reason: "Pulled", InvolvedKind: "Pod", InvolvedName: "dynamo-decode-0", Count: 1, Message: "normal event"},
	}

	resp := buildDiagnosticsResponse("dep-1", "test", "gpuvortex-run-test", status, pods, events, nil)
	if !resp.UntrustedText || resp.Truncated {
		t.Fatalf("expected untrustedText=true truncated=false, got %+v", resp)
	}
	if resp.TotalPods != 2 || resp.HealthyPods != 0 || resp.WarningEvents != 5 {
		t.Fatalf("unexpected counts: total=%d healthy=%d warnings=%d", resp.TotalPods, resp.HealthyPods, resp.WarningEvents)
	}

	gotCats := make(map[string]bool)
	for _, h := range resp.Highlights {
		if !h.UntrustedText {
			t.Fatalf("highlight missing untrustedText=true: %+v", h)
		}
		for _, secret := range []string{"abc123", "secret-token", "u:p@", "hf_secrettoken12345"} {
			if strings.Contains(h.Message, secret) {
				t.Fatalf("highlight leaked secret %q: %+v", secret, h)
			}
		}
		gotCats[h.Category] = true
	}
	for _, wantCat := range []string{
		DiagCategoryScheduling,
		DiagCategoryVolumeMount,
		DiagCategoryResourceClaim,
		DiagCategoryCrashBackOff,
		DiagCategoryImagePull,
		DiagCategoryWarning,
	} {
		if !gotCats[wantCat] {
			t.Fatalf("missing expected highlight category %q in %+v", wantCat, gotCats)
		}
	}

	// Verify 64 KiB diagnostic text budget truncation.
	hugeEvents := []k8s.ClusterEvent{
		{Type: "Warning", Reason: "VerboseWarning", InvolvedKind: "Pod", InvolvedName: "p0", Count: 1, Message: strings.Repeat("a", 40000)},
		{Type: "Warning", Reason: "VerboseWarning2", InvolvedKind: "Pod", InvolvedName: "p1", Count: 1, Message: strings.Repeat("b", 40000)},
	}
	hugeResp := buildDiagnosticsResponse("dep-2", "huge", "gpuvortex-run-huge", status, nil, hugeEvents, nil)
	if !hugeResp.Truncated || !hugeResp.UntrustedText {
		t.Fatalf("expected Truncated=true and UntrustedText=true for >64KiB diagnostics")
	}
	totalBytes := 0
	for _, h := range hugeResp.Highlights {
		totalBytes += len(h.Message)
	}
	for _, e := range hugeResp.Events {
		totalBytes += len(e.Message)
	}
	if totalBytes > MaxDiagnosticBudgetBytes {
		t.Fatalf("expected diagnostic messages <= %d bytes, got %d", MaxDiagnosticBudgetBytes, totalBytes)
	}
}

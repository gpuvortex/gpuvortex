// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func TestProjectPlanStatus(t *testing.T) {
	now := time.Date(2026, 2, 1, 12, 0, 0, 0, time.UTC)
	future := now.Add(30 * time.Minute)
	past := now.Add(-1 * time.Minute)

	tests := []struct {
		name         string
		plan         store.DeploymentPlan
		depStatuses  map[string]string
		wantStatus   string
		wantDepState string
		wantTerminal bool
	}{
		{
			name:         "planned when unlinked and unexpired",
			plan:         store.DeploymentPlan{ExpiresAt: future},
			wantStatus:   "planned",
			wantDepState: "",
			wantTerminal: false,
		},
		{
			name:         "expired when unlinked and past expiry",
			plan:         store.DeploymentPlan{ExpiresAt: past},
			wantStatus:   "expired",
			wantDepState: "",
			wantTerminal: true,
		},
		{
			name:         "deploying when linked deployment is pending",
			plan:         store.DeploymentPlan{DeploymentID: "dep-1", ExpiresAt: future},
			depStatuses:  map[string]string{"dep-1": "pending"},
			wantStatus:   "deploying",
			wantDepState: "pending",
			wantTerminal: false,
		},
		{
			name:         "deploying when linked deployment is provisioning",
			plan:         store.DeploymentPlan{DeploymentID: "dep-1", ExpiresAt: future},
			depStatuses:  map[string]string{"dep-1": "provisioning"},
			wantStatus:   "deploying",
			wantDepState: "provisioning",
			wantTerminal: false,
		},
		{
			name:         "succeeded when linked deployment is ready even past expiry",
			plan:         store.DeploymentPlan{DeploymentID: "dep-1", ExpiresAt: past},
			depStatuses:  map[string]string{"dep-1": "ready"},
			wantStatus:   "succeeded",
			wantDepState: "ready",
			wantTerminal: true,
		},
		{
			name:         "succeeded when linked deployment is running",
			plan:         store.DeploymentPlan{DeploymentID: "dep-1", ExpiresAt: past},
			depStatuses:  map[string]string{"dep-1": "running"},
			wantStatus:   "succeeded",
			wantDepState: "running",
			wantTerminal: true,
		},
		{
			name:         "failed when linked deployment failed",
			plan:         store.DeploymentPlan{DeploymentID: "dep-1", ExpiresAt: future},
			depStatuses:  map[string]string{"dep-1": "failed"},
			wantStatus:   "failed",
			wantDepState: "failed",
			wantTerminal: true,
		},
		{
			name:         "deleting when linked deployment is deleting",
			plan:         store.DeploymentPlan{DeploymentID: "dep-1", ExpiresAt: future},
			depStatuses:  map[string]string{"dep-1": "deleting"},
			wantStatus:   "deleting",
			wantDepState: "deleting",
			wantTerminal: false,
		},
		{
			name:         "delete_failed when linked deployment teardown failed",
			plan:         store.DeploymentPlan{DeploymentID: "dep-1", ExpiresAt: future},
			depStatuses:  map[string]string{"dep-1": "delete_failed"},
			wantStatus:   "delete_failed",
			wantDepState: "delete_failed",
			wantTerminal: true,
		},
		{
			name:         "deleted when linked deployment missing from status map",
			plan:         store.DeploymentPlan{DeploymentID: "dep-gone", ExpiresAt: future},
			depStatuses:  map[string]string{},
			wantStatus:   "deleted",
			wantDepState: "",
			wantTerminal: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotStatus, gotDepState, gotTerminal := ProjectPlanStatus(tc.plan, tc.depStatuses, now)
			if gotStatus != tc.wantStatus || gotDepState != tc.wantDepState || gotTerminal != tc.wantTerminal {
				t.Fatalf("ProjectPlanStatus() = (%q, %q, %v), want (%q, %q, %v)",
					gotStatus, gotDepState, gotTerminal, tc.wantStatus, tc.wantDepState, tc.wantTerminal)
			}
		})
	}
}

type countingPlanStore struct {
	store.Store
	batchCalls  int
	singleCalls int
	lastBatch   []string
}

func (c *countingPlanStore) GetDeploymentStatusesByIDs(ctx context.Context, ids []string) (map[string]string, error) {
	c.batchCalls++
	c.lastBatch = append([]string(nil), ids...)
	return c.Store.GetDeploymentStatusesByIDs(ctx, ids)
}

func (c *countingPlanStore) GetDeployment(ctx context.Context, id string) (store.DeploymentRecord, bool, error) {
	c.singleCalls++
	return c.Store.GetDeployment(ctx, id)
}

func TestListDeploymentPlansBatchStatusLookup(t *testing.T) {
	ctx := context.Background()
	base := store.NewMemoryStore()
	st := &countingPlanStore{Store: base}
	h := NewHandler(st, k8s.NewStubClient(), "gpuvortex-run-")

	now := time.Now().UTC()
	_ = base.SaveDeployment(ctx, store.DeploymentRecord{ID: "dep-ready", Status: "ready", CreatedAt: now})
	_ = base.SaveDeployment(ctx, store.DeploymentRecord{ID: "dep-fail", Status: "failed", CreatedAt: now})
	_ = base.CreateDeploymentPlan(ctx, store.DeploymentPlan{
		ID:           "pln-1",
		ClusterID:    "cls-1",
		Digest:       "sha256:1",
		DeploymentID: "dep-ready",
		Manifest:     "BULKY-MANIFEST-1",
		CreatedAt:    now,
		ExpiresAt:    now.Add(30 * time.Minute),
	})
	_ = base.CreateDeploymentPlan(ctx, store.DeploymentPlan{
		ID:           "pln-2",
		ClusterID:    "cls-1",
		Digest:       "sha256:2",
		DeploymentID: "dep-fail",
		Manifest:     "BULKY-MANIFEST-2",
		CreatedAt:    now.Add(time.Second),
		ExpiresAt:    now.Add(30 * time.Minute),
	})
	_ = base.CreateDeploymentPlan(ctx, store.DeploymentPlan{
		ID:        "pln-3",
		ClusterID: "cls-1",
		Digest:    "sha256:3",
		Manifest:  "BULKY-MANIFEST-3",
		CreatedAt: now.Add(2 * time.Second),
		ExpiresAt: now.Add(-time.Minute),
	})

	items, err := h.ListDeploymentPlans(ctx, "cls-1", 10)
	if err != nil {
		t.Fatalf("ListDeploymentPlans: %v", err)
	}
	if len(items) != 3 {
		t.Fatalf("expected 3 items, got %d", len(items))
	}
	if st.batchCalls != 1 {
		t.Fatalf("expected exactly 1 batch status lookup, got %d", st.batchCalls)
	}
	if st.singleCalls != 0 {
		t.Fatalf("expected 0 GetDeployment calls (no N+1), got %d", st.singleCalls)
	}
	if items[0].ID != "pln-3" || items[0].Status != "expired" || !items[0].IsTerminal {
		t.Fatalf("unexpected items[0]: %+v", items[0])
	}
	if items[1].ID != "pln-2" || items[1].Status != "failed" || items[1].DeploymentStatus != "failed" || !items[1].IsTerminal {
		t.Fatalf("unexpected items[1]: %+v", items[1])
	}
	if items[2].ID != "pln-1" || items[2].Status != "succeeded" || items[2].DeploymentStatus != "ready" || !items[2].IsTerminal {
		t.Fatalf("unexpected items[2]: %+v", items[2])
	}
	encoded, _ := json.Marshal(items)
	if strings.Contains(string(encoded), "BULKY-MANIFEST") || strings.Contains(string(encoded), `"manifest"`) {
		t.Fatalf("list summaries must omit manifest: %s", string(encoded))
	}
}

func TestPlanDigestIgnoresDisplayMetadata(t *testing.T) {
	baseReq := CreateDeploymentRequest{
		Name:      "qwen-meta",
		ClusterID: "cls-1",
		Model:     "Qwen/Qwen3-8B",
		Preset:    PresetAggregated,
		Engine:    EngineVLLM,
		Replicas:  1,
	}
	rendered, err := RenderDynamoGraph(baseReq, "gpuvortex-run-")
	if err != nil {
		t.Fatalf("RenderDynamoGraph: %v", err)
	}
	digestA, err := ComputePlanDigest(baseReq, rendered.Manifest)
	if err != nil {
		t.Fatalf("ComputePlanDigest base: %v", err)
	}

	metaReq := baseReq
	metaReq.EstimateRunID = "est-999"
	metaReq.Workload = json.RawMessage(`{"inputTokens":512,"outputTokens":256}`)
	metaReq.Candidates = json.RawMessage(`[{"id":"cand-1"}]`)
	metaReq.SelectedCandidateID = "cand-1"
	digestB, err := ComputePlanDigest(metaReq, rendered.Manifest)
	if err != nil {
		t.Fatalf("ComputePlanDigest meta: %v", err)
	}
	if digestA != digestB {
		t.Fatalf("expected digest unaffected by metadata: %s != %s", digestA, digestB)
	}
}

func TestPlanDeploymentValidationAndImmutability(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	_ = st.SaveCluster(ctx, store.ClusterRecord{ID: "cls-1", Name: "test-cls", Ready: true})
	h := NewHandler(st, k8s.NewStubClient(), "gpuvortex-run-")

	// Invalid workload (not object).
	_, err := h.PlanDeployment(ctx, CreateDeploymentRequest{
		Name:      "bad-workload",
		ClusterID: "cls-1",
		Model:     "Qwen/Qwen3-8B",
		Workload:  json.RawMessage(`["not","an","object"]`),
	})
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusBadRequest || apiErr.Code != "invalid_argument" || apiErr.Field != "workload" {
		t.Fatalf("expected 400 invalid_argument on workload, got %v", err)
	}

	// Invalid candidates (not array).
	_, err = h.PlanDeployment(ctx, CreateDeploymentRequest{
		Name:       "bad-candidates",
		ClusterID:  "cls-1",
		Model:      "Qwen/Qwen3-8B",
		Candidates: json.RawMessage(`{"not":"an-array"}`),
	})
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusBadRequest || apiErr.Code != "invalid_argument" || apiErr.Field != "candidates" {
		t.Fatalf("expected 400 invalid_argument on candidates, got %v", err)
	}

	// Valid plan persists metadata without leaking it into RequestJSON.
	planResp, err := h.PlanDeployment(ctx, CreateDeploymentRequest{
		Name:                "immutable-plan",
		ClusterID:           "cls-1",
		Model:               "Qwen/Qwen3-8B",
		Preset:              PresetAggregated,
		Engine:              EngineVLLM,
		EstimateRunID:       "est-42",
		Workload:            json.RawMessage(`{ "inputTokens": 256 }`),
		Candidates:          json.RawMessage(`[ { "id": "cand-a" } ]`),
		SelectedCandidateID: "cand-a",
	})
	if err != nil {
		t.Fatalf("PlanDeployment: %v", err)
	}
	storedBefore, ok, _ := st.GetDeploymentPlan(ctx, planResp.PlanID)
	if !ok {
		t.Fatal("expected plan stored")
	}
	if storedBefore.Name != "immutable-plan" || storedBefore.Status != "planned" ||
		storedBefore.EstimateRunID != "est-42" || storedBefore.SelectedCandidateID != "cand-a" ||
		storedBefore.WorkloadJSON != `{"inputTokens":256}` || storedBefore.CandidatesJSON != `[{"id":"cand-a"}]` {
		t.Fatalf("unexpected stored plan metadata: %+v", storedBefore)
	}
	if strings.Contains(storedBefore.RequestJSON, "estimateRunId") || strings.Contains(storedBefore.RequestJSON, "cand-a") {
		t.Fatalf("expected metadata excluded from requestJson: %s", storedBefore.RequestJSON)
	}

	// Consuming plan links deployment_id and transitions stored status to deploying while preserving frozen snapshot.
	created, err := h.CreateDeployment(ctx, CreateDeploymentRequest{
		ClusterID:      "cls-1",
		PlanID:         planResp.PlanID,
		ExpectedDigest: planResp.PlanDigest,
	}, CreateOptions{})
	if err != nil {
		t.Fatalf("CreateDeployment from plan: %v", err)
	}
	storedAfter, _, _ := st.GetDeploymentPlan(ctx, planResp.PlanID)
	if storedAfter.DeploymentID != created.ID || storedAfter.Status != "deploying" {
		t.Fatalf("expected plan linked to %s with stored status deploying, got %+v", created.ID, storedAfter)
	}
	if storedAfter.Digest != storedBefore.Digest || storedAfter.Manifest != storedBefore.Manifest || storedAfter.RequestJSON != storedBefore.RequestJSON {
		t.Fatalf("expected frozen snapshot untouched after deploy: before=%+v after=%+v", storedBefore, storedAfter)
	}

	detail, err := h.GetDeploymentPlan(ctx, planResp.PlanID, true)
	if err != nil {
		t.Fatalf("GetDeploymentPlan: %v", err)
	}
	if detail.Status != "succeeded" || detail.StoredStatus != "deploying" || detail.DeploymentStatus != "ready" || !detail.IsTerminal {
		t.Fatalf("unexpected projected detail status: %+v", detail.DeploymentPlanSummary)
	}
}

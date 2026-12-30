// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
)

func TestStoreBackendsAndRestartPersistence(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "nested", "gpuvortex.db")

	st, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore: %v", err)
	}

	ver, err := st.SchemaVersion(ctx)
	if err != nil {
		t.Fatalf("SchemaVersion: %v", err)
	}
	if ver != 9 {
		t.Fatalf("expected schema version 9, got %d", ver)
	}

	now := time.Now().UTC().Truncate(time.Millisecond)
	cls := ClusterRecord{
		ID:             "cls-1234",
		Name:           "prod-h100",
		Description:    "8x H100 cluster",
		KubeconfigSet:  true,
		Kubeconfig:     "apiVersion: v1\nkind: Config\n",
		Ready:          true,
		K8sVersion:     "v1.31.2",
		InventoryLevel: k8s.InventoryVerified,
		GPUs: []k8s.GPUGroup{
			{
				Vendor:          "nvidia",
				ResourceName:    "nvidia.com/gpu",
				NodeCount:       2,
				TotalGPUs:       8,
				AllocatableGPUs: 8,
			},
		},
		NodeSummary: k8s.ClusterNodeSummary{
			TotalNodes:       2,
			ReadyNodes:       2,
			SchedulableNodes: 2,
			PressuredNodes:   0,
			TaintedNodes:     2,
			GPUNodes:         2,
			CommonStaticTaints: []k8s.NodeTaint{
				{Key: "nvidia.com/gpu", Value: "present", Effect: "NoSchedule"},
			},
			RuntimeClasses:     []string{"nvidia"},
			RuntimeClassStatus: k8s.InventoryVerified,
			Warnings:           []string{"test warning"},
		},
		Warnings:  []string{"test warning"},
		CreatedAt: now,
	}
	if err := st.SaveCluster(ctx, cls); err != nil {
		t.Fatalf("SaveCluster: %v", err)
	}

	plan := DeploymentPlan{
		ID:                  "pln-1234",
		ClusterID:           cls.ID,
		Name:                "qwen3-8b-plan",
		Status:              "planned",
		EstimateRunID:       "est-1001",
		Digest:              "sha256:abcdef0123456789",
		RequestJSON:         `{"model":"Qwen/Qwen3-8B"}`,
		Manifest:            `{"kind":"DynamoGraphDeployment"}`,
		PreflightJSON:       `{"fitsNow":true}`,
		CapacityJSON:        `{"valid":true}`,
		WorkloadJSON:        `{"inputTokens":512,"outputTokens":256}`,
		CandidatesJSON:      `[{"id":"cand-1","preset":"dynamo-disagg"}]`,
		SelectedCandidateID: "cand-1",
		CreatedAt:           now,
		ExpiresAt:           now.Add(30 * time.Minute),
		UpdatedAt:           now.Format(time.RFC3339Nano),
	}
	if err := st.CreateDeploymentPlan(ctx, plan); err != nil {
		t.Fatalf("CreateDeploymentPlan: %v", err)
	}

	dep := DeploymentRecord{
		ID:        "dep-1234",
		Name:      "qwen3-8b",
		ClusterID: cls.ID,
		Namespace: "gpuvortex-run-qwen3-8b",
		Model:     "Qwen/Qwen3-8B",
		Preset:    "dynamo-disagg",
		Engine:    "vllm",
		Replicas:  2,
		TensorPar: 4,
		Roles: &DeploymentRoles{
			Prefill: &RoleConfig{
				Replicas:             2,
				TensorParallelSize:   2,
				PipelineParallelSize: 1,
				DataParallelSize:     1,
				MaxModelLen:          8192,
				GPUMemoryUtilization: 0.9,
				EngineArgs:           []string{"--enforce-eager"},
			},
			Decode: &RoleConfig{
				Replicas:             1,
				TensorParallelSize:   4,
				PipelineParallelSize: 1,
				DataParallelSize:     1,
			},
		},
		Autoscaling: &AutoscalingConfig{
			Enabled:      false,
			MinReplicas:  1,
			MaxReplicas:  4,
			TargetMetric: "kv_cache_usage",
			TargetValue:  0.8,
		},
		PlanID:             plan.ID,
		ModelCacheVolumeID: "vol-1234",
		Status:             "ready",
		EndpointURL:        "http://dynamo-frontend.gpuvortex-run-qwen3-8b.svc.cluster.local:8000",
		Manifest:           `{"kind":"DynamoGraphDeployment"}`,
		CreatedAt:          now,
	}
	if err := st.SaveDeployment(ctx, dep); err != nil {
		t.Fatalf("SaveDeployment: %v", err)
	}

	vol := VolumeRecord{
		ID:         "vol-1234",
		ClusterID:  cls.ID,
		Name:       "weights-pvc",
		Kind:       "pvc",
		Namespace:  "gpuvortex-storage",
		Capacity:   "500Gi",
		Path:       "/models",
		Status:     "ready",
		LastScanAt: now.Format(time.RFC3339Nano),
		CreatedAt:  now,
	}
	if err := st.SaveVolume(ctx, vol); err != nil {
		t.Fatalf("SaveVolume: %v", err)
	}

	mdl := ModelCacheRecord{
		ID:            "mdl-1234",
		ClusterID:     cls.ID,
		VolumeID:      vol.ID,
		RepoID:        "Qwen/Qwen3-8B",
		Revision:      "main",
		Status:        "ready",
		JobName:       "gv-cache-dl-mdl-1234",
		SizeBytes:     16106127360,
		FailureDetail: "",
		ScannedNodes:  []string{"gpu-node-0", "gpu-node-1"},
		UpdatedAt:     now.Format(time.RFC3339Nano),
		CreatedAt:     now,
	}
	if err := st.SaveModelCache(ctx, mdl); err != nil {
		t.Fatalf("SaveModelCache: %v", err)
	}

	estReplay := EstimateRun{
		ID:             "est-1001",
		Kind:           "replay",
		ClusterID:      cls.ID,
		Model:          "Qwen/Qwen3-8B",
		RequestJSON:    `{"model":"Qwen/Qwen3-8B"}`,
		ResultJSON:     `{"ttftMs":42.5}`,
		Status:         "succeeded",
		RuntimeProfile: "aisimulate-engine-replay-v1",
		EngineVersion:  "0.8.4",
		CreatedAt:      now,
	}
	estRec := EstimateRun{
		ID:             "est-1002",
		Kind:           "recommend",
		ClusterID:      cls.ID,
		Model:          "Qwen/Qwen3-8B",
		RequestJSON:    `{"objective":"find_configuration"}`,
		ResultJSON:     `{}`,
		Status:         "failed",
		RuntimeProfile: "aisimulate-engine-replay-v1",
		ErrorDetail:    "provider error",
		CreatedAt:      now.Add(2 * time.Second),
	}
	if err := st.CreateEstimateRun(ctx, estReplay); err != nil {
		t.Fatalf("CreateEstimateRun replay: %v", err)
	}
	if err := st.CreateEstimateRun(ctx, estRec); err != nil {
		t.Fatalf("CreateEstimateRun recommend: %v", err)
	}

	sim := SimulationRun{
		ID:            "sim-1234",
		DeploymentID:  dep.ID,
		ClusterID:     cls.ID,
		Namespace:     dep.Namespace,
		Status:        "succeeded",
		RunnerPodName: "gv-sim-sim-1234",
		Config: SimulationConfig{
			DeploymentID:          dep.ID,
			TraceID:               "chat-short-1k",
			Concurrency:           8,
			RequestCount:          64,
			InputTokens:           512,
			OutputTokens:          256,
			Streaming:             true,
			TargetURL:             dep.EndpointURL,
			StartupTimeoutSeconds: 120,
		},
		ClientMetrics: &ClientMetrics{
			TTFTAvgMs:              42.5,
			TTFTP95Ms:              68.2,
			TTFTP99Ms:              84.9,
			TPOTAvgMs:              11.3,
			TPOTP95Ms:              15.7,
			TPOTP99Ms:              18.4,
			E2EAvgMs:               2934.0,
			E2EP95Ms:               3450.2,
			E2EP99Ms:               3910.6,
			OutputThroughputTokSec: 682.4,
			RequestRateRps:         2.66,
			CompletedRequests:      64,
			FailedRequests:         0,
			ErrorRate:              0,
		},
		Artifacts:  []string{"profile_export_aiperf.json"},
		StartedAt:  now.Format(time.RFC3339Nano),
		FinishedAt: now.Add(24 * time.Second).Format(time.RFC3339Nano),
		CreatedAt:  now,
	}
	if err := st.CreateSimulationRun(ctx, sim); err != nil {
		t.Fatalf("CreateSimulationRun: %v", err)
	}

	expiresAt := now.Add(24 * time.Hour)
	tok := APIToken{
		ID:         "0123456789abcdef",
		Name:       "ci-token",
		Prefix:     "gv-tok-0123456789abcdef",
		SecretHash: "deadbeefhash",
		ExpiresAt:  &expiresAt,
		CreatedAt:  now,
	}
	if err := st.CreateAPIToken(ctx, tok); err != nil {
		t.Fatalf("CreateAPIToken: %v", err)
	}
	if err := st.CreateAPIToken(ctx, APIToken{
		ID:         "fedcba9876543210",
		Name:       "dup-prefix",
		Prefix:     tok.Prefix,
		SecretHash: "otherhash",
		CreatedAt:  now,
	}); err == nil {
		t.Fatal("expected error creating api token with duplicate prefix")
	}
	usedAt := now.Add(5 * time.Minute)
	if err := st.TouchAPIToken(ctx, tok.ID, usedAt); err != nil {
		t.Fatalf("TouchAPIToken: %v", err)
	}

	catEntry := ModelCatalogEntry{
		ID:              "cat-1234",
		Name:            "Acme Custom 24B",
		RepoID:          "acme/custom-24b",
		Publisher:       "Acme AI",
		Task:            "Text Generation",
		Dtype:           "bf16",
		WeightGiB:       48.0,
		ContextLength:   32768,
		MaxOutputTokens: 8192,
		ParametersB:     24.0,
		InputTypes:      []string{"text"},
		OutputTypes:     []string{"text"},
		DefaultEngine:   "vllm",
		DefaultPreset:   "dynamo-agg",
		CreatedAt:       now,
		UpdatedAt:       now,
	}
	if _, err := st.CreateModelCatalogEntry(ctx, catEntry); err != nil {
		t.Fatalf("CreateModelCatalogEntry: %v", err)
	}

	if err := st.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Simulate process restart by opening the same SQLite file cleanly.
	reopened, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen NewSQLiteStore: %v", err)
	}
	defer reopened.Close()

	gotCls, ok, err := reopened.GetCluster(ctx, cls.ID)
	if err != nil || !ok {
		t.Fatalf("GetCluster after restart: ok=%v err=%v", ok, err)
	}
	if gotCls.Name != cls.Name || gotCls.Kubeconfig != cls.Kubeconfig || gotCls.K8sVersion != "v1.31.2" {
		t.Fatalf("cluster mismatch after restart: %+v", gotCls)
	}
	if len(gotCls.GPUs) != 1 || gotCls.GPUs[0].TotalGPUs != 8 || gotCls.GPUs[0].AllocatableGPUs != 8 {
		t.Fatalf("cluster GPUs mismatch after restart: %+v", gotCls.GPUs)
	}
	if gotCls.InventoryLevel != k8s.InventoryVerified {
		t.Fatalf("expected inventoryLevel verified, got %q", gotCls.InventoryLevel)
	}
	if gotCls.NodeSummary.GPUNodes != 2 || len(gotCls.NodeSummary.CommonStaticTaints) != 1 || gotCls.NodeSummary.CommonStaticTaints[0].Key != "nvidia.com/gpu" {
		t.Fatalf("cluster node summary mismatch after restart: %+v", gotCls.NodeSummary)
	}
	if len(gotCls.NodeSummary.RuntimeClasses) != 1 || gotCls.NodeSummary.RuntimeClasses[0] != "nvidia" || gotCls.NodeSummary.RuntimeClassStatus != k8s.InventoryVerified {
		t.Fatalf("cluster runtime class summary mismatch after restart: %+v", gotCls.NodeSummary)
	}
	if len(gotCls.Warnings) != 1 || gotCls.Warnings[0] != "test warning" {
		t.Fatalf("cluster warnings mismatch after restart: %+v", gotCls.Warnings)
	}
	if !gotCls.CreatedAt.Equal(now) {
		t.Fatalf("createdAt mismatch: got %v want %v", gotCls.CreatedAt, now)
	}

	gotDep, ok, err := reopened.GetDeployment(ctx, dep.ID)
	if err != nil || !ok {
		t.Fatalf("GetDeployment after restart: ok=%v err=%v", ok, err)
	}
	if gotDep.Namespace != dep.Namespace || gotDep.TensorPar != 4 || gotDep.Manifest != dep.Manifest {
		t.Fatalf("deployment mismatch after restart: %+v", gotDep)
	}
	if gotDep.Roles == nil || gotDep.Roles.Prefill == nil || gotDep.Roles.Decode == nil {
		t.Fatalf("expected roles persisted after restart, got %+v", gotDep.Roles)
	}
	if gotDep.Roles.Prefill.Replicas != 2 || gotDep.Roles.Prefill.TensorParallelSize != 2 || len(gotDep.Roles.Prefill.EngineArgs) != 1 || gotDep.Roles.Prefill.EngineArgs[0] != "--enforce-eager" {
		t.Fatalf("prefill role mismatch after restart: %+v", gotDep.Roles.Prefill)
	}
	if gotDep.Roles.Decode.Replicas != 1 || gotDep.Roles.Decode.TensorParallelSize != 4 {
		t.Fatalf("decode role mismatch after restart: %+v", gotDep.Roles.Decode)
	}
	if gotDep.Autoscaling == nil || gotDep.Autoscaling.Enabled || gotDep.Autoscaling.MaxReplicas != 4 {
		t.Fatalf("autoscaling mismatch after restart: %+v", gotDep.Autoscaling)
	}
	if gotDep.PlanID != plan.ID || gotDep.ModelCacheVolumeID != "vol-1234" {
		t.Fatalf("planId/volumeId mismatch after restart: planId=%q volumeId=%q", gotDep.PlanID, gotDep.ModelCacheVolumeID)
	}

	gotPlan, ok, err := reopened.GetDeploymentPlan(ctx, plan.ID)
	if err != nil || !ok {
		t.Fatalf("GetDeploymentPlan after restart: ok=%v err=%v", ok, err)
	}
	if gotPlan.Digest != plan.Digest || gotPlan.ClusterID != cls.ID || !gotPlan.ExpiresAt.Equal(plan.ExpiresAt) ||
		gotPlan.Name != plan.Name || gotPlan.Status != "planned" || gotPlan.EstimateRunID != plan.EstimateRunID ||
		gotPlan.WorkloadJSON != plan.WorkloadJSON || gotPlan.CandidatesJSON != plan.CandidatesJSON ||
		gotPlan.SelectedCandidateID != plan.SelectedCandidateID || gotPlan.UpdatedAt != plan.UpdatedAt {
		t.Fatalf("plan mismatch after restart: %+v", gotPlan)
	}
	updatedPlan := gotPlan
	updatedPlan.Status = "deploying"
	updatedPlan.DeploymentID = dep.ID
	updatedPlan.Digest = "sha256:tampered"
	updatedPlan.Manifest = `{"tampered":true}`
	updatedPlan.RequestJSON = `{"tampered":true}`
	updatedPlan.UpdatedAt = now.Add(time.Minute).Format(time.RFC3339Nano)
	if updated, err := reopened.UpdateDeploymentPlan(ctx, updatedPlan); err != nil || !updated {
		t.Fatalf("UpdateDeploymentPlan after restart: updated=%v err=%v", updated, err)
	}
	afterPlan, ok, err := reopened.GetDeploymentPlan(ctx, plan.ID)
	if err != nil || !ok {
		t.Fatalf("GetDeploymentPlan after update: ok=%v err=%v", ok, err)
	}
	if afterPlan.Status != "deploying" || afterPlan.DeploymentID != dep.ID || afterPlan.UpdatedAt != updatedPlan.UpdatedAt {
		t.Fatalf("expected mutable plan fields updated, got %+v", afterPlan)
	}
	if afterPlan.Digest != plan.Digest || afterPlan.Manifest != plan.Manifest || afterPlan.RequestJSON != plan.RequestJSON {
		t.Fatalf("immutable plan snapshot was mutated: %+v", afterPlan)
	}
	plansList, err := reopened.ListDeploymentPlans(ctx, cls.ID, 10)
	if err != nil || len(plansList) != 1 || plansList[0].ID != plan.ID {
		t.Fatalf("ListDeploymentPlans after restart: %+v err=%v", plansList, err)
	}
	statuses, err := reopened.GetDeploymentStatusesByIDs(ctx, []string{dep.ID, "dep-missing"})
	if err != nil || len(statuses) != 1 || statuses[dep.ID] != dep.Status {
		t.Fatalf("GetDeploymentStatusesByIDs after restart: %+v err=%v", statuses, err)
	}

	gotVol, ok, err := reopened.GetVolume(ctx, vol.ID)
	if err != nil || !ok {
		t.Fatalf("GetVolume after restart: ok=%v err=%v", ok, err)
	}
	if gotVol.Kind != "pvc" || gotVol.Capacity != "500Gi" || gotVol.Status != "ready" || gotVol.LastScanAt != vol.LastScanAt {
		t.Fatalf("volume mismatch after restart: %+v", gotVol)
	}

	gotMdl, ok, err := reopened.GetModelCache(ctx, mdl.ID)
	if err != nil || !ok {
		t.Fatalf("GetModelCache after restart: ok=%v err=%v", ok, err)
	}
	if gotMdl.JobName != mdl.JobName || gotMdl.SizeBytes != mdl.SizeBytes || len(gotMdl.ScannedNodes) != 2 || gotMdl.UpdatedAt != mdl.UpdatedAt {
		t.Fatalf("model cache v4 fields mismatch after restart: %+v", gotMdl)
	}

	models, err := reopened.ListModelCache(ctx)
	if err != nil || len(models) != 1 || models[0].RepoID != "Qwen/Qwen3-8B" {
		t.Fatalf("model cache mismatch after restart: %+v err=%v", models, err)
	}

	gotEst, ok, err := reopened.GetEstimateRun(ctx, estReplay.ID)
	if err != nil || !ok {
		t.Fatalf("GetEstimateRun after restart: ok=%v err=%v", ok, err)
	}
	if gotEst.Kind != "replay" || gotEst.Status != "succeeded" || gotEst.EngineVersion != "0.8.4" || gotEst.RuntimeProfile != "aisimulate-engine-replay-v1" || !gotEst.CreatedAt.Equal(now) {
		t.Fatalf("estimate run mismatch after restart: %+v", gotEst)
	}
	if _, ok, err := reopened.GetEstimateRun(ctx, "est-missing"); err != nil || ok {
		t.Fatalf("expected missing estimate run false, got ok=%v err=%v", ok, err)
	}
	estRuns, err := reopened.ListEstimateRuns(ctx)
	if err != nil || len(estRuns) != 2 || estRuns[0].ID != estRec.ID || estRuns[1].ID != estReplay.ID {
		t.Fatalf("expected reverse-chronological estimate runs after restart, got %+v err=%v", estRuns, err)
	}
	if estRuns[0].ErrorDetail != "provider error" || estRuns[0].Status != "failed" {
		t.Fatalf("expected failed estimate run errorDetail preserved, got %+v", estRuns[0])
	}

	gotSim, ok, err := reopened.GetSimulationRun(ctx, sim.ID)
	if err != nil || !ok {
		t.Fatalf("GetSimulationRun after restart: ok=%v err=%v", ok, err)
	}
	if gotSim.DeploymentID != dep.ID || gotSim.RunnerPodName != sim.RunnerPodName || gotSim.Config.TraceID != "chat-short-1k" || gotSim.Config.StartupTimeoutSeconds != 120 {
		t.Fatalf("simulation run mismatch after restart: %+v", gotSim)
	}
	if gotSim.ClientMetrics == nil || gotSim.ClientMetrics.TTFTAvgMs != 42.5 || gotSim.ClientMetrics.CompletedRequests != 64 || len(gotSim.Artifacts) != 1 || gotSim.Artifacts[0] != "profile_export_aiperf.json" {
		t.Fatalf("simulation metrics/artifacts mismatch after restart: %+v", gotSim)
	}
	sims, err := reopened.ListSimulationRuns(ctx)
	if err != nil || len(sims) != 1 || sims[0].ID != sim.ID {
		t.Fatalf("ListSimulationRuns after restart: %+v err=%v", sims, err)
	}
	gotSim.Status = "stopped"
	gotSim.FailureDetail = "cancelled by operator"
	if updated, err := reopened.UpdateSimulationRun(ctx, gotSim); err != nil || !updated {
		t.Fatalf("UpdateSimulationRun existing: updated=%v err=%v", updated, err)
	}
	if updated, err := reopened.UpdateSimulationRun(ctx, SimulationRun{ID: "sim-missing"}); err != nil || updated {
		t.Fatalf("expected UpdateSimulationRun false on missing row, got updated=%v err=%v", updated, err)
	}
	if deleted, err := reopened.DeleteSimulationRun(ctx, sim.ID); err != nil || !deleted {
		t.Fatalf("DeleteSimulationRun: deleted=%v err=%v", deleted, err)
	}
	if deleted, err := reopened.DeleteSimulationRun(ctx, sim.ID); err != nil || deleted {
		t.Fatalf("expected false deleting missing simulation run, got deleted=%v err=%v", deleted, err)
	}

	// UpdateVolume / UpdateModelCache update existing rows and never resurrect missing rows.
	gotVol.Status = "deleting"
	if updated, err := reopened.UpdateVolume(ctx, gotVol); err != nil || !updated {
		t.Fatalf("UpdateVolume existing: updated=%v err=%v", updated, err)
	}
	if updated, err := reopened.UpdateVolume(ctx, VolumeRecord{ID: "vol-missing"}); err != nil || updated {
		t.Fatalf("expected UpdateVolume false on missing row, got updated=%v err=%v", updated, err)
	}
	gotMdl.Status = "failed"
	gotMdl.FailureDetail = "redacted failure"
	if updated, err := reopened.UpdateModelCache(ctx, gotMdl); err != nil || !updated {
		t.Fatalf("UpdateModelCache existing: updated=%v err=%v", updated, err)
	}
	if updated, err := reopened.UpdateModelCache(ctx, ModelCacheRecord{ID: "mdl-missing"}); err != nil || updated {
		t.Fatalf("expected UpdateModelCache false on missing row, got updated=%v err=%v", updated, err)
	}
	afterUpdate, _, _ := reopened.GetModelCache(ctx, mdl.ID)
	if afterUpdate.Status != "failed" || afterUpdate.FailureDetail != "redacted failure" {
		t.Fatalf("expected updated model cache persisted, got %+v", afterUpdate)
	}

	// Upsert status update persists too.
	dep.Status = "degraded"
	if err := reopened.SaveDeployment(ctx, dep); err != nil {
		t.Fatalf("SaveDeployment update: %v", err)
	}
	gotDep2, _, _ := reopened.GetDeployment(ctx, dep.ID)
	if gotDep2.Status != "degraded" {
		t.Fatalf("expected updated status degraded, got %q", gotDep2.Status)
	}

	// Deletes return accurate boolean and remove records.
	if deleted, err := reopened.DeleteDeployment(ctx, dep.ID); err != nil || !deleted {
		t.Fatalf("DeleteDeployment: deleted=%v err=%v", deleted, err)
	}
	if deleted, err := reopened.DeleteDeployment(ctx, dep.ID); err != nil || deleted {
		t.Fatalf("expected false deleting missing deployment, got deleted=%v err=%v", deleted, err)
	}
	if deleted, err := reopened.DeleteVolume(ctx, vol.ID); err != nil || !deleted {
		t.Fatalf("DeleteVolume: deleted=%v err=%v", deleted, err)
	}
	if deleted, err := reopened.DeleteModelCache(ctx, mdl.ID); err != nil || !deleted {
		t.Fatalf("DeleteModelCache: deleted=%v err=%v", deleted, err)
	}
	if deleted, err := reopened.DeleteCluster(ctx, cls.ID); err != nil || !deleted {
		t.Fatalf("DeleteCluster: deleted=%v err=%v", deleted, err)
	}

	gotTok, ok, err := reopened.GetAPITokenByPrefix(ctx, tok.Prefix)
	if err != nil || !ok {
		t.Fatalf("GetAPITokenByPrefix after restart: ok=%v err=%v", ok, err)
	}
	if gotTok.ID != tok.ID || gotTok.Name != tok.Name || gotTok.SecretHash != tok.SecretHash || gotTok.RevokedAt != nil {
		t.Fatalf("api token mismatch after restart: %+v", gotTok)
	}
	if gotTok.ExpiresAt == nil || !gotTok.ExpiresAt.Equal(expiresAt) {
		t.Fatalf("api token expiresAt mismatch after restart: %+v", gotTok.ExpiresAt)
	}
	if gotTok.LastUsedAt == nil || !gotTok.LastUsedAt.Equal(usedAt) {
		t.Fatalf("api token lastUsedAt mismatch after restart: %+v", gotTok.LastUsedAt)
	}
	if tokens, err := reopened.ListAPITokens(ctx); err != nil || len(tokens) != 1 {
		t.Fatalf("ListAPITokens after restart: len=%d err=%v", len(tokens), err)
	}
	revokedAt := now.Add(10 * time.Minute)
	if revoked, err := reopened.RevokeAPIToken(ctx, tok.ID, revokedAt); err != nil || !revoked {
		t.Fatalf("RevokeAPIToken: revoked=%v err=%v", revoked, err)
	}
	if revoked, err := reopened.RevokeAPIToken(ctx, "tok-missing", revokedAt); err != nil || revoked {
		t.Fatalf("expected false revoking missing token, got revoked=%v err=%v", revoked, err)
	}
	// Second revoke is idempotent and keeps original revokedAt.
	if revoked, err := reopened.RevokeAPIToken(ctx, tok.ID, revokedAt.Add(time.Hour)); err != nil || !revoked {
		t.Fatalf("RevokeAPIToken second call: revoked=%v err=%v", revoked, err)
	}
	afterRevoke, ok, err := reopened.GetAPIToken(ctx, tok.ID)
	if err != nil || !ok || afterRevoke.RevokedAt == nil || !afterRevoke.RevokedAt.Equal(revokedAt) {
		t.Fatalf("expected persisted revokedAt %v, got ok=%v err=%v tok=%+v", revokedAt, ok, err, afterRevoke)
	}

	gotCat, ok, err := reopened.GetModelCatalogEntry(ctx, catEntry.ID)
	if err != nil || !ok {
		t.Fatalf("GetModelCatalogEntry after restart: ok=%v err=%v", ok, err)
	}
	if gotCat.Name != catEntry.Name || gotCat.RepoID != catEntry.RepoID || gotCat.ParametersB != 24.0 || gotCat.ContextLength != 32768 || gotCat.MaxOutputTokens != 8192 {
		t.Fatalf("model catalog entry mismatch after restart: %+v", gotCat)
	}
	gotCat.Name = "Acme Custom 24B v2"
	gotCat.ParametersB = 26.0
	gotCat.UpdatedAt = now.Add(time.Minute)
	updatedCat, ok, err := reopened.UpdateModelCatalogEntry(ctx, gotCat)
	if err != nil || !ok || updatedCat.Name != "Acme Custom 24B v2" || updatedCat.ParametersB != 26.0 || !updatedCat.CreatedAt.Equal(catEntry.CreatedAt) {
		t.Fatalf("UpdateModelCatalogEntry after restart: ok=%v err=%v entry=%+v", ok, err, updatedCat)
	}
	if deleted, err := reopened.DeleteModelCatalogEntry(ctx, catEntry.ID); err != nil || !deleted {
		t.Fatalf("DeleteModelCatalogEntry: deleted=%v err=%v", deleted, err)
	}
	if _, ok, err := reopened.GetModelCatalogEntryByRepoID(ctx, catEntry.RepoID); err != nil || ok {
		t.Fatalf("expected deleted catalog entry absent by repoId, got ok=%v err=%v", ok, err)
	}
}

func TestSQLiteMigrationV1ToV2ToV3(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy-v1.db")

	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy v1 sqlite: %v", err)
	}
	legacyStmts := []string{
		`CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);`,
		`CREATE TABLE clusters (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			description TEXT NOT NULL DEFAULT '',
			kubeconfig_set INTEGER NOT NULL DEFAULT 0,
			kubeconfig TEXT NOT NULL DEFAULT '',
			ready INTEGER NOT NULL DEFAULT 0,
			k8s_version TEXT NOT NULL DEFAULT '',
			gpus_json TEXT NOT NULL DEFAULT '[]',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployments (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL,
			model TEXT NOT NULL,
			preset TEXT NOT NULL,
			engine TEXT NOT NULL,
			replicas INTEGER NOT NULL,
			tensor_parallel_size INTEGER NOT NULL,
			status TEXT NOT NULL,
			endpoint_url TEXT NOT NULL,
			manifest TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');`,
		`INSERT INTO clusters (id, name, description, kubeconfig_set, kubeconfig, ready, k8s_version, gpus_json, created_at)
		 VALUES ('cls-v1', 'legacy-cluster', 'pre-v2', 0, '', 1, 'v1.30.0', '[]', '2026-01-01T00:00:00Z');`,
		`INSERT INTO deployments (id, name, cluster_id, namespace, model, preset, engine, replicas, tensor_parallel_size, status, endpoint_url, manifest, created_at)
		 VALUES ('dep-v1', 'legacy-dep', 'cls-v1', 'gpuvortex-run-legacy', 'Qwen/Qwen3-8B', 'dynamo-agg', 'vllm', 1, 1, 'ready', 'http://svc', '{}', '2026-01-01T00:00:00Z');`,
		`CREATE TABLE volumes (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			name TEXT NOT NULL,
			kind TEXT NOT NULL,
			namespace TEXT NOT NULL,
			capacity TEXT NOT NULL,
			path TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE model_cache (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			volume_id TEXT NOT NULL DEFAULT '',
			repo_id TEXT NOT NULL,
			revision TEXT NOT NULL,
			status TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`INSERT INTO volumes (id, cluster_id, name, kind, namespace, capacity, path, created_at)
		 VALUES ('vol-v1', 'cls-v1', 'legacy-vol', 'nfs', 'gpuvortex-storage', '100Gi', '/mnt/nfs', '2026-01-01T00:00:00Z');`,
		`INSERT INTO model_cache (id, cluster_id, volume_id, repo_id, revision, status, created_at)
		 VALUES ('mdl-v1', 'cls-v1', 'vol-v1', 'Qwen/Qwen3-8B', 'main', 'ready', '2026-01-01T00:00:00Z');`,
	}
	for _, stmt := range legacyStmts {
		if _, err := rawDB.ExecContext(ctx, stmt); err != nil {
			_ = rawDB.Close()
			t.Fatalf("seed legacy v1 schema: %v", err)
		}
	}
	if err := rawDB.Close(); err != nil {
		t.Fatalf("close legacy v1 db: %v", err)
	}

	st, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("upgrade v1 to v7: %v", err)
	}
	ver, err := st.SchemaVersion(ctx)
	if err != nil || ver != 9 {
		t.Fatalf("expected upgraded schema version 9, got %d err=%v", ver, err)
	}
	legacyVol, ok, err := st.GetVolume(ctx, "vol-v1")
	if err != nil || !ok || legacyVol.Status != "ready" || legacyVol.LastScanAt != "" {
		t.Fatalf("expected defaulted v4 fields on legacy volume, got ok=%v err=%v vol=%+v", ok, err, legacyVol)
	}
	legacyMdl, ok, err := st.GetModelCache(ctx, "mdl-v1")
	if err != nil || !ok || legacyMdl.JobName != "" || legacyMdl.SizeBytes != 0 || legacyMdl.ScannedNodes == nil || legacyMdl.UpdatedAt != "" {
		t.Fatalf("expected defaulted v4 fields on legacy model cache, got ok=%v err=%v mdl=%+v", ok, err, legacyMdl)
	}
	legacy, ok, err := st.GetCluster(ctx, "cls-v1")
	if err != nil || !ok {
		t.Fatalf("GetCluster cls-v1: ok=%v err=%v", ok, err)
	}
	if legacy.InventoryLevel != k8s.InventoryVerified || legacy.NodeSummary.CommonStaticTaints == nil || legacy.NodeSummary.RuntimeClasses == nil || legacy.Warnings == nil {
		t.Fatalf("expected defaulted v2 fields on legacy row, got %+v", legacy)
	}
	legacyDep, ok, err := st.GetDeployment(ctx, "dep-v1")
	if err != nil || !ok {
		t.Fatalf("GetDeployment dep-v1: ok=%v err=%v", ok, err)
	}
	if legacyDep.Roles != nil || legacyDep.Autoscaling != nil || legacyDep.PlanID != "" || legacyDep.ModelCacheVolumeID != "" {
		t.Fatalf("expected nil/empty v3 fields on legacy deployment, got %+v", legacyDep)
	}

	now := time.Now().UTC().Truncate(time.Millisecond)
	unverified := ClusterRecord{
		ID:             "cls-v2",
		Name:           "restricted-cluster",
		Ready:          true,
		K8sVersion:     "v1.31.0",
		InventoryLevel: k8s.InventoryUnverified,
		NodeSummary: k8s.ClusterNodeSummary{
			RuntimeClassStatus: k8s.InventoryUnverified,
			Warnings:           []string{"RBAC 403 on nodes"},
		},
		Warnings:  []string{"RBAC 403 on nodes"},
		CreatedAt: now,
	}
	if err := st.SaveCluster(ctx, unverified); err != nil {
		t.Fatalf("SaveCluster cls-v2: %v", err)
	}
	plan := DeploymentPlan{
		ID:            "pln-v3",
		ClusterID:     "cls-v2",
		Digest:        "sha256:v3digest",
		RequestJSON:   `{}`,
		Manifest:      `{}`,
		PreflightJSON: `{}`,
		CapacityJSON:  `{}`,
		CreatedAt:     now,
		ExpiresAt:     now.Add(30 * time.Minute),
	}
	if err := st.CreateDeploymentPlan(ctx, plan); err != nil {
		t.Fatalf("CreateDeploymentPlan pln-v3: %v", err)
	}
	v3Dep := DeploymentRecord{
		ID:                 "dep-v3",
		Name:               "pd-dep",
		ClusterID:          "cls-v2",
		Namespace:          "gpuvortex-run-pd",
		Model:              "Qwen/Qwen3-8B",
		Preset:             "dynamo-disagg",
		Engine:             "vllm",
		Replicas:           2,
		TensorPar:          2,
		Roles:              &DeploymentRoles{Prefill: &RoleConfig{Replicas: 2, TensorParallelSize: 2}, Decode: &RoleConfig{Replicas: 1, TensorParallelSize: 4}},
		Autoscaling:        &AutoscalingConfig{Enabled: false},
		PlanID:             plan.ID,
		ModelCacheVolumeID: "vol-cache",
		Status:             "ready",
		EndpointURL:        "http://svc",
		Manifest:           `{}`,
		CreatedAt:          now,
	}
	if err := st.SaveDeployment(ctx, v3Dep); err != nil {
		t.Fatalf("SaveDeployment dep-v3: %v", err)
	}
	estV5 := EstimateRun{
		ID:             "est-from-v1",
		Kind:           "replay",
		ClusterID:      "cls-v2",
		Model:          "Qwen/Qwen3-8B",
		RequestJSON:    `{"model":"Qwen/Qwen3-8B"}`,
		ResultJSON:     `{"ttftMs":31.2}`,
		Status:         "succeeded",
		RuntimeProfile: "aisimulate-engine-replay-v1",
		EngineVersion:  "0.8.4",
		CreatedAt:      now,
	}
	if err := st.CreateEstimateRun(ctx, estV5); err != nil {
		t.Fatalf("CreateEstimateRun after v1->v6: %v", err)
	}
	simV6 := SimulationRun{
		ID:           "sim-from-v1",
		DeploymentID: "dep-v3",
		ClusterID:    "cls-v2",
		Namespace:    "gpuvortex-run-pd",
		Status:       "succeeded",
		Config: SimulationConfig{
			DeploymentID: "dep-v3",
			TraceID:      "chat-short-1k",
			Concurrency:  4,
			RequestCount: 16,
		},
		Artifacts: []string{"profile_export_aiperf.json"},
		CreatedAt: now,
	}
	if err := st.CreateSimulationRun(ctx, simV6); err != nil {
		t.Fatalf("CreateSimulationRun after v1->v6: %v", err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("close upgraded store: %v", err)
	}

	// Reopening is idempotent and preserves v2 and v3 fields.
	reopened, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen upgraded store: %v", err)
	}
	defer reopened.Close()
	got, ok, err := reopened.GetCluster(ctx, "cls-v2")
	if err != nil || !ok {
		t.Fatalf("GetCluster cls-v2 after reopen: ok=%v err=%v", ok, err)
	}
	if got.InventoryLevel != k8s.InventoryUnverified || got.NodeSummary.RuntimeClassStatus != k8s.InventoryUnverified || len(got.Warnings) != 1 {
		t.Fatalf("unexpected cls-v2 after reopen: %+v", got)
	}
	gotDep, ok, err := reopened.GetDeployment(ctx, "dep-v3")
	if err != nil || !ok || gotDep.PlanID != "pln-v3" || gotDep.ModelCacheVolumeID != "vol-cache" || gotDep.Roles == nil || gotDep.Roles.Decode == nil || gotDep.Roles.Decode.TensorParallelSize != 4 {
		t.Fatalf("unexpected dep-v3 after reopen: ok=%v err=%v dep=%+v", ok, err, gotDep)
	}
	gotPlan, ok, err := reopened.GetDeploymentPlan(ctx, "pln-v3")
	if err != nil || !ok || gotPlan.Digest != "sha256:v3digest" {
		t.Fatalf("unexpected pln-v3 after reopen: ok=%v err=%v plan=%+v", ok, err, gotPlan)
	}
	gotEstV5, ok, err := reopened.GetEstimateRun(ctx, "est-from-v1")
	if err != nil || !ok || gotEstV5.Status != "succeeded" || gotEstV5.RuntimeProfile != "aisimulate-engine-replay-v1" {
		t.Fatalf("unexpected est-from-v1 after reopen: ok=%v err=%v est=%+v", ok, err, gotEstV5)
	}
	gotSimV6, ok, err := reopened.GetSimulationRun(ctx, "sim-from-v1")
	if err != nil || !ok || gotSimV6.Status != "succeeded" || gotSimV6.Config.TraceID != "chat-short-1k" {
		t.Fatalf("unexpected sim-from-v1 after reopen: ok=%v err=%v sim=%+v", ok, err, gotSimV6)
	}
	v7Tok := APIToken{
		ID:         "tok-from-v1",
		Name:       "post-upgrade",
		Prefix:     "gv-tok-tok-from-v1",
		SecretHash: "hash-from-v1",
		CreatedAt:  now,
	}
	if err := reopened.CreateAPIToken(ctx, v7Tok); err != nil {
		t.Fatalf("CreateAPIToken after v1->v7: %v", err)
	}
	if gotTok, ok, err := reopened.GetAPITokenByPrefix(ctx, v7Tok.Prefix); err != nil || !ok || gotTok.ID != v7Tok.ID {
		t.Fatalf("GetAPITokenByPrefix after v1->v7: ok=%v err=%v tok=%+v", ok, err, gotTok)
	}
	v9Cat := ModelCatalogEntry{
		ID:              "cat-from-v1",
		Name:            "Post Upgrade Model",
		RepoID:          "acme/from-v1-9b",
		Publisher:       "Acme",
		Task:            "Text Generation",
		Dtype:           "bf16",
		WeightGiB:       18.0,
		ContextLength:   16384,
		MaxOutputTokens: 4096,
		ParametersB:     9.0,
		InputTypes:      []string{"text"},
		OutputTypes:     []string{"text"},
		CreatedAt:       now,
		UpdatedAt:       now,
	}
	if _, err := reopened.CreateModelCatalogEntry(ctx, v9Cat); err != nil {
		t.Fatalf("CreateModelCatalogEntry after v1->v9: %v", err)
	}
	if got, ok, err := reopened.GetModelCatalogEntry(ctx, v9Cat.ID); err != nil || !ok || got.RepoID != v9Cat.RepoID {
		t.Fatalf("GetModelCatalogEntry after v1->v9: ok=%v err=%v got=%+v", ok, err, got)
	}
	if got, ok, err := reopened.GetModelCatalogEntryByRepoID(ctx, v9Cat.RepoID); err != nil || !ok || got.ID != v9Cat.ID {
		t.Fatalf("GetModelCatalogEntryByRepoID after v1->v9: ok=%v err=%v got=%+v", ok, err, got)
	}
}

func TestSQLiteMigrationV2ToV3(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy-v2.db")

	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy v2 sqlite: %v", err)
	}
	seedStmts := []string{
		`CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);`,
		`CREATE TABLE clusters (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			description TEXT NOT NULL DEFAULT '',
			kubeconfig_set INTEGER NOT NULL DEFAULT 0,
			kubeconfig TEXT NOT NULL DEFAULT '',
			ready INTEGER NOT NULL DEFAULT 0,
			k8s_version TEXT NOT NULL DEFAULT '',
			gpus_json TEXT NOT NULL DEFAULT '[]',
			node_summary_json TEXT NOT NULL DEFAULT '{}',
			inventory_level TEXT NOT NULL DEFAULT 'verified',
			warnings_json TEXT NOT NULL DEFAULT '[]',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployments (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL,
			model TEXT NOT NULL,
			preset TEXT NOT NULL,
			engine TEXT NOT NULL,
			replicas INTEGER NOT NULL,
			tensor_parallel_size INTEGER NOT NULL,
			status TEXT NOT NULL,
			endpoint_url TEXT NOT NULL,
			manifest TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (2, '2026-01-02T00:00:00Z');`,
		`INSERT INTO deployments (id, name, cluster_id, namespace, model, preset, engine, replicas, tensor_parallel_size, status, endpoint_url, manifest, created_at)
		 VALUES ('dep-v2', 'v2-dep', 'cls-1', 'gpuvortex-run-v2', 'Qwen/Qwen3-8B', 'dynamo-agg', 'vllm', 2, 2, 'ready', 'http://svc', '{}', '2026-01-02T00:00:00Z');`,
	}
	for _, stmt := range seedStmts {
		if _, err := rawDB.ExecContext(ctx, stmt); err != nil {
			_ = rawDB.Close()
			t.Fatalf("seed legacy v2 schema: %v", err)
		}
	}
	if err := rawDB.Close(); err != nil {
		t.Fatalf("close legacy v2 db: %v", err)
	}

	st, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("upgrade v2 to v7: %v", err)
	}
	defer st.Close()
	ver, err := st.SchemaVersion(ctx)
	if err != nil || ver != 9 {
		t.Fatalf("expected upgraded schema version 9, got %d err=%v", ver, err)
	}
	gotDep, ok, err := st.GetDeployment(ctx, "dep-v2")
	if err != nil || !ok {
		t.Fatalf("GetDeployment dep-v2: ok=%v err=%v", ok, err)
	}
	if gotDep.Roles != nil || gotDep.Autoscaling != nil || gotDep.PlanID != "" || gotDep.ModelCacheVolumeID != "" {
		t.Fatalf("expected default v3 fields on legacy v2 deployment, got %+v", gotDep)
	}
	plan := DeploymentPlan{
		ID:            "pln-from-v2",
		ClusterID:     "cls-1",
		Digest:        "sha256:fromv2",
		RequestJSON:   `{}`,
		Manifest:      `{}`,
		PreflightJSON: `{}`,
		CapacityJSON:  `{}`,
		CreatedAt:     time.Now().UTC(),
		ExpiresAt:     time.Now().UTC().Add(30 * time.Minute),
	}
	if err := st.CreateDeploymentPlan(ctx, plan); err != nil {
		t.Fatalf("CreateDeploymentPlan after v2->v3: %v", err)
	}
	if _, ok, err := st.GetDeploymentPlan(ctx, plan.ID); err != nil || !ok {
		t.Fatalf("expected plan saved after v2->v3 upgrade, ok=%v err=%v", ok, err)
	}
}

func TestMemoryStoreCRUD(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	defer st.Close()

	cls := ClusterRecord{
		ID:        "cls-1",
		Name:      "local",
		Warnings:  []string{"initial"},
		CreatedAt: time.Now().UTC(),
		NodeSummary: k8s.ClusterNodeSummary{
			CommonStaticTaints: []k8s.NodeTaint{{Key: "nvidia.com/gpu", Value: "present", Effect: "NoSchedule"}},
			RuntimeClasses:     []string{"nvidia"},
			Warnings:           []string{"sum-warn"},
		},
	}
	if err := st.SaveCluster(ctx, cls); err != nil {
		t.Fatalf("SaveCluster: %v", err)
	}
	// Mutating caller slices must not leak into MemoryStore.
	cls.Warnings[0] = "mutated"
	cls.NodeSummary.RuntimeClasses[0] = "mutated"
	cls.NodeSummary.CommonStaticTaints[0].Key = "mutated"

	got, ok, err := st.GetCluster(ctx, "cls-1")
	if err != nil || !ok {
		t.Fatalf("GetCluster: ok=%v err=%v", ok, err)
	}
	if got.InventoryLevel != k8s.InventoryVerified {
		t.Fatalf("expected default inventoryLevel verified, got %q", got.InventoryLevel)
	}
	if got.Warnings[0] != "initial" || got.NodeSummary.RuntimeClasses[0] != "nvidia" || got.NodeSummary.CommonStaticTaints[0].Key != "nvidia.com/gpu" {
		t.Fatalf("expected deep-copied cluster record, got %+v", got)
	}
	if list, err := st.ListClusters(ctx); err != nil || len(list) != 1 {
		t.Fatalf("ListClusters: %v %v", list, err)
	}
	if deleted, err := st.DeleteCluster(ctx, "cls-1"); err != nil || !deleted {
		t.Fatalf("DeleteCluster: %v %v", deleted, err)
	}
	if _, ok, _ := st.GetCluster(ctx, "cls-1"); ok {
		t.Fatal("expected cluster to be deleted")
	}

	dep := DeploymentRecord{
		ID:        "dep-mem",
		Name:      "pd-mem",
		ClusterID: "cls-1",
		Roles: &DeploymentRoles{
			Prefill: &RoleConfig{Replicas: 2, TensorParallelSize: 2, EngineArgs: []string{"--flag-a"}},
		},
		Autoscaling: &AutoscalingConfig{Enabled: false, MinReplicas: 1, MaxReplicas: 2},
		PlanID:      "pln-mem",
		CreatedAt:   time.Now().UTC(),
	}
	if err := st.SaveDeployment(ctx, dep); err != nil {
		t.Fatalf("SaveDeployment: %v", err)
	}
	// Mutating caller pointers/slices must not leak into MemoryStore.
	dep.Roles.Prefill.EngineArgs[0] = "mutated"
	dep.Autoscaling.Enabled = true
	gotDep, ok, err := st.GetDeployment(ctx, "dep-mem")
	if err != nil || !ok {
		t.Fatalf("GetDeployment: ok=%v err=%v", ok, err)
	}
	if gotDep.Roles.Prefill.EngineArgs[0] != "--flag-a" || gotDep.Autoscaling.Enabled {
		t.Fatalf("expected deep-copied deployment record, got %+v %+v", gotDep.Roles.Prefill, gotDep.Autoscaling)
	}

	plan := DeploymentPlan{
		ID:        "pln-mem",
		ClusterID: "cls-1",
		Digest:    "sha256:mem",
		CreatedAt: time.Now().UTC(),
		ExpiresAt: time.Now().UTC().Add(30 * time.Minute),
	}
	if err := st.CreateDeploymentPlan(ctx, plan); err != nil {
		t.Fatalf("CreateDeploymentPlan: %v", err)
	}
	gotPlan, ok, err := st.GetDeploymentPlan(ctx, "pln-mem")
	if err != nil || !ok || gotPlan.Digest != "sha256:mem" {
		t.Fatalf("GetDeploymentPlan: ok=%v err=%v plan=%+v", ok, err, gotPlan)
	}

	vol := VolumeRecord{
		ID:        "vol-mem",
		ClusterID: "cls-1",
		Name:      "mem-vol",
		Kind:      "nfs",
		Namespace: "gpuvortex-storage",
		Capacity:  "100Gi",
		CreatedAt: time.Now().UTC(),
	}
	if err := st.SaveVolume(ctx, vol); err != nil {
		t.Fatalf("SaveVolume: %v", err)
	}
	gotVol, ok, err := st.GetVolume(ctx, "vol-mem")
	if err != nil || !ok || gotVol.Status != "ready" {
		t.Fatalf("expected default volume status ready, got ok=%v err=%v vol=%+v", ok, err, gotVol)
	}
	gotVol.Status = "deleting"
	if updated, err := st.UpdateVolume(ctx, gotVol); err != nil || !updated {
		t.Fatalf("UpdateVolume: updated=%v err=%v", updated, err)
	}
	if updated, err := st.UpdateVolume(ctx, VolumeRecord{ID: "vol-absent"}); err != nil || updated {
		t.Fatalf("expected false updating missing volume, got updated=%v err=%v", updated, err)
	}

	mdl := ModelCacheRecord{
		ID:           "mdl-mem",
		ClusterID:    "cls-1",
		VolumeID:     "vol-mem",
		RepoID:       "Qwen/Qwen3-8B",
		Revision:     "main",
		Status:       "pending",
		JobName:      "gv-cache-dl-mdl-mem",
		ScannedNodes: []string{"node-a"},
		CreatedAt:    time.Now().UTC(),
	}
	if err := st.SaveModelCache(ctx, mdl); err != nil {
		t.Fatalf("SaveModelCache: %v", err)
	}
	mdl.ScannedNodes[0] = "mutated"
	gotMdl, ok, err := st.GetModelCache(ctx, "mdl-mem")
	if err != nil || !ok || gotMdl.ScannedNodes[0] != "node-a" {
		t.Fatalf("expected deep-copied ScannedNodes, got ok=%v err=%v mdl=%+v", ok, err, gotMdl)
	}
	gotMdl.Status = "ready"
	gotMdl.SizeBytes = 4096
	if updated, err := st.UpdateModelCache(ctx, gotMdl); err != nil || !updated {
		t.Fatalf("UpdateModelCache: updated=%v err=%v", updated, err)
	}
	if updated, err := st.UpdateModelCache(ctx, ModelCacheRecord{ID: "mdl-absent"}); err != nil || updated {
		t.Fatalf("expected false updating missing model cache, got updated=%v err=%v", updated, err)
	}
	gotMdl2, _, _ := st.GetModelCache(ctx, "mdl-mem")
	if gotMdl2.Status != "ready" || gotMdl2.SizeBytes != 4096 {
		t.Fatalf("unexpected updated model cache: %+v", gotMdl2)
	}

	now := time.Now().UTC().Truncate(time.Millisecond)
	if err := st.CreateEstimateRun(ctx, EstimateRun{
		ID:             "est-a",
		Kind:           "replay",
		Model:          "Qwen/Qwen3-8B",
		Status:         "succeeded",
		RuntimeProfile: "aisimulate-engine-replay-v1",
		CreatedAt:      now,
	}); err != nil {
		t.Fatalf("CreateEstimateRun est-a: %v", err)
	}
	if err := st.CreateEstimateRun(ctx, EstimateRun{
		ID:             "est-b",
		Kind:           "recommend",
		Model:          "Qwen/Qwen3-8B",
		Status:         "failed",
		RuntimeProfile: "aisimulate-engine-replay-v1",
		ErrorDetail:    "boom",
		CreatedAt:      now.Add(time.Second),
	}); err != nil {
		t.Fatalf("CreateEstimateRun est-b: %v", err)
	}
	gotEstA, ok, err := st.GetEstimateRun(ctx, "est-a")
	if err != nil || !ok || gotEstA.RequestJSON != "{}" || gotEstA.ResultJSON != "{}" {
		t.Fatalf("expected normalized JSON defaults on MemoryStore estimate run, got ok=%v err=%v run=%+v", ok, err, gotEstA)
	}
	if _, ok, err := st.GetEstimateRun(ctx, "est-absent"); err != nil || ok {
		t.Fatalf("expected missing estimate run false, got ok=%v err=%v", ok, err)
	}
	estList, err := st.ListEstimateRuns(ctx)
	if err != nil || len(estList) != 2 || estList[0].ID != "est-b" || estList[1].ID != "est-a" {
		t.Fatalf("expected estimate runs sorted newest-first, got %+v err=%v", estList, err)
	}

	sim := SimulationRun{
		ID:           "sim-mem",
		DeploymentID: "dep-mem",
		ClusterID:    "cls-1",
		Namespace:    "gpuvortex-run-mem",
		Status:       "pending",
		Config: SimulationConfig{
			DeploymentID: "dep-mem",
			TraceID:      "chat-short-1k",
			Concurrency:  4,
			RequestCount: 32,
		},
		ClientMetrics: &ClientMetrics{TTFTAvgMs: 12.5, CompletedRequests: 32},
		Artifacts:     []string{"profile_export_aiperf.json"},
		CreatedAt:     time.Now().UTC(),
	}
	if err := st.CreateSimulationRun(ctx, sim); err != nil {
		t.Fatalf("CreateSimulationRun: %v", err)
	}
	// Mutating caller pointers/slices must not leak into MemoryStore.
	sim.ClientMetrics.TTFTAvgMs = 999.0
	sim.Artifacts[0] = "mutated"
	gotSim, ok, err := st.GetSimulationRun(ctx, "sim-mem")
	if err != nil || !ok || gotSim.ClientMetrics == nil || gotSim.ClientMetrics.TTFTAvgMs != 12.5 || gotSim.Artifacts[0] != "profile_export_aiperf.json" {
		t.Fatalf("expected deep-copied SimulationRun, got ok=%v err=%v sim=%+v", ok, err, gotSim)
	}
	gotSim.Status = "succeeded"
	if updated, err := st.UpdateSimulationRun(ctx, gotSim); err != nil || !updated {
		t.Fatalf("UpdateSimulationRun: updated=%v err=%v", updated, err)
	}
	if updated, err := st.UpdateSimulationRun(ctx, SimulationRun{ID: "sim-absent"}); err != nil || updated {
		t.Fatalf("expected false updating missing simulation run, got updated=%v err=%v", updated, err)
	}
	if list, err := st.ListSimulationRuns(ctx); err != nil || len(list) != 1 || list[0].Status != "succeeded" {
		t.Fatalf("ListSimulationRuns: %+v err=%v", list, err)
	}
	if deleted, err := st.DeleteSimulationRun(ctx, "sim-mem"); err != nil || !deleted {
		t.Fatalf("DeleteSimulationRun: deleted=%v err=%v", deleted, err)
	}
	if _, ok, _ := st.GetSimulationRun(ctx, "sim-mem"); ok {
		t.Fatal("expected simulation run to be deleted")
	}

	baseNow := time.Now().UTC().Truncate(time.Millisecond)
	exp := baseNow.Add(time.Hour)
	memTok := APIToken{
		ID:         "mem-tok-1",
		Name:       "memory-token",
		Prefix:     "gv-tok-mem-tok-1",
		SecretHash: "mem-hash-1",
		ExpiresAt:  &exp,
		CreatedAt:  baseNow,
	}
	if err := st.CreateAPIToken(ctx, memTok); err != nil {
		t.Fatalf("CreateAPIToken: %v", err)
	}
	// Mutating caller pointer must not leak into MemoryStore.
	exp = exp.Add(48 * time.Hour)
	if err := st.CreateAPIToken(ctx, memTok); err == nil {
		t.Fatal("expected duplicate ID error")
	}
	if err := st.CreateAPIToken(ctx, APIToken{ID: "mem-tok-2", Prefix: memTok.Prefix, CreatedAt: baseNow}); err == nil {
		t.Fatal("expected duplicate prefix error")
	}
	gotTok, ok, err := st.GetAPITokenByPrefix(ctx, memTok.Prefix)
	if err != nil || !ok || gotTok.ExpiresAt == nil || !gotTok.ExpiresAt.Equal(baseNow.Add(time.Hour)) {
		t.Fatalf("expected deep-copied APIToken ExpiresAt, got ok=%v err=%v tok=%+v", ok, err, gotTok)
	}
	// Mutating returned pointer must not leak into MemoryStore.
	*gotTok.ExpiresAt = baseNow.Add(72 * time.Hour)
	touchAt := baseNow.Add(2 * time.Minute)
	if err := st.TouchAPIToken(ctx, memTok.ID, touchAt); err != nil {
		t.Fatalf("TouchAPIToken: %v", err)
	}
	revAt := baseNow.Add(3 * time.Minute)
	if revoked, err := st.RevokeAPIToken(ctx, memTok.ID, revAt); err != nil || !revoked {
		t.Fatalf("RevokeAPIToken: revoked=%v err=%v", revoked, err)
	}
	if revoked, err := st.RevokeAPIToken(ctx, memTok.ID, revAt.Add(time.Hour)); err != nil || !revoked {
		t.Fatalf("RevokeAPIToken idempotent: revoked=%v err=%v", revoked, err)
	}
	if revoked, err := st.RevokeAPIToken(ctx, "missing", revAt); err != nil || revoked {
		t.Fatalf("expected false revoking missing token, got revoked=%v err=%v", revoked, err)
	}
	checkTok, ok, err := st.GetAPIToken(ctx, memTok.ID)
	if err != nil || !ok {
		t.Fatalf("GetAPIToken: ok=%v err=%v", ok, err)
	}
	if checkTok.ExpiresAt == nil || !checkTok.ExpiresAt.Equal(baseNow.Add(time.Hour)) {
		t.Fatalf("returned pointer mutation leaked into MemoryStore: %+v", checkTok.ExpiresAt)
	}
	if checkTok.LastUsedAt == nil || !checkTok.LastUsedAt.Equal(touchAt) {
		t.Fatalf("unexpected LastUsedAt: %+v", checkTok.LastUsedAt)
	}
	if checkTok.RevokedAt == nil || !checkTok.RevokedAt.Equal(revAt) {
		t.Fatalf("unexpected RevokedAt: %+v", checkTok.RevokedAt)
	}
	if list, err := st.ListAPITokens(ctx); err != nil || len(list) != 1 {
		t.Fatalf("ListAPITokens: len=%d err=%v", len(list), err)
	}
}

func TestSQLiteMigrationV3ToV4(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy-v3.db")

	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy v3 sqlite: %v", err)
	}
	seedStmts := []string{
		`CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);`,
		`CREATE TABLE clusters (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			description TEXT NOT NULL DEFAULT '',
			kubeconfig_set INTEGER NOT NULL DEFAULT 0,
			kubeconfig TEXT NOT NULL DEFAULT '',
			ready INTEGER NOT NULL DEFAULT 0,
			k8s_version TEXT NOT NULL DEFAULT '',
			gpus_json TEXT NOT NULL DEFAULT '[]',
			node_summary_json TEXT NOT NULL DEFAULT '{}',
			inventory_level TEXT NOT NULL DEFAULT 'verified',
			warnings_json TEXT NOT NULL DEFAULT '[]',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployments (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL,
			model TEXT NOT NULL,
			preset TEXT NOT NULL,
			engine TEXT NOT NULL,
			replicas INTEGER NOT NULL,
			tensor_parallel_size INTEGER NOT NULL,
			roles_json TEXT NOT NULL DEFAULT '{}',
			autoscaling_json TEXT NOT NULL DEFAULT '{}',
			plan_id TEXT NOT NULL DEFAULT '',
			volume_id TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL,
			endpoint_url TEXT NOT NULL,
			manifest TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployment_plans (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			digest TEXT NOT NULL,
			request_json TEXT NOT NULL,
			manifest TEXT NOT NULL,
			preflight_json TEXT NOT NULL,
			capacity_json TEXT NOT NULL,
			created_at TEXT NOT NULL,
			expires_at TEXT NOT NULL
		);`,
		`CREATE TABLE volumes (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			name TEXT NOT NULL,
			kind TEXT NOT NULL,
			namespace TEXT NOT NULL,
			capacity TEXT NOT NULL,
			path TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE model_cache (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			volume_id TEXT NOT NULL DEFAULT '',
			repo_id TEXT NOT NULL,
			revision TEXT NOT NULL,
			status TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (2, '2026-01-02T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (3, '2026-01-03T00:00:00Z');`,
		`INSERT INTO volumes (id, cluster_id, name, kind, namespace, capacity, path, created_at)
		 VALUES ('vol-v3', 'cls-1', 'v3-nfs', 'nfs', 'gpuvortex-storage', '200Gi', '/mnt/nfs', '2026-01-03T00:00:00Z');`,
		`INSERT INTO model_cache (id, cluster_id, volume_id, repo_id, revision, status, created_at)
		 VALUES ('mdl-v3', 'cls-1', 'vol-v3', 'Qwen/Qwen3-8B', 'main', 'failed', '2026-01-03T00:00:00Z');`,
	}
	for _, stmt := range seedStmts {
		if _, err := rawDB.ExecContext(ctx, stmt); err != nil {
			_ = rawDB.Close()
			t.Fatalf("seed legacy v3 schema: %v", err)
		}
	}
	if err := rawDB.Close(); err != nil {
		t.Fatalf("close legacy v3 db: %v", err)
	}

	st, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("upgrade v3 to v7: %v", err)
	}
	ver, err := st.SchemaVersion(ctx)
	if err != nil || ver != 9 {
		t.Fatalf("expected upgraded schema version 9, got %d err=%v", ver, err)
	}
	vol, ok, err := st.GetVolume(ctx, "vol-v3")
	if err != nil || !ok || vol.Status != "ready" || vol.LastScanAt != "" {
		t.Fatalf("expected default v4 fields on v3 volume, got ok=%v err=%v vol=%+v", ok, err, vol)
	}
	mdl, ok, err := st.GetModelCache(ctx, "mdl-v3")
	if err != nil || !ok || mdl.Status != "failed" || mdl.ScannedNodes == nil || len(mdl.ScannedNodes) != 0 {
		t.Fatalf("expected default v4 fields on v3 model_cache, got ok=%v err=%v mdl=%+v", ok, err, mdl)
	}

	nowStr := time.Now().UTC().Format(time.RFC3339Nano)
	vol.LastScanAt = nowStr
	mdl.Status = "ready"
	mdl.JobName = "gv-cache-dl-mdl-v3"
	mdl.SizeBytes = 9999
	mdl.ScannedNodes = []string{"node-1", "node-2"}
	mdl.UpdatedAt = nowStr
	if updated, err := st.UpdateVolume(ctx, vol); err != nil || !updated {
		t.Fatalf("UpdateVolume after v3->v4: updated=%v err=%v", updated, err)
	}
	if updated, err := st.UpdateModelCache(ctx, mdl); err != nil || !updated {
		t.Fatalf("UpdateModelCache after v3->v4: updated=%v err=%v", updated, err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("close upgraded v4 store: %v", err)
	}

	// Reopening is idempotent and preserves all v4 fields.
	reopened, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen v4 store: %v", err)
	}
	defer reopened.Close()
	gotVol, ok, err := reopened.GetVolume(ctx, "vol-v3")
	if err != nil || !ok || gotVol.LastScanAt != nowStr {
		t.Fatalf("unexpected volume after v4 reopen: ok=%v err=%v vol=%+v", ok, err, gotVol)
	}
	gotMdl, ok, err := reopened.GetModelCache(ctx, "mdl-v3")
	if err != nil || !ok || gotMdl.JobName != "gv-cache-dl-mdl-v3" || gotMdl.SizeBytes != 9999 || len(gotMdl.ScannedNodes) != 2 || gotMdl.UpdatedAt != nowStr {
		t.Fatalf("unexpected model_cache after v4 reopen: ok=%v err=%v mdl=%+v", ok, err, gotMdl)
	}
}

func TestSQLiteMigrationV4ToV5(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy-v4.db")

	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy v4 sqlite: %v", err)
	}
	seedStmts := []string{
		`CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);`,
		`CREATE TABLE clusters (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			description TEXT NOT NULL DEFAULT '',
			kubeconfig_set INTEGER NOT NULL DEFAULT 0,
			kubeconfig TEXT NOT NULL DEFAULT '',
			ready INTEGER NOT NULL DEFAULT 0,
			k8s_version TEXT NOT NULL DEFAULT '',
			gpus_json TEXT NOT NULL DEFAULT '[]',
			node_summary_json TEXT NOT NULL DEFAULT '{}',
			inventory_level TEXT NOT NULL DEFAULT 'verified',
			warnings_json TEXT NOT NULL DEFAULT '[]',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployments (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL,
			model TEXT NOT NULL,
			preset TEXT NOT NULL,
			engine TEXT NOT NULL,
			replicas INTEGER NOT NULL,
			tensor_parallel_size INTEGER NOT NULL,
			roles_json TEXT NOT NULL DEFAULT '{}',
			autoscaling_json TEXT NOT NULL DEFAULT '{}',
			plan_id TEXT NOT NULL DEFAULT '',
			volume_id TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL,
			endpoint_url TEXT NOT NULL,
			manifest TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployment_plans (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			digest TEXT NOT NULL,
			request_json TEXT NOT NULL,
			manifest TEXT NOT NULL,
			preflight_json TEXT NOT NULL,
			capacity_json TEXT NOT NULL,
			created_at TEXT NOT NULL,
			expires_at TEXT NOT NULL
		);`,
		`CREATE TABLE volumes (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			name TEXT NOT NULL,
			kind TEXT NOT NULL,
			namespace TEXT NOT NULL,
			capacity TEXT NOT NULL,
			path TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL DEFAULT 'ready',
			last_scan_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE model_cache (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			volume_id TEXT NOT NULL DEFAULT '',
			repo_id TEXT NOT NULL,
			revision TEXT NOT NULL,
			status TEXT NOT NULL,
			job_name TEXT NOT NULL DEFAULT '',
			size_bytes INTEGER NOT NULL DEFAULT 0,
			failure_detail TEXT NOT NULL DEFAULT '',
			scanned_nodes_json TEXT NOT NULL DEFAULT '[]',
			updated_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (2, '2026-01-02T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (3, '2026-01-03T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (4, '2026-01-04T00:00:00Z');`,
		`INSERT INTO clusters (id, name, description, kubeconfig_set, kubeconfig, ready, k8s_version, gpus_json, created_at)
		 VALUES ('cls-v4', 'v4-cluster', 'existing', 0, '', 1, 'v1.31.4', '[]', '2026-01-04T00:00:00Z');`,
		`INSERT INTO deployments (id, name, cluster_id, namespace, model, preset, engine, replicas, tensor_parallel_size, status, endpoint_url, manifest, created_at)
		 VALUES ('dep-v4', 'v4-dep', 'cls-v4', 'gpuvortex-run-v4', 'Qwen/Qwen3-8B', 'dynamo-agg', 'vllm', 1, 2, 'ready', 'http://svc', '{}', '2026-01-04T00:00:00Z');`,
		`INSERT INTO deployment_plans (id, cluster_id, digest, request_json, manifest, preflight_json, capacity_json, created_at, expires_at)
		 VALUES ('pln-v4', 'cls-v4', 'sha256:v4', '{}', '{}', '{}', '{}', '2026-01-04T00:00:00Z', '2026-01-05T00:00:00Z');`,
		`INSERT INTO volumes (id, cluster_id, name, kind, namespace, capacity, path, status, last_scan_at, created_at)
		 VALUES ('vol-v4', 'cls-v4', 'v4-pvc', 'pvc', 'gpuvortex-storage', '500Gi', '/cache', 'ready', '2026-01-04T01:00:00Z', '2026-01-04T00:00:00Z');`,
		`INSERT INTO model_cache (id, cluster_id, volume_id, repo_id, revision, status, job_name, size_bytes, created_at)
		 VALUES ('mdl-v4', 'cls-v4', 'vol-v4', 'Qwen/Qwen3-8B', 'main', 'ready', 'job-v4', 12345, '2026-01-04T00:00:00Z');`,
	}
	for _, stmt := range seedStmts {
		if _, err := rawDB.ExecContext(ctx, stmt); err != nil {
			_ = rawDB.Close()
			t.Fatalf("seed legacy v4 schema: %v", err)
		}
	}
	if err := rawDB.Close(); err != nil {
		t.Fatalf("close legacy v4 db: %v", err)
	}

	st, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("upgrade v4 to v7: %v", err)
	}
	ver, err := st.SchemaVersion(ctx)
	if err != nil || ver != 9 {
		t.Fatalf("expected upgraded schema version 9, got %d err=%v", ver, err)
	}
	// Existing v4 rows stay completely intact.
	if _, ok, err := st.GetCluster(ctx, "cls-v4"); err != nil || !ok {
		t.Fatalf("expected cls-v4 intact, ok=%v err=%v", ok, err)
	}
	if _, ok, err := st.GetDeployment(ctx, "dep-v4"); err != nil || !ok {
		t.Fatalf("expected dep-v4 intact, ok=%v err=%v", ok, err)
	}
	if _, ok, err := st.GetDeploymentPlan(ctx, "pln-v4"); err != nil || !ok {
		t.Fatalf("expected pln-v4 intact, ok=%v err=%v", ok, err)
	}
	if gotVol, ok, err := st.GetVolume(ctx, "vol-v4"); err != nil || !ok || gotVol.LastScanAt != "2026-01-04T01:00:00Z" {
		t.Fatalf("expected vol-v4 intact, ok=%v err=%v vol=%+v", ok, err, gotVol)
	}
	if gotMdl, ok, err := st.GetModelCache(ctx, "mdl-v4"); err != nil || !ok || gotMdl.SizeBytes != 12345 {
		t.Fatalf("expected mdl-v4 intact, ok=%v err=%v mdl=%+v", ok, err, gotMdl)
	}

	now := time.Now().UTC().Truncate(time.Millisecond)
	run1 := EstimateRun{
		ID:             "est-v4-1",
		Kind:           "support",
		ClusterID:      "cls-v4",
		Model:          "Qwen/Qwen3-8B",
		RequestJSON:    `{"model":"Qwen/Qwen3-8B"}`,
		ResultJSON:     `{"supported":true}`,
		Status:         "succeeded",
		RuntimeProfile: "aisimulate-engine-replay-v1",
		EngineVersion:  "0.8.4",
		CreatedAt:      now,
	}
	run2 := EstimateRun{
		ID:             "est-v4-2",
		Kind:           "replay",
		ClusterID:      "cls-v4",
		Model:          "Qwen/Qwen3-8B",
		RequestJSON:    `{"model":"Qwen/Qwen3-8B","engine":"vllm"}`,
		ResultJSON:     `{}`,
		Status:         "canceled",
		RuntimeProfile: "aisimulate-engine-replay-v1",
		ErrorDetail:    "context canceled",
		CreatedAt:      now.Add(time.Second),
	}
	if err := st.CreateEstimateRun(ctx, run1); err != nil {
		t.Fatalf("CreateEstimateRun run1: %v", err)
	}
	if err := st.CreateEstimateRun(ctx, run2); err != nil {
		t.Fatalf("CreateEstimateRun run2: %v", err)
	}
	simRun := SimulationRun{
		ID:            "sim-v7",
		DeploymentID:  "dep-v4",
		ClusterID:     "cls-v4",
		Namespace:     "gpuvortex-run-v4",
		Status:        "pending",
		RunnerPodName: "gv-sim-sim-v7",
		Config: SimulationConfig{
			DeploymentID: "dep-v4",
			TraceID:      "rag-shared-prefix-4k",
			Concurrency:  16,
			RequestCount: 128,
			InputTokens:  4096,
			OutputTokens: 256,
			Streaming:    true,
		},
		Artifacts: []string{},
		CreatedAt: now,
	}
	if err := st.CreateSimulationRun(ctx, simRun); err != nil {
		t.Fatalf("CreateSimulationRun after v4->v7: %v", err)
	}
	simRun.Status = "succeeded"
	simRun.ClientMetrics = &ClientMetrics{
		TTFTAvgMs:              55.0,
		OutputThroughputTokSec: 1200.5,
		CompletedRequests:      128,
	}
	simRun.Artifacts = []string{"profile_export_aiperf.json", "inputs.json"}
	if updated, err := st.UpdateSimulationRun(ctx, simRun); err != nil || !updated {
		t.Fatalf("UpdateSimulationRun after v4->v7: updated=%v err=%v", updated, err)
	}
	exp := now.Add(7 * 24 * time.Hour)
	tok := APIToken{
		ID:         "v7tok01",
		Name:       "automation",
		Prefix:     "gv-tok-v7tok01",
		SecretHash: "sha256hexvalue",
		ExpiresAt:  &exp,
		CreatedAt:  now,
	}
	if err := st.CreateAPIToken(ctx, tok); err != nil {
		t.Fatalf("CreateAPIToken after v4->v7: %v", err)
	}
	usedAt := now.Add(time.Minute)
	if err := st.TouchAPIToken(ctx, tok.ID, usedAt); err != nil {
		t.Fatalf("TouchAPIToken after v4->v7: %v", err)
	}
	revokedAt := now.Add(2 * time.Minute)
	if revoked, err := st.RevokeAPIToken(ctx, tok.ID, revokedAt); err != nil || !revoked {
		t.Fatalf("RevokeAPIToken after v4->v7: revoked=%v err=%v", revoked, err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("close upgraded v7 store: %v", err)
	}

	// Reopening is idempotent and preserves estimate_runs, simulation_runs, api_tokens, and pre-existing v4 rows.
	reopened, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen v7 store: %v", err)
	}
	defer reopened.Close()
	ver2, err := reopened.SchemaVersion(ctx)
	if err != nil || ver2 != 9 {
		t.Fatalf("expected schema version 9 after reopen, got %d err=%v", ver2, err)
	}
	runs, err := reopened.ListEstimateRuns(ctx)
	if err != nil || len(runs) != 2 || runs[0].ID != "est-v4-2" || runs[1].ID != "est-v4-1" {
		t.Fatalf("unexpected estimate runs after v7 reopen: %+v err=%v", runs, err)
	}
	if runs[0].Status != "canceled" || runs[0].ErrorDetail != "context canceled" {
		t.Fatalf("unexpected canceled run after reopen: %+v", runs[0])
	}
	gotDep, ok, err := reopened.GetDeployment(ctx, "dep-v4")
	if err != nil || !ok || gotDep.Name != "v4-dep" {
		t.Fatalf("expected legacy v4 deployment preserved, got ok=%v err=%v dep=%+v", ok, err, gotDep)
	}
	gotSim, ok, err := reopened.GetSimulationRun(ctx, "sim-v7")
	if err != nil || !ok || gotSim.Status != "succeeded" || gotSim.ClientMetrics == nil || gotSim.ClientMetrics.CompletedRequests != 128 || len(gotSim.Artifacts) != 2 {
		t.Fatalf("unexpected simulation run after v7 reopen: ok=%v err=%v sim=%+v", ok, err, gotSim)
	}
	gotTok, ok, err := reopened.GetAPITokenByPrefix(ctx, tok.Prefix)
	if err != nil || !ok {
		t.Fatalf("GetAPITokenByPrefix after v7 reopen: ok=%v err=%v", ok, err)
	}
	if gotTok.Name != tok.Name || gotTok.SecretHash != tok.SecretHash || gotTok.LastUsedAt == nil || !gotTok.LastUsedAt.Equal(usedAt) || gotTok.RevokedAt == nil || !gotTok.RevokedAt.Equal(revokedAt) {
		t.Fatalf("unexpected api token after v7 reopen: %+v", gotTok)
	}
}

func TestSQLiteMigrationV5ToV6(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy-v5.db")

	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy v5 sqlite: %v", err)
	}
	seedStmts := []string{
		`CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);`,
		`CREATE TABLE clusters (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			description TEXT NOT NULL DEFAULT '',
			kubeconfig_set INTEGER NOT NULL DEFAULT 0,
			kubeconfig TEXT NOT NULL DEFAULT '',
			ready INTEGER NOT NULL DEFAULT 0,
			k8s_version TEXT NOT NULL DEFAULT '',
			gpus_json TEXT NOT NULL DEFAULT '[]',
			node_summary_json TEXT NOT NULL DEFAULT '{}',
			inventory_level TEXT NOT NULL DEFAULT 'verified',
			warnings_json TEXT NOT NULL DEFAULT '[]',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployments (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL,
			model TEXT NOT NULL,
			preset TEXT NOT NULL,
			engine TEXT NOT NULL,
			replicas INTEGER NOT NULL,
			tensor_parallel_size INTEGER NOT NULL,
			roles_json TEXT NOT NULL DEFAULT '{}',
			autoscaling_json TEXT NOT NULL DEFAULT '{}',
			plan_id TEXT NOT NULL DEFAULT '',
			volume_id TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL,
			endpoint_url TEXT NOT NULL,
			manifest TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployment_plans (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			digest TEXT NOT NULL,
			request_json TEXT NOT NULL,
			manifest TEXT NOT NULL,
			preflight_json TEXT NOT NULL,
			capacity_json TEXT NOT NULL,
			created_at TEXT NOT NULL,
			expires_at TEXT NOT NULL
		);`,
		`CREATE TABLE volumes (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			name TEXT NOT NULL,
			kind TEXT NOT NULL,
			namespace TEXT NOT NULL,
			capacity TEXT NOT NULL,
			path TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL DEFAULT 'ready',
			last_scan_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE model_cache (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			volume_id TEXT NOT NULL DEFAULT '',
			repo_id TEXT NOT NULL,
			revision TEXT NOT NULL,
			status TEXT NOT NULL,
			job_name TEXT NOT NULL DEFAULT '',
			size_bytes INTEGER NOT NULL DEFAULT 0,
			failure_detail TEXT NOT NULL DEFAULT '',
			scanned_nodes_json TEXT NOT NULL DEFAULT '[]',
			updated_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE estimate_runs (
			id TEXT PRIMARY KEY,
			kind TEXT NOT NULL,
			cluster_id TEXT NOT NULL DEFAULT '',
			model TEXT NOT NULL,
			request_json TEXT NOT NULL,
			result_json TEXT NOT NULL DEFAULT '{}',
			status TEXT NOT NULL,
			runtime_profile TEXT NOT NULL,
			engine_version TEXT NOT NULL DEFAULT '',
			error_detail TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE INDEX idx_estimate_runs_created ON estimate_runs(created_at);`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (2, '2026-01-02T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (3, '2026-01-03T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (4, '2026-01-04T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (5, '2026-01-05T00:00:00Z');`,
		`INSERT INTO estimate_runs (id, kind, cluster_id, model, request_json, result_json, status, runtime_profile, engine_version, error_detail, created_at)
		 VALUES ('est-v5-seed', 'replay', 'cls-v5', 'Qwen/Qwen3-8B', '{"model":"Qwen/Qwen3-8B"}', '{"ttftMs":18.4}', 'succeeded', 'aisimulate-engine-replay-v1', '0.8.4', '', '2026-01-05T00:00:00Z');`,
	}
	for _, stmt := range seedStmts {
		if _, err := rawDB.ExecContext(ctx, stmt); err != nil {
			_ = rawDB.Close()
			t.Fatalf("seed legacy v5 schema: %v", err)
		}
	}
	if err := rawDB.Close(); err != nil {
		t.Fatalf("close legacy v5 db: %v", err)
	}

	st, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("upgrade v5 to v7: %v", err)
	}
	ver, err := st.SchemaVersion(ctx)
	if err != nil || ver != 9 {
		t.Fatalf("expected upgraded schema version 9, got %d err=%v", ver, err)
	}
	gotEst, ok, err := st.GetEstimateRun(ctx, "est-v5-seed")
	if err != nil || !ok || gotEst.Model != "Qwen/Qwen3-8B" || gotEst.ResultJSON != `{"ttftMs":18.4}` {
		t.Fatalf("expected seeded v5 estimate_run intact, ok=%v err=%v est=%+v", ok, err, gotEst)
	}
	now := time.Now().UTC().Truncate(time.Millisecond)
	sim := SimulationRun{
		ID:            "sim-v5-to-v7",
		DeploymentID:  "dep-v5",
		ClusterID:     "cls-v5",
		Namespace:     "gpuvortex-run-v5",
		Status:        "pending",
		RunnerPodName: "gv-sim-sim-v5-to-v7",
		Config: SimulationConfig{
			DeploymentID: "dep-v5",
			TraceID:      "chat-short-1k",
			Concurrency:  8,
			RequestCount: 32,
		},
		Artifacts: []string{},
		CreatedAt: now,
	}
	if err := st.CreateSimulationRun(ctx, sim); err != nil {
		t.Fatalf("CreateSimulationRun after v5->v7: %v", err)
	}
	sim.Status = "succeeded"
	sim.ClientMetrics = &ClientMetrics{TTFTAvgMs: 22.1, CompletedRequests: 32}
	if updated, err := st.UpdateSimulationRun(ctx, sim); err != nil || !updated {
		t.Fatalf("UpdateSimulationRun after v5->v7: updated=%v err=%v", updated, err)
	}
	exp := now.Add(24 * time.Hour)
	if err := st.CreateAPIToken(ctx, APIToken{
		ID:         "tok-v5-to-v7",
		Name:       "v5-upgrade",
		Prefix:     "gv-tok-v5tov7",
		SecretHash: "hash-v5tov7",
		ExpiresAt:  &exp,
		CreatedAt:  now,
	}); err != nil {
		t.Fatalf("CreateAPIToken after v5->v7: %v", err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("close upgraded v5->v7 store: %v", err)
	}

	reopened, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen v7 store after v5 upgrade: %v", err)
	}
	defer reopened.Close()
	if ver2, err := reopened.SchemaVersion(ctx); err != nil || ver2 != 9 {
		t.Fatalf("expected schema version 9 on reopen, got %d err=%v", ver2, err)
	}
	gotEst2, ok, err := reopened.GetEstimateRun(ctx, "est-v5-seed")
	if err != nil || !ok || gotEst2.Status != "succeeded" {
		t.Fatalf("expected estimate_run preserved after reopen, ok=%v err=%v est=%+v", ok, err, gotEst2)
	}
	gotSim, ok, err := reopened.GetSimulationRun(ctx, "sim-v5-to-v7")
	if err != nil || !ok || gotSim.Status != "succeeded" || gotSim.ClientMetrics == nil || gotSim.ClientMetrics.CompletedRequests != 32 {
		t.Fatalf("expected simulation_run preserved after reopen, ok=%v err=%v sim=%+v", ok, err, gotSim)
	}
	if gotTok, ok, err := reopened.GetAPITokenByPrefix(ctx, "gv-tok-v5tov7"); err != nil || !ok || gotTok.ID != "tok-v5-to-v7" {
		t.Fatalf("expected api_token preserved after reopen, ok=%v err=%v tok=%+v", ok, err, gotTok)
	}
}

func TestSQLiteMigrationV6ToV7(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy-v6.db")

	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy v6 sqlite: %v", err)
	}
	seedStmts := []string{
		`CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);`,
		`CREATE TABLE clusters (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			description TEXT NOT NULL DEFAULT '',
			kubeconfig_set INTEGER NOT NULL DEFAULT 0,
			kubeconfig TEXT NOT NULL DEFAULT '',
			ready INTEGER NOT NULL DEFAULT 0,
			k8s_version TEXT NOT NULL DEFAULT '',
			gpus_json TEXT NOT NULL DEFAULT '[]',
			node_summary_json TEXT NOT NULL DEFAULT '{}',
			inventory_level TEXT NOT NULL DEFAULT 'verified',
			warnings_json TEXT NOT NULL DEFAULT '[]',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployments (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL,
			model TEXT NOT NULL,
			preset TEXT NOT NULL,
			engine TEXT NOT NULL,
			replicas INTEGER NOT NULL,
			tensor_parallel_size INTEGER NOT NULL,
			roles_json TEXT NOT NULL DEFAULT '{}',
			autoscaling_json TEXT NOT NULL DEFAULT '{}',
			plan_id TEXT NOT NULL DEFAULT '',
			volume_id TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL,
			endpoint_url TEXT NOT NULL,
			manifest TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployment_plans (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			digest TEXT NOT NULL,
			request_json TEXT NOT NULL,
			manifest TEXT NOT NULL,
			preflight_json TEXT NOT NULL,
			capacity_json TEXT NOT NULL,
			created_at TEXT NOT NULL,
			expires_at TEXT NOT NULL
		);`,
		`CREATE TABLE volumes (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			name TEXT NOT NULL,
			kind TEXT NOT NULL,
			namespace TEXT NOT NULL,
			capacity TEXT NOT NULL,
			path TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL DEFAULT 'ready',
			last_scan_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE model_cache (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			volume_id TEXT NOT NULL DEFAULT '',
			repo_id TEXT NOT NULL,
			revision TEXT NOT NULL,
			status TEXT NOT NULL,
			job_name TEXT NOT NULL DEFAULT '',
			size_bytes INTEGER NOT NULL DEFAULT 0,
			failure_detail TEXT NOT NULL DEFAULT '',
			scanned_nodes_json TEXT NOT NULL DEFAULT '[]',
			updated_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE estimate_runs (
			id TEXT PRIMARY KEY,
			kind TEXT NOT NULL,
			cluster_id TEXT NOT NULL DEFAULT '',
			model TEXT NOT NULL,
			request_json TEXT NOT NULL,
			result_json TEXT NOT NULL DEFAULT '{}',
			status TEXT NOT NULL,
			runtime_profile TEXT NOT NULL,
			engine_version TEXT NOT NULL DEFAULT '',
			error_detail TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE INDEX idx_estimate_runs_created ON estimate_runs(created_at);`,
		`CREATE TABLE simulation_runs (
			id TEXT PRIMARY KEY,
			deployment_id TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL,
			runner_pod_name TEXT NOT NULL DEFAULT '',
			config_json TEXT NOT NULL,
			client_metrics_json TEXT NOT NULL DEFAULT '{}',
			artifacts_json TEXT NOT NULL DEFAULT '[]',
			failure_detail TEXT NOT NULL DEFAULT '',
			started_at TEXT NOT NULL DEFAULT '',
			finished_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE INDEX idx_simulation_runs_deployment ON simulation_runs(deployment_id);`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (2, '2026-01-02T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (3, '2026-01-03T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (4, '2026-01-04T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (5, '2026-01-05T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (6, '2026-01-06T00:00:00Z');`,
		`INSERT INTO estimate_runs (id, kind, cluster_id, model, request_json, result_json, status, runtime_profile, engine_version, error_detail, created_at)
		 VALUES ('est-v6-seed', 'replay', 'cls-v6', 'Qwen/Qwen3-8B', '{"model":"Qwen/Qwen3-8B"}', '{"ttftMs":14.2}', 'succeeded', 'aisimulate-engine-replay-v1', '0.8.4', '', '2026-01-06T00:00:00Z');`,
		`INSERT INTO simulation_runs (id, deployment_id, cluster_id, namespace, status, runner_pod_name, config_json, client_metrics_json, artifacts_json, failure_detail, started_at, finished_at, created_at)
		 VALUES ('sim-v6-seed', 'dep-v6', 'cls-v6', 'gpuvortex-run-v6', 'succeeded', 'gv-sim-seed', '{"deploymentId":"dep-v6","traceId":"chat-short-1k"}', '{"ttftAvgMs":19.8,"completedRequests":16}', '["profile_export_aiperf.json"]', '', '', '', '2026-01-06T00:00:00Z');`,
	}
	for _, stmt := range seedStmts {
		if _, err := rawDB.ExecContext(ctx, stmt); err != nil {
			_ = rawDB.Close()
			t.Fatalf("seed legacy v6 schema: %v", err)
		}
	}
	if err := rawDB.Close(); err != nil {
		t.Fatalf("close legacy v6 db: %v", err)
	}

	st, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("upgrade v6 to v7: %v", err)
	}
	if ver, err := st.SchemaVersion(ctx); err != nil || ver != 9 {
		t.Fatalf("expected upgraded schema version 9, got %d err=%v", ver, err)
	}
	if gotEst, ok, err := st.GetEstimateRun(ctx, "est-v6-seed"); err != nil || !ok || gotEst.ResultJSON != `{"ttftMs":14.2}` {
		t.Fatalf("expected seeded v6 estimate_run intact, ok=%v err=%v est=%+v", ok, err, gotEst)
	}
	if gotSim, ok, err := st.GetSimulationRun(ctx, "sim-v6-seed"); err != nil || !ok || gotSim.ClientMetrics == nil || gotSim.ClientMetrics.CompletedRequests != 16 {
		t.Fatalf("expected seeded v6 simulation_run intact, ok=%v err=%v sim=%+v", ok, err, gotSim)
	}

	now := time.Now().UTC().Truncate(time.Millisecond)
	exp := now.Add(7 * 24 * time.Hour)
	tok := APIToken{
		ID:         "v6tov7tok",
		Name:       "automation",
		Prefix:     "gv-tok-v6tov7",
		SecretHash: "sha256v6tov7",
		ExpiresAt:  &exp,
		CreatedAt:  now,
	}
	if err := st.CreateAPIToken(ctx, tok); err != nil {
		t.Fatalf("CreateAPIToken after v6->v7: %v", err)
	}
	usedAt := now.Add(time.Minute)
	if err := st.TouchAPIToken(ctx, tok.ID, usedAt); err != nil {
		t.Fatalf("TouchAPIToken after v6->v7: %v", err)
	}
	revokedAt := now.Add(2 * time.Minute)
	if revoked, err := st.RevokeAPIToken(ctx, tok.ID, revokedAt); err != nil || !revoked {
		t.Fatalf("RevokeAPIToken after v6->v7: revoked=%v err=%v", revoked, err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("close upgraded v6->v7 store: %v", err)
	}

	// Reopening is idempotent and preserves estimate_runs, simulation_runs, and api_tokens.
	reopened, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen v7 store after v6 upgrade: %v", err)
	}
	defer reopened.Close()
	if ver, err := reopened.SchemaVersion(ctx); err != nil || ver != 9 {
		t.Fatalf("expected schema version 9 after reopen, got %d err=%v", ver, err)
	}
	if gotEst, ok, err := reopened.GetEstimateRun(ctx, "est-v6-seed"); err != nil || !ok || gotEst.Status != "succeeded" {
		t.Fatalf("expected estimate_run intact after v7 reopen, ok=%v err=%v est=%+v", ok, err, gotEst)
	}
	if gotSim, ok, err := reopened.GetSimulationRun(ctx, "sim-v6-seed"); err != nil || !ok || gotSim.Status != "succeeded" {
		t.Fatalf("expected simulation_run intact after v7 reopen, ok=%v err=%v sim=%+v", ok, err, gotSim)
	}
	gotTok, ok, err := reopened.GetAPITokenByPrefix(ctx, tok.Prefix)
	if err != nil || !ok {
		t.Fatalf("GetAPITokenByPrefix after v7 reopen: ok=%v err=%v", ok, err)
	}
	if gotTok.Name != tok.Name || gotTok.SecretHash != tok.SecretHash || gotTok.LastUsedAt == nil || !gotTok.LastUsedAt.Equal(usedAt) || gotTok.RevokedAt == nil || !gotTok.RevokedAt.Equal(revokedAt) {
		t.Fatalf("unexpected api token after v7 reopen: %+v", gotTok)
	}
}

func TestSQLiteMigrationV7ToV8(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy-v7.db")

	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy v7 sqlite: %v", err)
	}
	seedStmts := []string{
		`CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);`,
		`CREATE TABLE clusters (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			description TEXT NOT NULL DEFAULT '',
			kubeconfig_set INTEGER NOT NULL DEFAULT 0,
			kubeconfig TEXT NOT NULL DEFAULT '',
			ready INTEGER NOT NULL DEFAULT 0,
			k8s_version TEXT NOT NULL DEFAULT '',
			gpus_json TEXT NOT NULL DEFAULT '[]',
			node_summary_json TEXT NOT NULL DEFAULT '{}',
			inventory_level TEXT NOT NULL DEFAULT 'verified',
			warnings_json TEXT NOT NULL DEFAULT '[]',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployments (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL,
			model TEXT NOT NULL,
			preset TEXT NOT NULL,
			engine TEXT NOT NULL,
			replicas INTEGER NOT NULL,
			tensor_parallel_size INTEGER NOT NULL,
			roles_json TEXT NOT NULL DEFAULT '{}',
			autoscaling_json TEXT NOT NULL DEFAULT '{}',
			plan_id TEXT NOT NULL DEFAULT '',
			volume_id TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL,
			endpoint_url TEXT NOT NULL,
			manifest TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployment_plans (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			digest TEXT NOT NULL,
			request_json TEXT NOT NULL,
			manifest TEXT NOT NULL,
			preflight_json TEXT NOT NULL,
			capacity_json TEXT NOT NULL,
			created_at TEXT NOT NULL,
			expires_at TEXT NOT NULL
		);`,
		`CREATE INDEX idx_deployment_plans_cluster ON deployment_plans(cluster_id);`,
		`CREATE TABLE volumes (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			name TEXT NOT NULL,
			kind TEXT NOT NULL,
			namespace TEXT NOT NULL,
			capacity TEXT NOT NULL,
			path TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL DEFAULT 'ready',
			last_scan_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE model_cache (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			volume_id TEXT NOT NULL DEFAULT '',
			repo_id TEXT NOT NULL,
			revision TEXT NOT NULL,
			status TEXT NOT NULL,
			job_name TEXT NOT NULL DEFAULT '',
			size_bytes INTEGER NOT NULL DEFAULT 0,
			failure_detail TEXT NOT NULL DEFAULT '',
			scanned_nodes_json TEXT NOT NULL DEFAULT '[]',
			updated_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE estimate_runs (
			id TEXT PRIMARY KEY,
			kind TEXT NOT NULL,
			cluster_id TEXT NOT NULL DEFAULT '',
			model TEXT NOT NULL,
			request_json TEXT NOT NULL,
			result_json TEXT NOT NULL DEFAULT '{}',
			status TEXT NOT NULL,
			runtime_profile TEXT NOT NULL,
			engine_version TEXT NOT NULL DEFAULT '',
			error_detail TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE simulation_runs (
			id TEXT PRIMARY KEY,
			deployment_id TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL,
			runner_pod_name TEXT NOT NULL DEFAULT '',
			config_json TEXT NOT NULL,
			client_metrics_json TEXT NOT NULL DEFAULT '{}',
			artifacts_json TEXT NOT NULL DEFAULT '[]',
			failure_detail TEXT NOT NULL DEFAULT '',
			started_at TEXT NOT NULL DEFAULT '',
			finished_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE api_tokens (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			prefix TEXT NOT NULL UNIQUE,
			secret_hash TEXT NOT NULL,
			expires_at TEXT NOT NULL DEFAULT '',
			last_used_at TEXT NOT NULL DEFAULT '',
			revoked_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (2, '2026-01-02T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (3, '2026-01-03T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (4, '2026-01-04T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (5, '2026-01-05T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (6, '2026-01-06T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (7, '2026-01-07T00:00:00Z');`,
		`INSERT INTO deployment_plans (id, cluster_id, digest, request_json, manifest, preflight_json, capacity_json, created_at, expires_at)
		 VALUES ('pln-v7-seed', 'cls-v7', 'sha256:v7frozen', '{"model":"Qwen/Qwen3-8B"}', '{"kind":"DynamoGraphDeployment","v":7}', '{"fitsNow":true}', '{"valid":true}', '2026-01-07T00:00:00.000000000Z', '2026-01-07T00:30:00.000000000Z');`,
		`INSERT INTO deployments (id, name, cluster_id, namespace, model, preset, engine, replicas, tensor_parallel_size, plan_id, status, endpoint_url, manifest, created_at)
		 VALUES ('dep-v7-seed', 'v7-dep', 'cls-v7', 'gpuvortex-run-v7', 'Qwen/Qwen3-8B', 'dynamo-agg', 'vllm', 1, 2, 'pln-v7-seed', 'ready', 'http://svc', '{"kind":"DynamoGraphDeployment"}', '2026-01-07T00:01:00.000000000Z');`,
	}
	for _, stmt := range seedStmts {
		if _, err := rawDB.ExecContext(ctx, stmt); err != nil {
			_ = rawDB.Close()
			t.Fatalf("seed legacy v7 schema: %v", err)
		}
	}
	if err := rawDB.Close(); err != nil {
		t.Fatalf("close legacy v7 db: %v", err)
	}

	st, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("upgrade v7 to v8: %v", err)
	}
	if ver, err := st.SchemaVersion(ctx); err != nil || ver != 9 {
		t.Fatalf("expected upgraded schema version 9, got %d err=%v", ver, err)
	}

	for _, idxName := range []string{"idx_deployments_plan_id", "idx_deployment_plans_created"} {
		var found int
		if err := st.db.QueryRowContext(ctx, `SELECT COUNT(1) FROM sqlite_master WHERE type = 'index' AND name = ?`, idxName).Scan(&found); err != nil {
			t.Fatalf("check index %s: %v", idxName, err)
		}
		if found != 1 {
			t.Fatalf("expected index %s to exist after v8 migration", idxName)
		}
	}

	seedPlan, ok, err := st.GetDeploymentPlan(ctx, "pln-v7-seed")
	if err != nil || !ok {
		t.Fatalf("GetDeploymentPlan pln-v7-seed: ok=%v err=%v", ok, err)
	}
	if seedPlan.Status != "planned" || seedPlan.WorkloadJSON != "{}" || seedPlan.CandidatesJSON != "[]" ||
		seedPlan.Digest != "sha256:v7frozen" || seedPlan.Manifest != `{"kind":"DynamoGraphDeployment","v":7}` || seedPlan.RequestJSON != `{"model":"Qwen/Qwen3-8B"}` {
		t.Fatalf("unexpected defaulted legacy v7 plan: %+v", seedPlan)
	}

	now := time.Now().UTC().Truncate(time.Millisecond)
	newPlan := DeploymentPlan{
		ID:                  "pln-v8-new",
		ClusterID:           "cls-v7",
		Name:                "v8-saved-plan",
		Status:              "planned",
		EstimateRunID:       "est-v8",
		Digest:              "sha256:v8digest",
		RequestJSON:         `{"model":"Qwen/Qwen3-32B"}`,
		Manifest:            `{"kind":"DynamoGraphDeployment","v":8}`,
		PreflightJSON:       `{"fitsNow":true}`,
		CapacityJSON:        `{"valid":true}`,
		WorkloadJSON:        `{"inputTokens":1024}`,
		CandidatesJSON:      `[{"id":"c1"}]`,
		SelectedCandidateID: "c1",
		CreatedAt:           now,
		ExpiresAt:           now.Add(30 * time.Minute),
		UpdatedAt:           now.Format(time.RFC3339Nano),
	}
	if err := st.CreateDeploymentPlan(ctx, newPlan); err != nil {
		t.Fatalf("CreateDeploymentPlan after v7->v8: %v", err)
	}
	tampered := newPlan
	tampered.Status = "deploying"
	tampered.DeploymentID = "dep-v7-seed"
	tampered.Digest = "sha256:mutated"
	tampered.Manifest = `{"mutated":true}`
	tampered.RequestJSON = `{"mutated":true}`
	tampered.UpdatedAt = now.Add(time.Minute).Format(time.RFC3339Nano)
	if updated, err := st.UpdateDeploymentPlan(ctx, tampered); err != nil || !updated {
		t.Fatalf("UpdateDeploymentPlan after v7->v8: updated=%v err=%v", updated, err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("close upgraded v8 store: %v", err)
	}

	reopened, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen v8 store after v7 upgrade: %v", err)
	}
	defer reopened.Close()
	if ver, err := reopened.SchemaVersion(ctx); err != nil || ver != 9 {
		t.Fatalf("expected schema version 9 after reopen, got %d err=%v", ver, err)
	}
	gotNew, ok, err := reopened.GetDeploymentPlan(ctx, newPlan.ID)
	if err != nil || !ok {
		t.Fatalf("GetDeploymentPlan pln-v8-new after reopen: ok=%v err=%v", ok, err)
	}
	if gotNew.Status != "deploying" || gotNew.DeploymentID != "dep-v7-seed" || gotNew.EstimateRunID != "est-v8" ||
		gotNew.SelectedCandidateID != "c1" || gotNew.WorkloadJSON != `{"inputTokens":1024}` || gotNew.CandidatesJSON != `[{"id":"c1"}]` {
		t.Fatalf("expected mutable v8 fields persisted after reopen, got %+v", gotNew)
	}
	if gotNew.Digest != newPlan.Digest || gotNew.Manifest != newPlan.Manifest || gotNew.RequestJSON != newPlan.RequestJSON {
		t.Fatalf("immutable v8 snapshot fields changed after update/reopen: %+v", gotNew)
	}
}

func TestDeploymentPlanStoreParity(t *testing.T) {
	ctx := context.Background()
	backends := []struct {
		name string
		open func(t *testing.T) Store
	}{
		{
			name: "memory",
			open: func(_ *testing.T) Store { return NewMemoryStore() },
		},
		{
			name: "sqlite",
			open: func(t *testing.T) Store {
				st, err := NewSQLiteStore(ctx, filepath.Join(t.TempDir(), "parity.db"))
				if err != nil {
					t.Fatalf("NewSQLiteStore parity: %v", err)
				}
				return st
			},
		},
	}

	for _, tc := range backends {
		t.Run(tc.name, func(t *testing.T) {
			st := tc.open(t)
			defer st.Close()

			base := time.Date(2026, 2, 1, 12, 0, 0, 0, time.UTC)
			p1 := DeploymentPlan{
				ID:            "pln-p1",
				ClusterID:     "cls-a",
				Name:          "plan-one",
				Digest:        "sha256:p1",
				RequestJSON:   `{"model":"m1"}`,
				Manifest:      `{"m":1}`,
				PreflightJSON: `{"fitsNow":true}`,
				CapacityJSON:  `{"valid":true}`,
				CreatedAt:     base,
				ExpiresAt:     base.Add(30 * time.Minute),
			}
			if err := st.CreateDeploymentPlan(ctx, p1); err != nil {
				t.Fatalf("CreateDeploymentPlan p1: %v", err)
			}
			if err := st.CreateDeploymentPlan(ctx, p1); err == nil {
				t.Fatal("expected duplicate plan ID error")
			}
			got1, ok, err := st.GetDeploymentPlan(ctx, p1.ID)
			if err != nil || !ok || got1.Status != "planned" || got1.WorkloadJSON != "{}" || got1.CandidatesJSON != "[]" {
				t.Fatalf("expected normalized defaults on p1, got ok=%v err=%v plan=%+v", ok, err, got1)
			}

			// Update missing returns false.
			if updated, err := st.UpdateDeploymentPlan(ctx, DeploymentPlan{ID: "pln-missing", Status: "deploying"}); err != nil || updated {
				t.Fatalf("expected false updating missing plan, got updated=%v err=%v", updated, err)
			}

			// Update mutable fields only; immutable fields stay untouched.
			p1Update := DeploymentPlan{
				ID:                  p1.ID,
				ClusterID:           "cls-tampered",
				Name:                "plan-one-renamed",
				Status:              "deploying",
				DeploymentID:        "dep-1",
				EstimateRunID:       "est-1",
				Digest:              "sha256:tampered",
				RequestJSON:         `{"tampered":true}`,
				Manifest:            `{"tampered":true}`,
				PreflightJSON:       `{"tampered":true}`,
				CapacityJSON:        `{"tampered":true}`,
				WorkloadJSON:        `{"inputTokens":128}`,
				CandidatesJSON:      `[{"id":"cand-a"}]`,
				SelectedCandidateID: "cand-a",
				CreatedAt:           base.Add(99 * time.Hour),
				ExpiresAt:           base.Add(100 * time.Hour),
				UpdatedAt:           base.Add(time.Minute).Format(time.RFC3339Nano),
			}
			if updated, err := st.UpdateDeploymentPlan(ctx, p1Update); err != nil || !updated {
				t.Fatalf("UpdateDeploymentPlan p1: updated=%v err=%v", updated, err)
			}
			after1, ok, err := st.GetDeploymentPlan(ctx, p1.ID)
			if err != nil || !ok {
				t.Fatalf("GetDeploymentPlan p1 after update: ok=%v err=%v", ok, err)
			}
			if after1.Name != "plan-one-renamed" || after1.Status != "deploying" || after1.DeploymentID != "dep-1" ||
				after1.EstimateRunID != "est-1" || after1.WorkloadJSON != `{"inputTokens":128}` ||
				after1.CandidatesJSON != `[{"id":"cand-a"}]` || after1.SelectedCandidateID != "cand-a" {
				t.Fatalf("mutable fields mismatch: %+v", after1)
			}
			if after1.ClusterID != p1.ClusterID || after1.Digest != p1.Digest || after1.RequestJSON != p1.RequestJSON ||
				after1.Manifest != p1.Manifest || after1.PreflightJSON != p1.PreflightJSON || after1.CapacityJSON != p1.CapacityJSON ||
				!after1.CreatedAt.Equal(p1.CreatedAt) || !after1.ExpiresAt.Equal(p1.ExpiresAt) {
				t.Fatalf("immutable fields were modified: got=%+v want=%+v", after1, p1)
			}

			// Seed additional plans across two clusters to verify ordering, filtering, default limit (50), explicit limit, and cap (200).
			for i := 0; i < 60; i++ {
				clsID := "cls-bulk"
				if i == 59 {
					clsID = "cls-a"
				}
				ts := base.Add(time.Duration(i+1) * time.Nanosecond)
				if err := st.CreateDeploymentPlan(ctx, DeploymentPlan{
					ID:        fmt.Sprintf("pln-bulk-%03d", i),
					ClusterID: clsID,
					Digest:    fmt.Sprintf("sha256:b%d", i),
					CreatedAt: ts,
					ExpiresAt: ts.Add(30 * time.Minute),
				}); err != nil {
					t.Fatalf("seed bulk plan %d: %v", i, err)
				}
			}

			defaultList, err := st.ListDeploymentPlans(ctx, "", 0)
			if err != nil || len(defaultList) != DefaultDeploymentPlanListLimit {
				t.Fatalf("expected default limit %d, got len=%d err=%v", DefaultDeploymentPlanListLimit, len(defaultList), err)
			}
			if defaultList[0].ID != "pln-bulk-059" {
				t.Fatalf("expected newest plan first, got %s", defaultList[0].ID)
			}
			clsAList, err := st.ListDeploymentPlans(ctx, "cls-a", 10)
			if err != nil || len(clsAList) != 2 || clsAList[0].ID != "pln-bulk-059" || clsAList[1].ID != "pln-p1" {
				t.Fatalf("unexpected cls-a filtered list: %+v err=%v", clsAList, err)
			}
			limited, err := st.ListDeploymentPlans(ctx, "", 3)
			if err != nil || len(limited) != 3 {
				t.Fatalf("expected limit=3, got len=%d err=%v", len(limited), err)
			}
			capped, err := st.ListDeploymentPlans(ctx, "", 500)
			if err != nil || len(capped) != 61 {
				t.Fatalf("expected capped list len=61, got len=%d err=%v", len(capped), err)
			}

			// Batch status lookup: empty, whitespace/duplicates, missing IDs, multi-ID lookup.
			emptyRes, err := st.GetDeploymentStatusesByIDs(ctx, nil)
			if err != nil || emptyRes == nil || len(emptyRes) != 0 {
				t.Fatalf("expected empty non-nil status map, got %#v err=%v", emptyRes, err)
			}
			_ = st.SaveDeployment(ctx, DeploymentRecord{ID: "dep-1", Status: "ready", CreatedAt: base})
			_ = st.SaveDeployment(ctx, DeploymentRecord{ID: "dep-2", Status: "failed", CreatedAt: base})
			batch, err := st.GetDeploymentStatusesByIDs(ctx, []string{"", " dep-1 ", "dep-1", "dep-2", "dep-gone"})
			if err != nil || len(batch) != 2 || batch["dep-1"] != "ready" || batch["dep-2"] != "failed" {
				t.Fatalf("unexpected batch statuses: %+v err=%v", batch, err)
			}
		})
	}
}

func TestSQLiteMigrationV8ToV9(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "legacy-v8.db")

	rawDB, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open legacy v8 sqlite: %v", err)
	}
	seedStmts := []string{
		`CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);`,
		`CREATE TABLE clusters (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			description TEXT NOT NULL DEFAULT '',
			kubeconfig_set INTEGER NOT NULL DEFAULT 0,
			kubeconfig TEXT NOT NULL DEFAULT '',
			ready INTEGER NOT NULL DEFAULT 0,
			k8s_version TEXT NOT NULL DEFAULT '',
			gpus_json TEXT NOT NULL DEFAULT '[]',
			node_summary_json TEXT NOT NULL DEFAULT '{}',
			inventory_level TEXT NOT NULL DEFAULT 'verified',
			warnings_json TEXT NOT NULL DEFAULT '[]',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE deployments (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL,
			model TEXT NOT NULL,
			preset TEXT NOT NULL,
			engine TEXT NOT NULL,
			replicas INTEGER NOT NULL,
			tensor_parallel_size INTEGER NOT NULL,
			roles_json TEXT NOT NULL DEFAULT '{}',
			autoscaling_json TEXT NOT NULL DEFAULT '{}',
			plan_id TEXT NOT NULL DEFAULT '',
			volume_id TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL,
			endpoint_url TEXT NOT NULL,
			manifest TEXT NOT NULL,
			created_at TEXT NOT NULL
		);`,
		`CREATE INDEX idx_deployments_cluster ON deployments(cluster_id);`,
		`CREATE INDEX idx_deployments_plan_id ON deployments(plan_id);`,
		`CREATE TABLE deployment_plans (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			name TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL DEFAULT 'planned',
			deployment_id TEXT NOT NULL DEFAULT '',
			estimate_run_id TEXT NOT NULL DEFAULT '',
			digest TEXT NOT NULL,
			request_json TEXT NOT NULL,
			manifest TEXT NOT NULL,
			preflight_json TEXT NOT NULL,
			capacity_json TEXT NOT NULL,
			workload_json TEXT NOT NULL DEFAULT '{}',
			candidates_json TEXT NOT NULL DEFAULT '[]',
			selected_candidate_id TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL,
			expires_at TEXT NOT NULL,
			updated_at TEXT NOT NULL DEFAULT ''
		);`,
		`CREATE INDEX idx_deployment_plans_cluster ON deployment_plans(cluster_id);`,
		`CREATE INDEX idx_deployment_plans_created ON deployment_plans(created_at);`,
		`CREATE TABLE volumes (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			name TEXT NOT NULL,
			kind TEXT NOT NULL,
			namespace TEXT NOT NULL,
			capacity TEXT NOT NULL,
			path TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL DEFAULT 'ready',
			last_scan_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE model_cache (
			id TEXT PRIMARY KEY,
			cluster_id TEXT NOT NULL,
			volume_id TEXT NOT NULL DEFAULT '',
			repo_id TEXT NOT NULL,
			revision TEXT NOT NULL,
			status TEXT NOT NULL,
			job_name TEXT NOT NULL DEFAULT '',
			size_bytes INTEGER NOT NULL DEFAULT 0,
			failure_detail TEXT NOT NULL DEFAULT '',
			scanned_nodes_json TEXT NOT NULL DEFAULT '[]',
			updated_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE estimate_runs (
			id TEXT PRIMARY KEY,
			kind TEXT NOT NULL,
			cluster_id TEXT NOT NULL DEFAULT '',
			model TEXT NOT NULL,
			request_json TEXT NOT NULL,
			result_json TEXT NOT NULL DEFAULT '{}',
			status TEXT NOT NULL,
			runtime_profile TEXT NOT NULL,
			engine_version TEXT NOT NULL DEFAULT '',
			error_detail TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE simulation_runs (
			id TEXT PRIMARY KEY,
			deployment_id TEXT NOT NULL,
			cluster_id TEXT NOT NULL,
			namespace TEXT NOT NULL DEFAULT '',
			status TEXT NOT NULL,
			runner_pod_name TEXT NOT NULL DEFAULT '',
			config_json TEXT NOT NULL,
			client_metrics_json TEXT NOT NULL DEFAULT '{}',
			artifacts_json TEXT NOT NULL DEFAULT '[]',
			failure_detail TEXT NOT NULL DEFAULT '',
			started_at TEXT NOT NULL DEFAULT '',
			finished_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`CREATE TABLE api_tokens (
			id TEXT PRIMARY KEY,
			name TEXT NOT NULL,
			prefix TEXT NOT NULL UNIQUE,
			secret_hash TEXT NOT NULL,
			expires_at TEXT NOT NULL DEFAULT '',
			last_used_at TEXT NOT NULL DEFAULT '',
			revoked_at TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL
		);`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (2, '2026-01-02T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (3, '2026-01-03T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (4, '2026-01-04T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (5, '2026-01-05T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (6, '2026-01-06T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (7, '2026-01-07T00:00:00Z');`,
		`INSERT INTO schema_migrations (version, applied_at) VALUES (8, '2026-01-08T00:00:00Z');`,
		`INSERT INTO deployment_plans (id, cluster_id, name, status, digest, request_json, manifest, preflight_json, capacity_json, created_at, expires_at)
		 VALUES ('pln-v8-seed', 'cls-v8', 'seeded-plan', 'planned', 'sha256:v8seed', '{"model":"Qwen/Qwen3-8B"}', '{}', '{}', '{}', '2026-01-08T00:00:00.000000000Z', '2026-01-08T00:30:00.000000000Z');`,
	}
	for _, stmt := range seedStmts {
		if _, err := rawDB.ExecContext(ctx, stmt); err != nil {
			_ = rawDB.Close()
			t.Fatalf("seed legacy v8 schema: %v", err)
		}
	}
	if err := rawDB.Close(); err != nil {
		t.Fatalf("close legacy v8 db: %v", err)
	}

	st, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("upgrade v8 to v9: %v", err)
	}
	if ver, err := st.SchemaVersion(ctx); err != nil || ver != 9 {
		t.Fatalf("expected upgraded schema version 9, got %d err=%v", ver, err)
	}
	for _, idxName := range []string{"idx_model_catalog_entries_repo_id", "idx_model_catalog_entries_created"} {
		var found int
		if err := st.db.QueryRowContext(ctx, `SELECT COUNT(1) FROM sqlite_master WHERE type = 'index' AND name = ?`, idxName).Scan(&found); err != nil {
			t.Fatalf("check index %s: %v", idxName, err)
		}
		if found != 1 {
			t.Fatalf("expected index %s to exist after v9 migration", idxName)
		}
	}
	if seedPlan, ok, err := st.GetDeploymentPlan(ctx, "pln-v8-seed"); err != nil || !ok || seedPlan.Name != "seeded-plan" {
		t.Fatalf("expected seeded v8 deployment plan intact, ok=%v err=%v plan=%+v", ok, err, seedPlan)
	}

	now := time.Date(2026, 2, 10, 9, 0, 0, 0, time.UTC)
	entry := ModelCatalogEntry{
		ID:              "cat-v9-seed",
		Name:            "Custom Llama 40B",
		RepoID:          "org/custom-llama-40b",
		Publisher:       "CustomOrg",
		Task:            "Text Generation",
		Dtype:           "fp8",
		WeightGiB:       42.5,
		ContextLength:   65536,
		MaxOutputTokens: 8192,
		ParametersB:     40.0,
		InputTypes:      []string{"text"},
		OutputTypes:     []string{"text"},
		DefaultEngine:   "vllm",
		DefaultPreset:   "dynamo-disagg",
		CreatedAt:       now,
		UpdatedAt:       now,
	}
	created, err := st.CreateModelCatalogEntry(ctx, entry)
	if err != nil {
		t.Fatalf("CreateModelCatalogEntry: %v", err)
	}
	if created.ID != entry.ID || !created.CreatedAt.Equal(now) {
		t.Fatalf("unexpected created entry: %+v", created)
	}
	if _, err := st.CreateModelCatalogEntry(ctx, ModelCatalogEntry{
		ID:              "cat-v9-dup",
		Name:            "Dup",
		RepoID:          entry.RepoID,
		ContextLength:   4096,
		MaxOutputTokens: 1024,
		ParametersB:     7.0,
		InputTypes:      []string{"text"},
		OutputTypes:     []string{"text"},
		CreatedAt:       now,
		UpdatedAt:       now,
	}); !errors.Is(err, ErrDuplicateRepoID) {
		t.Fatalf("expected ErrDuplicateRepoID, got %v", err)
	}

	updatedIn := created
	updatedIn.Name = "Custom Llama 40B Tuned"
	updatedIn.ParametersB = 41.0
	updatedIn.UpdatedAt = now.Add(5 * time.Minute)
	updated, ok, err := st.UpdateModelCatalogEntry(ctx, updatedIn)
	if err != nil || !ok {
		t.Fatalf("UpdateModelCatalogEntry: ok=%v err=%v", ok, err)
	}
	if !updated.CreatedAt.Equal(now) || !updated.UpdatedAt.Equal(now.Add(5*time.Minute)) {
		t.Fatalf("expected preserved CreatedAt and updated UpdatedAt, got %+v", updated)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("close v9 db: %v", err)
	}

	reopened, err := NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("reopen v9 db: %v", err)
	}
	defer reopened.Close()
	if ver, err := reopened.SchemaVersion(ctx); err != nil || ver != 9 {
		t.Fatalf("expected schema version 9 on reopen, got %d err=%v", ver, err)
	}
	gotByRepo, ok, err := reopened.GetModelCatalogEntryByRepoID(ctx, entry.RepoID)
	if err != nil || !ok || gotByRepo.Name != "Custom Llama 40B Tuned" || gotByRepo.ParametersB != 41.0 {
		t.Fatalf("GetModelCatalogEntryByRepoID after reopen: ok=%v err=%v got=%+v", ok, err, gotByRepo)
	}
	if deleted, err := reopened.DeleteModelCatalogEntry(ctx, entry.ID); err != nil || !deleted {
		t.Fatalf("DeleteModelCatalogEntry after reopen: deleted=%v err=%v", deleted, err)
	}
}

func TestModelCatalogStoreParity(t *testing.T) {
	ctx := context.Background()
	backends := []struct {
		name string
		open func(t *testing.T) Store
	}{
		{
			name: "memory",
			open: func(_ *testing.T) Store { return NewMemoryStore() },
		},
		{
			name: "sqlite",
			open: func(t *testing.T) Store {
				st, err := NewSQLiteStore(ctx, filepath.Join(t.TempDir(), "catalog-parity.db"))
				if err != nil {
					t.Fatalf("NewSQLiteStore parity: %v", err)
				}
				return st
			},
		},
	}

	for _, tc := range backends {
		t.Run(tc.name, func(t *testing.T) {
			st := tc.open(t)
			defer st.Close()

			empty, err := st.ListModelCatalogEntries(ctx)
			if err != nil || empty == nil || len(empty) != 0 {
				t.Fatalf("expected empty non-nil list, got %#v err=%v", empty, err)
			}

			base := time.Date(2026, 3, 1, 10, 0, 0, 0, time.UTC)
			e1, err := st.CreateModelCatalogEntry(ctx, ModelCatalogEntry{
				ID:              "cat-p1",
				Name:            "Model One",
				RepoID:          "acme/one",
				Publisher:       "Acme",
				Task:            "Text Generation",
				Dtype:           "bf16",
				WeightGiB:       16,
				ContextLength:   8192,
				MaxOutputTokens: 2048,
				ParametersB:     8,
				InputTypes:      []string{"text"},
				OutputTypes:     []string{"text"},
				CreatedAt:       base,
				UpdatedAt:       base,
			})
			if err != nil {
				t.Fatalf("create e1: %v", err)
			}
			e2, err := st.CreateModelCatalogEntry(ctx, ModelCatalogEntry{
				ID:              "cat-p2",
				Name:            "Model Two",
				RepoID:          "acme/two",
				ContextLength:   16384,
				MaxOutputTokens: 4096,
				ParametersB:     14,
				InputTypes:      []string{"text", "image"},
				OutputTypes:     []string{"text"},
				CreatedAt:       base.Add(time.Second),
				UpdatedAt:       base.Add(time.Second),
			})
			if err != nil {
				t.Fatalf("create e2: %v", err)
			}

			if _, err := st.CreateModelCatalogEntry(ctx, ModelCatalogEntry{
				ID:              "cat-dup-repo",
				Name:            "Dup Repo",
				RepoID:          "acme/one",
				ContextLength:   4096,
				MaxOutputTokens: 1024,
				ParametersB:     4,
				InputTypes:      []string{"text"},
				OutputTypes:     []string{"text"},
				CreatedAt:       base.Add(2 * time.Second),
				UpdatedAt:       base.Add(2 * time.Second),
			}); !errors.Is(err, ErrDuplicateRepoID) {
				t.Fatalf("expected ErrDuplicateRepoID on create, got %v", err)
			}

			list, err := st.ListModelCatalogEntries(ctx)
			if err != nil || len(list) != 2 || list[0].ID != e2.ID || list[1].ID != e1.ID {
				t.Fatalf("expected newest-first list [e2, e1], got %+v err=%v", list, err)
			}

			got1, ok, err := st.GetModelCatalogEntry(ctx, e1.ID)
			if err != nil || !ok || got1.RepoID != "acme/one" {
				t.Fatalf("GetModelCatalogEntry e1: ok=%v err=%v got=%+v", ok, err, got1)
			}
			gotByRepo, ok, err := st.GetModelCatalogEntryByRepoID(ctx, "  acme/two  ")
			if err != nil || !ok || gotByRepo.ID != e2.ID {
				t.Fatalf("GetModelCatalogEntryByRepoID trimmed: ok=%v err=%v got=%+v", ok, err, gotByRepo)
			}
			if _, ok, err := st.GetModelCatalogEntryByRepoID(ctx, ""); err != nil || ok {
				t.Fatalf("expected empty repoID lookup false, got ok=%v err=%v", ok, err)
			}

			// Missing update returns false.
			if _, ok, err := st.UpdateModelCatalogEntry(ctx, ModelCatalogEntry{ID: "cat-missing", RepoID: "acme/missing"}); err != nil || ok {
				t.Fatalf("expected false updating missing entry, got ok=%v err=%v", ok, err)
			}

			// Colliding repoId on update returns ErrDuplicateRepoID.
			collide := e1
			collide.RepoID = e2.RepoID
			if _, _, err := st.UpdateModelCatalogEntry(ctx, collide); !errors.Is(err, ErrDuplicateRepoID) {
				t.Fatalf("expected ErrDuplicateRepoID on update collision, got %v", err)
			}

			// Updating same repoId and then changing repoId works and updates index.
			e1.Name = "Model One Updated"
			e1.UpdatedAt = base.Add(10 * time.Second)
			if upd, ok, err := st.UpdateModelCatalogEntry(ctx, e1); err != nil || !ok || upd.Name != "Model One Updated" || !upd.CreatedAt.Equal(base) {
				t.Fatalf("update e1 same repoId: ok=%v err=%v upd=%+v", ok, err, upd)
			}
			e1.RepoID = "acme/one-renamed"
			if upd, ok, err := st.UpdateModelCatalogEntry(ctx, e1); err != nil || !ok || upd.RepoID != "acme/one-renamed" {
				t.Fatalf("update e1 renamed repoId: ok=%v err=%v upd=%+v", ok, err, upd)
			}
			if _, ok, err := st.GetModelCatalogEntryByRepoID(ctx, "acme/one"); err != nil || ok {
				t.Fatalf("expected old repoId removed after rename, got ok=%v err=%v", ok, err)
			}
			if gotRenamed, ok, err := st.GetModelCatalogEntryByRepoID(ctx, "acme/one-renamed"); err != nil || !ok || gotRenamed.ID != e1.ID {
				t.Fatalf("expected renamed repoId lookup to find e1, got ok=%v err=%v got=%+v", ok, err, gotRenamed)
			}

			if deleted, err := st.DeleteModelCatalogEntry(ctx, e1.ID); err != nil || !deleted {
				t.Fatalf("delete e1: deleted=%v err=%v", deleted, err)
			}
			if deleted, err := st.DeleteModelCatalogEntry(ctx, e1.ID); err != nil || deleted {
				t.Fatalf("expected false deleting missing e1, got deleted=%v err=%v", deleted, err)
			}
		})
	}
}

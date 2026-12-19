// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package store

import (
	"context"
	"database/sql"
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
	if ver != 2 {
		t.Fatalf("expected schema version 2, got %d", ver)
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

	dep := DeploymentRecord{
		ID:          "dep-1234",
		Name:        "qwen3-8b",
		ClusterID:   cls.ID,
		Namespace:   "gpuvortex-run-qwen3-8b",
		Model:       "Qwen/Qwen3-8B",
		Preset:      "dynamo-kv-router",
		Engine:      "vllm",
		Replicas:    2,
		TensorPar:   4,
		Status:      "ready",
		EndpointURL: "http://dynamo-frontend.gpuvortex-run-qwen3-8b.svc.cluster.local:8000",
		Manifest:    `{"kind":"DynamoGraphDeployment"}`,
		CreatedAt:   now,
	}
	if err := st.SaveDeployment(ctx, dep); err != nil {
		t.Fatalf("SaveDeployment: %v", err)
	}

	vol := VolumeRecord{
		ID:        "vol-1234",
		ClusterID: cls.ID,
		Name:      "weights-pvc",
		Kind:      "pvc",
		Namespace: "gpuvortex-storage",
		Capacity:  "500Gi",
		Path:      "/models",
		CreatedAt: now,
	}
	if err := st.SaveVolume(ctx, vol); err != nil {
		t.Fatalf("SaveVolume: %v", err)
	}

	mdl := ModelCacheRecord{
		ID:        "mdl-1234",
		ClusterID: cls.ID,
		VolumeID:  vol.ID,
		RepoID:    "Qwen/Qwen3-8B",
		Revision:  "main",
		Status:    "ready",
		CreatedAt: now,
	}
	if err := st.SaveModelCache(ctx, mdl); err != nil {
		t.Fatalf("SaveModelCache: %v", err)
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

	gotVol, ok, err := reopened.GetVolume(ctx, vol.ID)
	if err != nil || !ok {
		t.Fatalf("GetVolume after restart: ok=%v err=%v", ok, err)
	}
	if gotVol.Kind != "pvc" || gotVol.Capacity != "500Gi" {
		t.Fatalf("volume mismatch after restart: %+v", gotVol)
	}

	models, err := reopened.ListModelCache(ctx)
	if err != nil || len(models) != 1 || models[0].RepoID != "Qwen/Qwen3-8B" {
		t.Fatalf("model cache mismatch after restart: %+v err=%v", models, err)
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
}

func TestSQLiteMigrationV1ToV2(t *testing.T) {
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
		`INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00Z');`,
		`INSERT INTO clusters (id, name, description, kubeconfig_set, kubeconfig, ready, k8s_version, gpus_json, created_at)
		 VALUES ('cls-v1', 'legacy-cluster', 'pre-v2', 0, '', 1, 'v1.30.0', '[]', '2026-01-01T00:00:00Z');`,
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
		t.Fatalf("upgrade v1 to v2: %v", err)
	}
	ver, err := st.SchemaVersion(ctx)
	if err != nil || ver != 2 {
		t.Fatalf("expected upgraded schema version 2, got %d err=%v", ver, err)
	}
	legacy, ok, err := st.GetCluster(ctx, "cls-v1")
	if err != nil || !ok {
		t.Fatalf("GetCluster cls-v1: ok=%v err=%v", ok, err)
	}
	if legacy.InventoryLevel != k8s.InventoryVerified || legacy.NodeSummary.CommonStaticTaints == nil || legacy.NodeSummary.RuntimeClasses == nil || legacy.Warnings == nil {
		t.Fatalf("expected defaulted v2 fields on legacy row, got %+v", legacy)
	}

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
		CreatedAt: time.Now().UTC().Truncate(time.Millisecond),
	}
	if err := st.SaveCluster(ctx, unverified); err != nil {
		t.Fatalf("SaveCluster cls-v2: %v", err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("close upgraded store: %v", err)
	}

	// Reopening is idempotent and preserves v2 fields.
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
}

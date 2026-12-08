// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package store

import (
	"context"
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
	if ver != 1 {
		t.Fatalf("expected schema version 1, got %d", ver)
	}

	now := time.Now().UTC().Truncate(time.Millisecond)
	cls := ClusterRecord{
		ID:            "cls-1234",
		Name:          "prod-h100",
		Description:   "8x H100 cluster",
		KubeconfigSet: true,
		Kubeconfig:    "apiVersion: v1\nkind: Config\n",
		Ready:         true,
		K8sVersion:    "v1.31.2",
		GPUs: []k8s.GPUGroup{
			{
				Vendor:          "nvidia",
				ResourceName:    "nvidia.com/gpu",
				NodeCount:       2,
				TotalGPUs:       8,
				AllocatableGPUs: 8,
			},
		},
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

func TestMemoryStoreCRUD(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	defer st.Close()

	cls := ClusterRecord{ID: "cls-1", Name: "local", CreatedAt: time.Now().UTC()}
	if err := st.SaveCluster(ctx, cls); err != nil {
		t.Fatalf("SaveCluster: %v", err)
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

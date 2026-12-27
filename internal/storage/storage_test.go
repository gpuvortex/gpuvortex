// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package storage

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func newTestStorageMux(st store.Store, kc k8s.ClusterClient) http.Handler {
	h := NewHandler(st, kc, "gpuvortex-storage")
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/v1/storage/volumes", h.ListVolumes)
	mux.HandleFunc("POST /api/v1/storage/volumes", h.CreateVolume)
	mux.HandleFunc("POST /api/v1/storage/volumes/{id}/scan", h.ScanVolume)
	mux.HandleFunc("DELETE /api/v1/storage/volumes/{id}", h.DeleteVolume)
	mux.HandleFunc("GET /api/v1/storage/models", h.ListModels)
	mux.HandleFunc("POST /api/v1/storage/models", h.CreateModel)
	mux.HandleFunc("DELETE /api/v1/storage/models/{id}", h.DeleteModel)
	return mux
}

func callJSON(t *testing.T, h http.Handler, method, path string, body any) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		if err := json.NewEncoder(&buf).Encode(body); err != nil {
			t.Fatalf("encode request: %v", err)
		}
	}
	req := httptest.NewRequest(method, path, &buf)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func seedCluster(t *testing.T, st store.Store, id string) {
	t.Helper()
	if err := st.SaveCluster(context.Background(), store.ClusterRecord{
		ID:        id,
		Name:      "cls-" + id,
		Ready:     true,
		CreatedAt: time.Now().UTC(),
	}); err != nil {
		t.Fatalf("SaveCluster: %v", err)
	}
}

func TestPathValidationAndSymlinkEscapeRefusal(t *testing.T) {
	validSubpath, err := CacheSubpathFor("Qwen/Qwen3-8B", "main")
	if err != nil || validSubpath != "models/Qwen--Qwen3-8B/main" {
		t.Fatalf("unexpected valid subpath: %q err=%v", validSubpath, err)
	}

	for _, badRepo := range []string{"", "../etc/passwd", "/abs/repo", "org/repo/", "org/a\\b", "org/bad\x00name", "org/bad;rm -rf /", "org/a b", "org/a/b"} {
		if _, err := ValidateRepoID(badRepo); err == nil {
			t.Fatalf("expected ValidateRepoID(%q) to fail", badRepo)
		}
	}
	for _, badRev := range []string{"../main", "/main", "main/", "main\\x", "main\x00", "main && id", "a b"} {
		if _, err := ValidateRevision(badRev); err == nil {
			t.Fatalf("expected ValidateRevision(%q) to fail", badRev)
		}
	}
	for _, badPath := range []string{"relative/path", "/", "/mnt/../etc", "/mnt/a\\b", "/mnt/a;id", "/mnt/a b"} {
		if _, err := ValidateVolumePath(badPath); err == nil {
			t.Fatalf("expected ValidateVolumePath(%q) to fail", badPath)
		}
	}

	root := t.TempDir()
	outside := t.TempDir()
	modelsDir := filepath.Join(root, "models")
	if err := os.MkdirAll(modelsDir, 0o755); err != nil {
		t.Fatalf("mkdir models: %v", err)
	}
	if _, err := ValidateSafeLocalSubpath(root, "models/Qwen--Qwen3-8B/main"); err != nil {
		t.Fatalf("expected non-existent safe subpath accepted: %v", err)
	}
	escapeLink := filepath.Join(modelsDir, "escape")
	if err := os.Symlink(outside, escapeLink); err != nil {
		t.Fatalf("create symlink: %v", err)
	}
	if _, err := ValidateSafeLocalSubpath(root, "models/escape/main"); err == nil {
		t.Fatal("expected symlink escape path to be rejected")
	}
}

func TestModelCacheJobLifecycleRedactionAndSharedRefCounting(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	stub := k8s.NewStubClient()
	seedCluster(t, st, "cls-1")
	mux := newTestStorageMux(st, stub)

	// Reject non-gpuvortex-storage namespace on volume creation.
	badNS := callJSON(t, mux, http.MethodPost, "/api/v1/storage/volumes", map[string]string{
		"clusterId": "cls-1",
		"name":      "bad-ns-vol",
		"kind":      "nfs",
		"namespace": "default",
		"path":      "/mnt/nfs",
	})
	if badNS.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for non-storage namespace, got %d: %s", badNS.Code, badNS.Body.String())
	}

	// Create NFS volume.
	volRes := callJSON(t, mux, http.MethodPost, "/api/v1/storage/volumes", map[string]string{
		"clusterId": "cls-1",
		"name":      "nfs-cache",
		"kind":      "nfs",
		"path":      "/mnt/nfs",
	})
	if volRes.Code != http.StatusCreated {
		t.Fatalf("create volume: %d %s", volRes.Code, volRes.Body.String())
	}
	var vol store.VolumeRecord
	_ = json.Unmarshal(volRes.Body.Bytes(), &vol)
	if vol.Status != StatusReady {
		t.Fatalf("expected default volume status ready, got %+v", vol)
	}

	// Controllable stub job handler: start pending, then transition downloading -> failed (with raw secrets!).
	stub.SetModelCacheJobHandler(func(req k8s.ModelCacheJobRequest) (k8s.JobStatus, bool) {
		if req.Operation == "download" {
			return k8s.JobStatus{Phase: "pending", Message: "scheduled"}, true
		}
		return k8s.JobStatus{}, false
	})

	createRes := callJSON(t, mux, http.MethodPost, "/api/v1/storage/models", map[string]string{
		"clusterId": "cls-1",
		"volumeId":  vol.ID,
		"repoId":    "Qwen/Qwen3-8B",
		"revision":  "main",
	})
	if createRes.Code != http.StatusCreated {
		t.Fatalf("create model: %d %s", createRes.Code, createRes.Body.String())
	}
	var entry1 store.ModelCacheRecord
	_ = json.Unmarshal(createRes.Body.Bytes(), &entry1)
	if entry1.Status != StatusPending || entry1.JobName == "" || entry1.UpdatedAt == "" {
		t.Fatalf("unexpected pending entry: %+v", entry1)
	}

	// Verify safe static tolerations + optional HF secret name forwarded to RunModelCacheJob.
	reqs := stub.RecordedJobRequests()
	if len(reqs) != 1 || reqs[0].HFSecretName != DefaultHFSecretName || len(reqs[0].StaticTolerations) != 1 || reqs[0].StaticTolerations[0].Key != "nvidia.com/gpu" {
		t.Fatalf("unexpected recorded job request: %+v", reqs)
	}

	// Reconcile pending -> downloading -> failed with raw secret redaction.
	stub.SetJobStatus(vol.Namespace, entry1.JobName, k8s.JobStatus{Phase: "running", Active: 1})
	list1 := callJSON(t, mux, http.MethodGet, "/api/v1/storage/models", nil)
	if !strings.Contains(list1.Body.String(), `"status":"downloading"`) {
		t.Fatalf("expected downloading status after reconcile, got %s", list1.Body.String())
	}

	stub.SetJobStatus(vol.Namespace, entry1.JobName, k8s.JobStatus{
		Phase:         "failed",
		Failed:        1,
		FailureDetail: "auth error HF_TOKEN=hf_rawsecret999999 Authorization: Bearer supersecret77",
	})
	list2 := callJSON(t, mux, http.MethodGet, "/api/v1/storage/models", nil)
	var listPayload struct {
		Items []store.ModelCacheRecord `json:"items"`
	}
	_ = json.Unmarshal(list2.Body.Bytes(), &listPayload)
	if len(listPayload.Items) != 1 || listPayload.Items[0].Status != StatusFailed {
		t.Fatalf("expected failed reconciled entry, got %+v", listPayload.Items)
	}
	fd := listPayload.Items[0].FailureDetail
	if strings.Contains(fd, "hf_rawsecret999999") || strings.Contains(fd, "supersecret77") || !strings.Contains(fd, "[REDACTED_HF_TOKEN]") || !strings.Contains(fd, "Bearer [REDACTED]") {
		t.Fatalf("expected redacted failureDetail, got %q", fd)
	}

	// Add a second entry sharing the exact same (clusterId, volumeId, subpath).
	createRes2 := callJSON(t, mux, http.MethodPost, "/api/v1/storage/models", map[string]string{
		"clusterId": "cls-1",
		"volumeId":  vol.ID,
		"repoId":    "Qwen/Qwen3-8B",
		"revision":  "main",
	})
	if createRes2.Code != http.StatusCreated {
		t.Fatalf("create second shared model: %d %s", createRes2.Code, createRes2.Body.String())
	}
	var entry2 store.ModelCacheRecord
	_ = json.Unmarshal(createRes2.Body.Bytes(), &entry2)

	// Deleting entry1 must preserve the shared source (NO delete job launched).
	del1 := callJSON(t, mux, http.MethodDelete, "/api/v1/storage/models/"+entry1.ID, nil)
	if del1.Code != http.StatusOK {
		t.Fatalf("delete shared entry1: %d %s", del1.Code, del1.Body.String())
	}
	var delResp1 DeleteModelCacheResponse
	_ = json.Unmarshal(del1.Body.Bytes(), &delResp1)
	if !delResp1.Deleted || !delResp1.SharedSourcePreserved || delResp1.JobName != "" {
		t.Fatalf("expected shared source preserved without delete job, got %+v", delResp1)
	}
	for _, rq := range stub.RecordedJobRequests() {
		if rq.Operation == "delete" {
			t.Fatalf("must not launch delete job while shared reference exists: %+v", rq)
		}
	}

	// Deleting the last remaining reference launches the delete job and leaves volume intact.
	del2 := callJSON(t, mux, http.MethodDelete, "/api/v1/storage/models/"+entry2.ID, nil)
	if del2.Code != http.StatusOK {
		t.Fatalf("delete last entry2: %d %s", del2.Code, del2.Body.String())
	}
	var delResp2 DeleteModelCacheResponse
	_ = json.Unmarshal(del2.Body.Bytes(), &delResp2)
	if !delResp2.Deleted || delResp2.SharedSourcePreserved || delResp2.JobName == "" {
		t.Fatalf("expected delete job launched for last ref, got %+v", delResp2)
	}
	if _, ok, _ := st.GetVolume(ctx, vol.ID); !ok {
		t.Fatal("deleting model cache entry must never delete the volume")
	}

	// Direct delete on nonexistent ID returns 404.
	missingModel := callJSON(t, mux, http.MethodDelete, "/api/v1/storage/models/mdl-missing", nil)
	if missingModel.Code != http.StatusNotFound {
		t.Fatalf("expected 404 deleting missing model, got %d", missingModel.Code)
	}
	missingVol := callJSON(t, mux, http.MethodDelete, "/api/v1/storage/volumes/vol-missing", nil)
	if missingVol.Code != http.StatusNotFound {
		t.Fatalf("expected 404 deleting missing volume, got %d", missingVol.Code)
	}
}

func TestVolumeScanSelfHealSemantics(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	stub := k8s.NewStubClient()
	seedCluster(t, st, "cls-1")
	mux := newTestStorageMux(st, stub)
	now := time.Now().UTC()

	// 1. NFS: failed -> ready self-heal when artifact is present.
	nfsVol := store.VolumeRecord{
		ID:        "vol-nfs",
		ClusterID: "cls-1",
		Name:      "nfs-vol",
		Kind:      "nfs",
		Namespace: "gpuvortex-storage",
		Capacity:  "200Gi",
		Path:      "/mnt/nfs",
		Status:    StatusReady,
		CreatedAt: now,
	}
	_ = st.SaveVolume(ctx, nfsVol)
	_ = st.SaveModelCache(ctx, store.ModelCacheRecord{
		ID:            "mdl-nfs-fail",
		ClusterID:     "cls-1",
		VolumeID:      nfsVol.ID,
		RepoID:        "Qwen/Qwen3-8B",
		Revision:      "main",
		Status:        StatusFailed,
		FailureDetail: "transient timeout",
		ScannedNodes:  []string{},
		CreatedAt:     now,
	})
	stub.SetVolumeScanArtifacts("gpuvortex-storage", nfsVol.Name, []k8s.VolumeScanArtifact{
		{
			RepoID:        "Qwen/Qwen3-8B",
			Revision:      "main",
			TargetSubpath: "models/Qwen--Qwen3-8B/main",
			SizeBytes:     4096,
			Present:       true,
			Nodes:         []string{"node-1"},
		},
	}, []string{"node-1", "node-2"})

	nfsScanRes := callJSON(t, mux, http.MethodPost, "/api/v1/storage/volumes/"+nfsVol.ID+"/scan", nil)
	if nfsScanRes.Code != http.StatusOK {
		t.Fatalf("nfs scan: %d %s", nfsScanRes.Code, nfsScanRes.Body.String())
	}
	var nfsScan VolumeScanResponse
	_ = json.Unmarshal(nfsScanRes.Body.Bytes(), &nfsScan)
	if nfsScan.HealedCount != 1 || nfsScan.Volume.LastScanAt == "" {
		t.Fatalf("expected nfs self-heal count=1 and lastScanAt set, got %+v", nfsScan)
	}
	gotNFS, _, _ := st.GetModelCache(ctx, "mdl-nfs-fail")
	if gotNFS.Status != StatusReady || gotNFS.FailureDetail != "" || gotNFS.SizeBytes != 4096 || gotNFS.UpdatedAt == "" {
		t.Fatalf("expected nfs entry healed to ready with cleared failureDetail, got %+v", gotNFS)
	}

	// 2. local-disk: NEVER self-heal failed -> ready; mark inconsistent ready entry stale and record scannedNodes.
	localVol := store.VolumeRecord{
		ID:        "vol-local",
		ClusterID: "cls-1",
		Name:      "local-vol",
		Kind:      "local-disk",
		Namespace: "gpuvortex-storage",
		Capacity:  "200Gi",
		Path:      "/mnt/models",
		Status:    StatusReady,
		CreatedAt: now,
	}
	_ = st.SaveVolume(ctx, localVol)
	_ = st.SaveModelCache(ctx, store.ModelCacheRecord{
		ID:            "mdl-local-fail",
		ClusterID:     "cls-1",
		VolumeID:      localVol.ID,
		RepoID:        "org/failed-local",
		Revision:      "main",
		Status:        StatusFailed,
		FailureDetail: "disk full",
		ScannedNodes:  []string{},
		CreatedAt:     now,
	})
	_ = st.SaveModelCache(ctx, store.ModelCacheRecord{
		ID:           "mdl-local-partial",
		ClusterID:    "cls-1",
		VolumeID:     localVol.ID,
		RepoID:       "org/partial-local",
		Revision:     "main",
		Status:       StatusReady,
		ScannedNodes: []string{},
		CreatedAt:    now,
	})
	stub.SetVolumeScanArtifacts("gpuvortex-storage", localVol.Name, []k8s.VolumeScanArtifact{
		{
			RepoID:        "org/failed-local",
			Revision:      "main",
			TargetSubpath: "models/org--failed-local/main",
			SizeBytes:     2048,
			Present:       true,
			Nodes:         []string{"node-1", "node-2"},
		},
		{
			RepoID:        "org/partial-local",
			Revision:      "main",
			TargetSubpath: "models/org--partial-local/main",
			SizeBytes:     1024,
			Present:       true,
			Nodes:         []string{"node-1"},
		},
	}, []string{"node-1", "node-2"})

	localScanRes := callJSON(t, mux, http.MethodPost, "/api/v1/storage/volumes/"+localVol.ID+"/scan", nil)
	if localScanRes.Code != http.StatusOK {
		t.Fatalf("local scan: %d %s", localScanRes.Code, localScanRes.Body.String())
	}
	var localScan VolumeScanResponse
	_ = json.Unmarshal(localScanRes.Body.Bytes(), &localScan)
	if localScan.HealedCount != 0 || localScan.StaleCount != 1 {
		t.Fatalf("expected local-disk healed=0 stale=1, got %+v", localScan)
	}
	gotLocalFail, _, _ := st.GetModelCache(ctx, "mdl-local-fail")
	if gotLocalFail.Status != StatusFailed || gotLocalFail.FailureDetail != "disk full" || len(gotLocalFail.ScannedNodes) != 2 {
		t.Fatalf("local-disk must NEVER self-heal failed -> ready, got %+v", gotLocalFail)
	}
	gotLocalPartial, _, _ := st.GetModelCache(ctx, "mdl-local-partial")
	if gotLocalPartial.Status != StatusStale || len(gotLocalPartial.ScannedNodes) != 2 {
		t.Fatalf("expected inconsistent local-disk entry marked stale with scannedNodes, got %+v", gotLocalPartial)
	}

	// 3. PVC: updates artifact size/nodes and marks missing ready entries stale without healing failed -> ready.
	pvcVol := store.VolumeRecord{
		ID:        "vol-pvc",
		ClusterID: "cls-1",
		Name:      "pvc-vol",
		Kind:      "pvc",
		Namespace: "gpuvortex-storage",
		Capacity:  "200Gi",
		Status:    StatusReady,
		CreatedAt: now,
	}
	_ = st.SaveVolume(ctx, pvcVol)
	_ = st.SaveModelCache(ctx, store.ModelCacheRecord{
		ID:            "mdl-pvc-fail",
		ClusterID:     "cls-1",
		VolumeID:      pvcVol.ID,
		RepoID:        "org/pvc-fail",
		Revision:      "main",
		Status:        StatusFailed,
		FailureDetail: "checksum mismatch",
		ScannedNodes:  []string{},
		CreatedAt:     now,
	})
	_ = st.SaveModelCache(ctx, store.ModelCacheRecord{
		ID:           "mdl-pvc-missing",
		ClusterID:    "cls-1",
		VolumeID:     pvcVol.ID,
		RepoID:       "org/pvc-missing",
		Revision:     "main",
		Status:       StatusReady,
		ScannedNodes: []string{},
		CreatedAt:    now,
	})
	stub.SetVolumeScanArtifacts("gpuvortex-storage", pvcVol.Name, []k8s.VolumeScanArtifact{
		{
			RepoID:        "org/pvc-fail",
			Revision:      "main",
			TargetSubpath: "models/org--pvc-fail/main",
			SizeBytes:     512,
			Present:       true,
			Nodes:         []string{"node-1"},
		},
	}, []string{"node-1"})

	pvcScanRes := callJSON(t, mux, http.MethodPost, "/api/v1/storage/volumes/"+pvcVol.ID+"/scan", nil)
	if pvcScanRes.Code != http.StatusOK {
		t.Fatalf("pvc scan: %d %s", pvcScanRes.Code, pvcScanRes.Body.String())
	}
	gotPVCFail, _, _ := st.GetModelCache(ctx, "mdl-pvc-fail")
	if gotPVCFail.Status != StatusFailed {
		t.Fatalf("pvc must not self-heal failed -> ready, got %+v", gotPVCFail)
	}
	gotPVCMissing, _, _ := st.GetModelCache(ctx, "mdl-pvc-missing")
	if gotPVCMissing.Status != StatusStale {
		t.Fatalf("expected missing pvc entry marked stale, got %+v", gotPVCMissing)
	}
}

func TestConcurrentDeleteVolumeListAndDeleteModelRaceSafety(t *testing.T) {
	ctx := context.Background()
	for iter := 0; iter < 15; iter++ {
		st := store.NewMemoryStore()
		stub := k8s.NewStubClient()
		stub.SetModelCacheJobHandler(func(req k8s.ModelCacheJobRequest) (k8s.JobStatus, bool) {
			return k8s.JobStatus{Phase: "pending"}, true
		})
		seedCluster(t, st, "cls-1")
		mux := newTestStorageMux(st, stub)

		volRes := callJSON(t, mux, http.MethodPost, "/api/v1/storage/volumes", map[string]string{
			"clusterId": "cls-1",
			"name":      "race-vol",
			"kind":      "pvc",
		})
		var vol store.VolumeRecord
		_ = json.Unmarshal(volRes.Body.Bytes(), &vol)

		modelIDs := make([]string, 0, 4)
		for i := 0; i < 4; i++ {
			mRes := callJSON(t, mux, http.MethodPost, "/api/v1/storage/models", map[string]string{
				"clusterId": "cls-1",
				"volumeId":  vol.ID,
				"repoId":    "org/model-" + string(rune('a'+i)),
				"revision":  "main",
			})
			var m store.ModelCacheRecord
			_ = json.Unmarshal(mRes.Body.Bytes(), &m)
			modelIDs = append(modelIDs, m.ID)
			// Mark job succeeded concurrently so ListModels wants to flip pending -> ready.
			stub.SetJobStatus(vol.Namespace, m.JobName, k8s.JobStatus{Phase: "succeeded", Succeeded: 1, SizeBytes: 1024})
		}

		var wg sync.WaitGroup
		errCh := make(chan string, 32)

		// DeleteVolume must succeed (200) without spurious 404 or 500 even as DeleteModel races.
		wg.Add(1)
		go func() {
			defer wg.Done()
			res := callJSON(t, mux, http.MethodDelete, "/api/v1/storage/volumes/"+vol.ID, nil)
			if res.Code != http.StatusOK {
				errCh <- "DeleteVolume got " + res.Result().Status + ": " + res.Body.String()
			}
		}()

		for _, mid := range modelIDs {
			wg.Add(1)
			go func(id string) {
				defer wg.Done()
				res := callJSON(t, mux, http.MethodDelete, "/api/v1/storage/models/"+id, nil)
				if res.Code != http.StatusOK && res.Code != http.StatusNotFound {
					errCh <- "DeleteModel got " + res.Result().Status + ": " + res.Body.String()
				}
			}(mid)
		}

		for j := 0; j < 4; j++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				res := callJSON(t, mux, http.MethodGet, "/api/v1/storage/models", nil)
				if res.Code != http.StatusOK {
					errCh <- "ListModels got " + res.Result().Status + ": " + res.Body.String()
				}
			}()
		}

		wg.Wait()
		close(errCh)
		for msg := range errCh {
			t.Fatalf("iter %d: %s", iter, msg)
		}

		vols, _ := st.ListVolumes(ctx)
		models, _ := st.ListModelCache(ctx)
		if len(vols) != 0 || len(models) != 0 {
			t.Fatalf("iter %d: expected clean store after cascade delete, got vols=%+v models=%+v", iter, vols, models)
		}
	}
}

type failOnWriteKubeClient struct {
	*k8s.StubClient
	nsWrites  int
	pvcWrites int
}

func (c *failOnWriteKubeClient) EnsureNamespace(_ context.Context, _ k8s.ClusterTarget, _ string, _ map[string]string) error {
	c.nsWrites++
	return nil
}

func (c *failOnWriteKubeClient) EnsurePVC(_ context.Context, _ k8s.ClusterTarget, _ k8s.PVCRequest) error {
	c.pvcWrites++
	return nil
}

func TestAdoptVolumeRecordIdempotentNoK8sWrites(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	seedCluster(t, st, "cls-adopt")
	kc := &failOnWriteKubeClient{StubClient: k8s.NewStubClient()}
	h := NewHandler(st, kc, "gpuvortex-storage")

	// Reject invalid inputs before mutating state.
	for _, bad := range []AdoptVolumeRequest{
		{ClusterID: "cls-adopt", Name: ""},
		{ClusterID: "cls-adopt", Name: "vol-1", Kind: "s3"},
		{ClusterID: "cls-adopt", Name: "vol-1", Namespace: "default"},
		{ClusterID: "cls-adopt", Name: "vol-1", Path: "../escape"},
	} {
		if _, err := h.ValidateAdoptVolumeRequest(bad); err == nil {
			t.Fatalf("expected ValidateAdoptVolumeRequest(%+v) error", bad)
		}
	}

	// First adoption creates store record with ZERO K8s namespace/PVC writes.
	vol1, created1, err := h.AdoptVolumeRecord(ctx, AdoptVolumeRequest{
		ClusterID:    "cls-adopt",
		Name:         "existing-model-pvc",
		Capacity:     "500Gi",
		StorageClass: "standard-rwx",
	})
	if err != nil {
		t.Fatalf("AdoptVolumeRecord create: %v", err)
	}
	if !created1 || vol1.Kind != "pvc" || vol1.Namespace != "gpuvortex-storage" || vol1.Capacity != "500Gi" || vol1.Status != StatusReady {
		t.Fatalf("unexpected adopted volume: created=%v vol=%+v", created1, vol1)
	}
	if kc.nsWrites != 0 || kc.pvcWrites != 0 {
		t.Fatalf("AdoptVolumeRecord must not write to K8s, got nsWrites=%d pvcWrites=%d", kc.nsWrites, kc.pvcWrites)
	}

	// Repeat adoption for same (clusterId, name) is idempotent.
	vol2, created2, err := h.AdoptVolumeRecord(ctx, AdoptVolumeRequest{
		ClusterID: "cls-adopt",
		Name:      "existing-model-pvc",
		Kind:      "pvc",
		Capacity:  "500Gi",
	})
	if err != nil {
		t.Fatalf("AdoptVolumeRecord duplicate: %v", err)
	}
	if created2 || vol2.ID != vol1.ID {
		t.Fatalf("expected idempotent duplicate return, got created=%v vol1=%s vol2=%s", created2, vol1.ID, vol2.ID)
	}
	vols, _ := st.ListVolumes(ctx)
	if len(vols) != 1 {
		t.Fatalf("expected 1 volume stored, got %d", len(vols))
	}
}

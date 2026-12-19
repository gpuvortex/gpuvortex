// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func newTestDepMux(h *Handler) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/v1/deployments", h.Create)
	mux.HandleFunc("GET /api/v1/deployments/{id}/status", h.Status)
	mux.HandleFunc("DELETE /api/v1/deployments/{id}", h.Delete)
	mux.HandleFunc("GET /api/v1/deployments/orphans", h.ListOrphans)
	mux.HandleFunc("POST /api/v1/deployments/orphans/clean", h.CleanOrphans)
	return mux
}

func doDepJSON(t *testing.T, mux http.Handler, method, path string, body any) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		if err := json.NewEncoder(&buf).Encode(body); err != nil {
			t.Fatalf("encode body: %v", err)
		}
	}
	req := httptest.NewRequest(method, path, &buf)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)
	return rec
}

func seedCluster(t *testing.T, st store.Store, id, name string) {
	t.Helper()
	err := st.SaveCluster(context.Background(), store.ClusterRecord{
		ID:             id,
		Name:           name,
		Ready:          true,
		InventoryLevel: k8s.InventoryVerified,
		CreatedAt:      time.Now().UTC(),
	})
	if err != nil {
		t.Fatalf("save cluster: %v", err)
	}
}

func TestPoolModeCreateAndReleaseOnDelete(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	stub := k8s.NewStubClient()
	seedCluster(t, st, "cls-pool", "pool-cluster")

	h := NewHandlerWithOptions(st, stub, Options{
		NamespacePrefix:   "gpuvortex-run-",
		PoolMode:          config.NamespacePoolModePool,
		PoolPrefix:        "gpuvortex-run-pool-",
		StorageNamespace:  "gpuvortex-storage",
		InstanceID:        "inst-test",
		DeleteSyncTimeout: 2 * time.Second,
	})
	mux := newTestDepMux(h)

	res := doDepJSON(t, mux, http.MethodPost, "/api/v1/deployments", map[string]any{
		"name":      "qwen-pool",
		"clusterId": "cls-pool",
		"model":     "Qwen/Qwen3-8B",
	})
	if res.Code != http.StatusCreated {
		t.Fatalf("expected 201 pool create, got %d: %s", res.Code, res.Body.String())
	}
	var dep store.DeploymentRecord
	if err := json.Unmarshal(res.Body.Bytes(), &dep); err != nil {
		t.Fatalf("unmarshal dep: %v", err)
	}
	if dep.Namespace != "gpuvortex-run-pool-01" || !strings.Contains(dep.EndpointURL, "gpuvortex-run-pool-01") {
		t.Fatalf("expected pooled namespace gpuvortex-run-pool-01, got %+v", dep)
	}
	if !strings.Contains(dep.Manifest, `"namespace": "gpuvortex-run-pool-01"`) {
		t.Fatalf("expected manifest rendered into pool namespace:\n%s", dep.Manifest)
	}

	// Delete releases the Lease cleanly instead of deleting the pooled namespace.
	delRes := doDepJSON(t, mux, http.MethodDelete, "/api/v1/deployments/"+dep.ID, nil)
	if delRes.Code != http.StatusOK {
		t.Fatalf("expected 200 sync delete, got %d: %s", delRes.Code, delRes.Body.String())
	}
	var delBody DeleteDeploymentResponse
	_ = json.Unmarshal(delRes.Body.Bytes(), &delBody)
	if !delBody.Deleted || delBody.ID != dep.ID || delBody.Status != "deleted" {
		t.Fatalf("unexpected delete response: %+v", delBody)
	}
	managed, err := stub.ListManagedNamespaces(ctx, "", "gpuvortex-run-", "gpuvortex-run-pool-")
	if err != nil {
		t.Fatalf("ListManagedNamespaces: %v", err)
	}
	if len(managed) != 1 || managed[0].Name != "gpuvortex-run-pool-01" || managed[0].ActiveLease != nil {
		t.Fatalf("expected released reusable pool namespace gpuvortex-run-pool-01, got %+v", managed)
	}
}

func TestAsyncDeleteAndSurfacedErrors(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	stub := k8s.NewStubClient()
	seedCluster(t, st, "cls-1", "async-cluster")

	h := NewHandlerWithOptions(st, stub, Options{
		NamespacePrefix:   "gpuvortex-run-",
		PoolMode:          config.NamespacePoolModeDynamic,
		StorageNamespace:  "gpuvortex-storage",
		InstanceID:        "inst-test",
		DeleteSyncTimeout: 50 * time.Millisecond,
	})
	mux := newTestDepMux(h)

	// 1. Slow teardown returns 202 Accepted, marks deleting, and completes in background.
	createRes := doDepJSON(t, mux, http.MethodPost, "/api/v1/deployments", map[string]any{
		"name":      "slow-dep",
		"clusterId": "cls-1",
		"model":     "Qwen/Qwen3-8B",
	})
	if createRes.Code != http.StatusCreated {
		t.Fatalf("create slow-dep: %d %s", createRes.Code, createRes.Body.String())
	}
	var dep store.DeploymentRecord
	_ = json.Unmarshal(createRes.Body.Bytes(), &dep)

	stub.SetDeleteDelay(180 * time.Millisecond)
	delRes := doDepJSON(t, mux, http.MethodDelete, "/api/v1/deployments/"+dep.ID, nil)
	if delRes.Code != http.StatusAccepted {
		t.Fatalf("expected 202 Accepted on slow delete, got %d: %s", delRes.Code, delRes.Body.String())
	}
	var delBody DeleteDeploymentResponse
	_ = json.Unmarshal(delRes.Body.Bytes(), &delBody)
	if delBody.Deleted || delBody.Status != "deleting" || delBody.ID != dep.ID {
		t.Fatalf("unexpected 202 body: %+v", delBody)
	}

	// Status reports deleting while in progress.
	stRes := doDepJSON(t, mux, http.MethodGet, "/api/v1/deployments/"+dep.ID+"/status", nil)
	if stRes.Code != http.StatusOK || !strings.Contains(stRes.Body.String(), `"phase":"deleting"`) {
		t.Fatalf("expected status phase=deleting, got %d: %s", stRes.Code, stRes.Body.String())
	}

	// Duplicate DELETE while deleting also returns 202 Accepted without spawning duplicate error.
	dupDel := doDepJSON(t, mux, http.MethodDelete, "/api/v1/deployments/"+dep.ID, nil)
	if dupDel.Code != http.StatusAccepted {
		t.Fatalf("expected 202 on duplicate deleting call, got %d: %s", dupDel.Code, dupDel.Body.String())
	}

	// Wait for background teardown to remove record from Store.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		_, found, _ := st.GetDeployment(ctx, dep.ID)
		if !found {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if _, found, _ := st.GetDeployment(ctx, dep.ID); found {
		t.Fatal("expected background teardown to delete deployment record from store")
	}

	// 2. Real DeleteDynamoDeployment error is surfaced (never swallowed) and marks delete_failed with redacted detail.
	stub.SetDeleteDelay(0)
	stub.SetDeleteDeploymentHook(func(_ context.Context, _ k8s.ClusterTarget, _, _ string) error {
		return errors.New("webhook denied delete with Bearer top-secret-token-999")
	})
	failCreate := doDepJSON(t, mux, http.MethodPost, "/api/v1/deployments", map[string]any{
		"name":      "fail-del",
		"clusterId": "cls-1",
		"model":     "Qwen/Qwen3-8B",
	})
	var failDep store.DeploymentRecord
	_ = json.Unmarshal(failCreate.Body.Bytes(), &failDep)

	failDel := doDepJSON(t, mux, http.MethodDelete, "/api/v1/deployments/"+failDep.ID, nil)
	if failDel.Code != http.StatusBadGateway {
		t.Fatalf("expected 502 on DeleteDynamoDeployment error, got %d: %s", failDel.Code, failDel.Body.String())
	}
	if strings.Contains(failDel.Body.String(), "top-secret-token-999") || !strings.Contains(failDel.Body.String(), "[REDACTED]") {
		t.Fatalf("expected redacted delete error, got %s", failDel.Body.String())
	}
	saved, found, _ := st.GetDeployment(ctx, failDep.ID)
	if !found || saved.Status != "delete_failed" {
		t.Fatalf("expected deployment marked delete_failed, got found=%v rec=%+v", found, saved)
	}

	// 3. Background async delete failure marks delete_failed after 202.
	stub.SetDeleteDelay(120 * time.Millisecond)
	bgCreate := doDepJSON(t, mux, http.MethodPost, "/api/v1/deployments", map[string]any{
		"name":      "bg-fail-del",
		"clusterId": "cls-1",
		"model":     "Qwen/Qwen3-8B",
	})
	var bgDep store.DeploymentRecord
	_ = json.Unmarshal(bgCreate.Body.Bytes(), &bgDep)

	bgDel := doDepJSON(t, mux, http.MethodDelete, "/api/v1/deployments/"+bgDep.ID, nil)
	if bgDel.Code != http.StatusAccepted {
		t.Fatalf("expected 202 for slow failing delete, got %d", bgDel.Code)
	}
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		cur, ok, _ := st.GetDeployment(ctx, bgDep.ID)
		if ok && cur.Status == "delete_failed" {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	cur, ok, _ := st.GetDeployment(ctx, bgDep.ID)
	if !ok || cur.Status != "delete_failed" {
		t.Fatalf("expected async failure to mark delete_failed, got ok=%v status=%q", ok, cur.Status)
	}
	bgStatus := doDepJSON(t, mux, http.MethodGet, "/api/v1/deployments/"+bgDep.ID+"/status", nil)
	if strings.Contains(bgStatus.Body.String(), "top-secret-token-999") || !strings.Contains(bgStatus.Body.String(), "delete_failed") {
		t.Fatalf("expected redacted delete_failed status, got %s", bgStatus.Body.String())
	}
}

func TestOrphanListingAndStrictSafeCleanup(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	stub := k8s.NewStubClient()
	seedCluster(t, st, "cls-o", "orphan-cluster")

	h := NewHandlerWithOptions(st, stub, Options{
		NamespacePrefix:  "gpuvortex-run-",
		PoolMode:         config.NamespacePoolModeDynamic,
		PoolPrefix:       "gpuvortex-run-pool-",
		StorageNamespace: "gpuvortex-storage",
		InstanceID:       "inst-1",
	})
	mux := newTestDepMux(h)

	// Active Store deployment namespace.
	_ = st.SaveDeployment(ctx, store.DeploymentRecord{
		ID:        "dep-live",
		Name:      "live",
		ClusterID: "cls-o",
		Namespace: "gpuvortex-run-live",
		Status:    "ready",
		CreatedAt: time.Now().UTC(),
	})
	_ = stub.EnsureNamespace(ctx, k8s.ClusterTarget{ID: "cls-o"}, "gpuvortex-run-live", nil)

	// Active unexpired Lease pool namespace (no Store record).
	_, err := stub.AcquirePoolNamespace(ctx, "", "gpuvortex-run-pool-", "cls-o", "dep-other-inst", "inst-other")
	if err != nil {
		t.Fatalf("acquire active lease: %v", err)
	}

	// Active CR without Store record.
	_ = stub.ApplyManifest(ctx, k8s.ClusterTarget{ID: "cls-o"}, "gpuvortex-run-with-cr", `{"apiVersion":"nvidia.com/v1beta1","kind":"DynamoGraphDeployment","metadata":{"name":"dynamo"},"spec":{"backendFramework":"vllm"}}`)

	// Protected namespaces.
	stub.SeedManagedNamespace(k8s.ManagedNamespace{Name: "gpuvortex-storage", Protected: true})
	stub.SeedManagedNamespace(k8s.ManagedNamespace{Name: "kube-system", Protected: true})

	// Genuine orphan dynamic namespace.
	stub.SeedManagedNamespace(k8s.ManagedNamespace{Name: "gpuvortex-run-stale-dyn"})

	// Genuine orphan expired-lease pool namespace.
	expiredClaim := k8s.NamespaceClaim{
		Namespace:            "gpuvortex-run-pool-02",
		LeaseName:            k8s.DefaultNamespaceClaimLeaseName,
		HolderIdentity:       "inst-dead:cls-o:dep-dead",
		ClusterID:            "cls-o",
		DeploymentID:         "dep-dead",
		State:                k8s.NamespaceClaimStateOccupied,
		LeaseDurationSeconds: 60,
		RenewedAt:            time.Now().UTC().Add(-15 * time.Minute),
	}
	stub.SeedManagedNamespace(k8s.ManagedNamespace{
		Name:         "gpuvortex-run-pool-02",
		PoolManaged:  true,
		ActiveLease:  &expiredClaim,
		LeaseExpired: true,
	})

	// ListOrphans must return ONLY gpuvortex-run-stale-dyn and gpuvortex-run-pool-02.
	listRes := doDepJSON(t, mux, http.MethodGet, "/api/v1/deployments/orphans?clusterId=cls-o", nil)
	if listRes.Code != http.StatusOK {
		t.Fatalf("ListOrphans: %d %s", listRes.Code, listRes.Body.String())
	}
	var listBody OrphanListResponse
	if err := json.Unmarshal(listRes.Body.Bytes(), &listBody); err != nil {
		t.Fatalf("unmarshal orphans: %v", err)
	}
	if len(listBody.Items) != 2 {
		t.Fatalf("expected exactly 2 orphan namespaces, got %+v", listBody.Items)
	}
	gotNames := map[string]bool{}
	for _, item := range listBody.Items {
		gotNames[item.Namespace] = true
	}
	if !gotNames["gpuvortex-run-stale-dyn"] || !gotNames["gpuvortex-run-pool-02"] {
		t.Fatalf("unexpected orphan list: %+v", listBody.Items)
	}

	// Unknown field in CleanOrphans must fail strict DecodeJSON with 400.
	badRes := doDepJSON(t, mux, http.MethodPost, "/api/v1/deployments/orphans/clean", map[string]any{
		"clusterId": "cls-o",
		"bogus":     true,
	})
	if badRes.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on unknown field, got %d: %s", badRes.Code, badRes.Body.String())
	}

	// Dry run reports would_delete on genuine orphans and skips protected/active namespaces.
	dryRes := doDepJSON(t, mux, http.MethodPost, "/api/v1/deployments/orphans/clean", map[string]any{
		"clusterId": "cls-o",
		"dryRun":    true,
		"namespaces": []string{
			"gpuvortex-storage",
			"kube-system",
			"gpuvortex-run-live",
			"gpuvortex-run-pool-01",
			"gpuvortex-run-with-cr",
			"gpuvortex-run-stale-dyn",
		},
	})
	if dryRes.Code != http.StatusOK {
		t.Fatalf("dryRun CleanOrphans: %d %s", dryRes.Code, dryRes.Body.String())
	}
	var dryBody CleanOrphansResponse
	_ = json.Unmarshal(dryRes.Body.Bytes(), &dryBody)
	if !dryBody.DryRun || len(dryBody.Deleted) != 0 || len(dryBody.Skipped) != 5 {
		t.Fatalf("unexpected dryRun response: %+v", dryBody)
	}

	// Real clean deletes ONLY verified orphans even when protected/active names are explicitly passed.
	cleanRes := doDepJSON(t, mux, http.MethodPost, "/api/v1/deployments/orphans/clean", map[string]any{
		"clusterId": "cls-o",
		"dryRun":    false,
		"namespaces": []string{
			"gpuvortex-storage",
			"kube-system",
			"gpuvortex-run-live",
			"gpuvortex-run-pool-01",
			"gpuvortex-run-with-cr",
			"gpuvortex-run-stale-dyn",
			"gpuvortex-run-pool-02",
		},
	})
	if cleanRes.Code != http.StatusOK {
		t.Fatalf("CleanOrphans: %d %s", cleanRes.Code, cleanRes.Body.String())
	}
	var cleanBody CleanOrphansResponse
	_ = json.Unmarshal(cleanRes.Body.Bytes(), &cleanBody)
	if len(cleanBody.Deleted) != 2 || len(cleanBody.Skipped) != 5 {
		t.Fatalf("expected 2 deleted and 5 skipped, got %+v", cleanBody)
	}

	// Verify active/protected namespaces remain intact.
	afterManaged, _ := stub.ListManagedNamespaces(ctx, "", "gpuvortex-run-", "gpuvortex-run-pool-")
	afterSet := map[string]bool{}
	for _, m := range afterManaged {
		afterSet[m.Name] = true
	}
	for _, keep := range []string{"gpuvortex-storage", "kube-system", "gpuvortex-run-live", "gpuvortex-run-pool-01", "gpuvortex-run-with-cr"} {
		if !afterSet[keep] {
			t.Fatalf("expected protected/active namespace %q to remain, got %+v", keep, afterSet)
		}
	}
	if afterSet["gpuvortex-run-stale-dyn"] || afterSet["gpuvortex-run-pool-02"] {
		t.Fatalf("expected orphan namespaces deleted, got %+v", afterSet)
	}
}

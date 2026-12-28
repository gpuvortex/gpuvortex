// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/deployment"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/storage"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

type testEnv struct {
	store store.Store
	k8s   *k8s.StubClient
	srv   *Server
	depH  *deployment.Handler
	clsID string
}

func newFullTestEnv(t *testing.T, profiles []string, prefixes []string) *testEnv {
	t.Helper()
	st := store.NewMemoryStore()
	kc := k8s.NewStubClient()
	depH := deployment.NewHandlerWithOptions(st, kc, deployment.Options{
		NamespacePrefix:   "gpuvortex-run-",
		StorageNamespace:  "gpuvortex-storage",
		DeleteSyncTimeout: 250 * time.Millisecond,
	})
	srv := NewServer(Options{
		Store:               st,
		K8s:                 kc,
		Profiles:            profiles,
		StoragePathPrefixes: prefixes,
		StorageNamespace:    "gpuvortex-storage",
		DeploymentOptions: deployment.Options{
			NamespacePrefix:   "gpuvortex-run-",
			StorageNamespace:  "gpuvortex-storage",
			DeleteSyncTimeout: 250 * time.Millisecond,
		},
		Deployments: depH,
		BuildInfo: BuildInfo{
			Version: "0.4.2-test",
			Commit:  "cafe123",
		},
	})
	cls := store.ClusterRecord{
		ID:             "cls-test1",
		Name:           "h100-primary",
		Description:    "Primary Dynamo cluster",
		KubeconfigSet:  true,
		Kubeconfig:     "apiVersion: v1\nkind: Config\ntoken: super-secret-kubeconfig-value",
		Ready:          true,
		K8sVersion:     "v1.31.0-stub",
		InventoryLevel: k8s.InventoryVerified,
		GPUs: []k8s.GPUGroup{
			{Vendor: "nvidia", ResourceName: "nvidia.com/gpu", NodeCount: 2, TotalGPUs: 8, AllocatableGPUs: 8},
		},
		NodeSummary: k8s.ClusterNodeSummary{
			TotalNodes:       2,
			ReadyNodes:       2,
			SchedulableNodes: 2,
			GPUNodes:         2,
			RuntimeClasses:   []string{"nvidia"},
		},
		Warnings:  []string{},
		CreatedAt: time.Now().UTC(),
	}
	if err := st.SaveCluster(context.Background(), cls); err != nil {
		t.Fatalf("seed cluster: %v", err)
	}
	return &testEnv{
		store: st,
		k8s:   kc,
		srv:   srv,
		depH:  depH,
		clsID: cls.ID,
	}
}

func callTool(t *testing.T, srv *Server, name string, args map[string]any) (CallToolResult, map[string]any) {
	t.Helper()
	var rawArgs json.RawMessage
	if args != nil {
		b, err := json.Marshal(args)
		if err != nil {
			t.Fatalf("marshal args for %s: %v", name, err)
		}
		rawArgs = b
	}
	resp := srv.HandleRequest(context.Background(), Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`1`),
		Method:  "tools/call",
		Params: mustMarshal(t, CallToolParams{
			Name:      name,
			Arguments: rawArgs,
		}),
	})
	if resp == nil || resp.Error != nil {
		t.Fatalf("tool %s returned RPC error: %+v", name, resp)
	}
	res := resp.Result.(CallToolResult)
	if len(res.Content) != 1 {
		t.Fatalf("tool %s expected 1 content block, got %+v", name, res)
	}
	var payload map[string]any
	if err := json.Unmarshal([]byte(res.Content[0].Text), &payload); err != nil {
		t.Fatalf("tool %s returned invalid JSON %q: %v", name, res.Content[0].Text, err)
	}
	return res, payload
}

func mustMarshal(t *testing.T, v any) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return b
}

func TestToolInventoryAndAnnotations(t *testing.T) {
	coreTools := []string{
		"server_info",
		"cluster_list",
		"cluster_get",
		"cluster_nodes_get",
		"cluster_readiness_probe",
		"placement_probe",
		"deployment_list",
		"deployment_plan",
		"deployment_plan_list",
		"deployment_plan_get",
		"deployment_create",
		"deployment_get",
		"deployment_diagnose",
		"deployment_logs",
		"deployment_runtime_config_patch",
		"deployment_delete",
	}
	storageTools := []string{
		"storage_volume_list",
		"storage_volume_create",
		"storage_volume_scan",
		"model_cache_create",
		"model_cache_delete",
		"catalog_model_list",
	}
	estimateTools := []string{
		"estimate_support",
		"estimate_replay",
		"estimate_recommend",
	}
	simulationTools := []string{
		"trace_list",
		"simulation_start",
		"simulation_get",
		"simulation_stop",
		"evaluation_compare",
	}

	coreEnv := newFullTestEnv(t, []string{"core"}, nil)
	coreList := coreEnv.srv.HandleRequest(context.Background(), Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`1`),
		Method:  "tools/list",
	}).Result.(ListToolsResult)

	coreMap := make(map[string]ToolSpec, len(coreList.Tools))
	for _, spec := range coreList.Tools {
		coreMap[spec.Name] = spec
		if spec.Annotations == nil {
			t.Fatalf("tool %s missing annotations", spec.Name)
		}
	}
	for _, want := range coreTools {
		if _, ok := coreMap[want]; !ok {
			t.Fatalf("missing core tool %q in tools/list", want)
		}
	}
	for _, hidden := range append(append([]string{}, storageTools...), append(estimateTools, simulationTools...)...) {
		if _, ok := coreMap[hidden]; ok {
			t.Fatalf("non-core tool %q must be hidden when only core profile is enabled", hidden)
		}
	}
	if !coreMap["deployment_delete"].Annotations.DestructiveHint {
		t.Fatal("deployment_delete must set destructiveHint=true")
	}
	if !coreMap["cluster_list"].Annotations.ReadOnlyHint || !coreMap["cluster_list"].Annotations.IdempotentHint {
		t.Fatal("cluster_list must set readOnlyHint=true and idempotentHint=true")
	}
	if len(coreList.Tools) != 16 {
		t.Fatalf("expected 16 core tools, got %d", len(coreList.Tools))
	}
	if !coreMap["deployment_plan_list"].Annotations.ReadOnlyHint || !coreMap["deployment_plan_list"].Annotations.IdempotentHint || coreMap["deployment_plan_list"].Annotations.DestructiveHint || coreMap["deployment_plan_list"].Annotations.OpenWorldHint {
		t.Fatalf("unexpected deployment_plan_list annotations: %+v", coreMap["deployment_plan_list"].Annotations)
	}
	if !coreMap["deployment_plan_get"].Annotations.ReadOnlyHint || !coreMap["deployment_plan_get"].Annotations.IdempotentHint || coreMap["deployment_plan_get"].Annotations.DestructiveHint || coreMap["deployment_plan_get"].Annotations.OpenWorldHint {
		t.Fatalf("unexpected deployment_plan_get annotations: %+v", coreMap["deployment_plan_get"].Annotations)
	}
	probeAnn := coreMap["cluster_readiness_probe"].Annotations
	if !probeAnn.ReadOnlyHint || !probeAnn.IdempotentHint || probeAnn.DestructiveHint || probeAnn.OpenWorldHint {
		t.Fatalf("unexpected cluster_readiness_probe annotations: %+v", probeAnn)
	}
	if !coreMap["deployment_get"].Annotations.ReadOnlyHint {
		t.Fatal("deployment_get must set readOnlyHint=true")
	}

	fullEnv := newFullTestEnv(t, []string{"core", "storage"}, []string{"/mnt/models"})
	fullList := fullEnv.srv.HandleRequest(context.Background(), Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`2`),
		Method:  "tools/list",
	}).Result.(ListToolsResult)
	fullMap := make(map[string]ToolSpec, len(fullList.Tools))
	for _, spec := range fullList.Tools {
		fullMap[spec.Name] = spec
	}
	for _, want := range append(coreTools, storageTools...) {
		if _, ok := fullMap[want]; !ok {
			t.Fatalf("missing tool %q in core+storage tools/list", want)
		}
	}
	if !fullMap["model_cache_delete"].Annotations.DestructiveHint {
		t.Fatal("model_cache_delete must set destructiveHint=true")
	}
	catAnn := fullMap["catalog_model_list"].Annotations
	if !catAnn.ReadOnlyHint || !catAnn.IdempotentHint || catAnn.DestructiveHint || catAnn.OpenWorldHint {
		t.Fatalf("unexpected catalog_model_list annotations: %+v", catAnn)
	}
}

type forbiddenNodesClient struct {
	*k8s.StubClient
}

func (c *forbiddenNodesClient) InspectNodes(_ context.Context, _ string) ([]k8s.NodeInfo, k8s.ClusterNodeSummary, error) {
	return nil, k8s.ClusterNodeSummary{}, k8s.ErrForbidden
}

func (c *forbiddenNodesClient) ListRuntimeClasses(_ context.Context, _ string) ([]string, error) {
	return nil, k8s.ErrForbidden
}

func (c *forbiddenNodesClient) CheckPlacementPreflight(_ context.Context, _ string, _ k8s.PlacementPreflightRequest) (k8s.PlacementPreflightResult, error) {
	return k8s.PlacementPreflightResult{
		FitsNow:               nil,
		FitReason:             "node inventory unverified due to Kubernetes RBAC 403 Forbidden; skipping placement gate",
		AggregateCapacityFits: nil,
		InventoryLevel:        k8s.InventoryUnverified,
		AutoTolerations:       []k8s.NodeTaint{},
		Warnings:              []string{"node inventory unverified due to Kubernetes RBAC 403 Forbidden"},
	}, nil
}

type diagnoseLogsClient struct {
	*k8s.StubClient
	pods   []k8s.PodDiagnostic
	events []k8s.ClusterEvent
	logs   string
}

func (c *diagnoseLogsClient) ListPods(_ context.Context, _, _ string) ([]k8s.PodDiagnostic, error) {
	return c.pods, nil
}

func (c *diagnoseLogsClient) ListEvents(_ context.Context, _, _ string) ([]k8s.ClusterEvent, error) {
	return c.events, nil
}

func (c *diagnoseLogsClient) GetPodLogs(_ context.Context, _, _, podName, container string, _, limitBytes int64) (k8s.PodLogResponse, error) {
	if limitBytes <= 0 || limitBytes > k8s.MaxPodLogBytes {
		limitBytes = k8s.MaxPodLogBytes
	}
	content := c.logs
	truncated := false
	if int64(len(content)) > limitBytes {
		content = content[:limitBytes]
		truncated = true
	}
	return k8s.PodLogResponse{
		PodName:       podName,
		Container:     container,
		Content:       content,
		Bytes:         len(content),
		Truncated:     truncated,
		UntrustedText: true,
	}, nil
}

func TestClusterToolsAndRBACUnverified(t *testing.T) {
	env := newFullTestEnv(t, []string{"core"}, nil)

	res, listPayload := callTool(t, env.srv, "cluster_list", map[string]any{})
	if res.IsError {
		t.Fatalf("cluster_list failed: %+v", listPayload)
	}
	if strings.Contains(res.Content[0].Text, "super-secret-kubeconfig-value") || strings.Contains(res.Content[0].Text, `"kubeconfig"`) {
		t.Fatalf("cluster_list leaked kubeconfig: %s", res.Content[0].Text)
	}
	srvMeta := listPayload["server"].(map[string]any)
	if srvMeta["product"] != "gpuvortex" || srvMeta["version"] != "0.4.2-test" || srvMeta["commit"] != "cafe123" {
		t.Fatalf("unexpected server metadata: %+v", srvMeta)
	}

	getRes, getPayload := callTool(t, env.srv, "cluster_get", map[string]any{"cluster_id": env.clsID})
	if getRes.IsError || getPayload["inventoryLevel"] != k8s.InventoryVerified {
		t.Fatalf("unexpected cluster_get: %+v", getPayload)
	}
	if strings.Contains(getRes.Content[0].Text, "super-secret-kubeconfig-value") {
		t.Fatalf("cluster_get leaked kubeconfig: %s", getRes.Content[0].Text)
	}

	nodesRes, nodesPayload := callTool(t, env.srv, "cluster_nodes_get", map[string]any{"cluster_id": env.clsID})
	if nodesRes.IsError || nodesPayload["inventoryLevel"] != k8s.InventoryVerified {
		t.Fatalf("unexpected cluster_nodes_get: %+v", nodesPayload)
	}

	fitRes, fitPayload := callTool(t, env.srv, "placement_probe", map[string]any{
		"cluster_id":           env.clsID,
		"replicas":             2,
		"tensor_parallel_size": 2,
	})
	if fitRes.IsError || fitPayload["fits_now"] != true || fitPayload["aggregate_capacity_fits"] != true {
		t.Fatalf("expected fits_now=true, got: %+v", fitPayload)
	}

	noFitRes, noFitPayload := callTool(t, env.srv, "placement_probe", map[string]any{
		"cluster_id":           env.clsID,
		"replicas":             4,
		"tensor_parallel_size": 4,
	})
	if noFitRes.IsError || noFitPayload["fits_now"] != false || noFitPayload["aggregate_capacity_fits"] != false {
		t.Fatalf("expected fits_now=false, got: %+v", noFitPayload)
	}

	// Verify 403 RBAC graceful degradation yields unverified and explicit JSON null fits_now.
	fbClient := &forbiddenNodesClient{StubClient: k8s.NewStubClient()}
	fbStore := store.NewMemoryStore()
	_ = fbStore.SaveCluster(context.Background(), store.ClusterRecord{ID: "cls-rbac", Name: "restricted"})
	fbSrv := NewServer(Options{Store: fbStore, K8s: fbClient, Profiles: []string{"core"}})

	fbNodesRes, fbNodes := callTool(t, fbSrv, "cluster_nodes_get", map[string]any{"cluster_id": "cls-rbac"})
	if fbNodesRes.IsError || fbNodes["inventoryLevel"] != k8s.InventoryUnverified {
		t.Fatalf("expected unverified cluster_nodes_get, got: %+v", fbNodes)
	}

	fbProbeRes, fbProbe := callTool(t, fbSrv, "placement_probe", map[string]any{"cluster_id": "cls-rbac", "replicas": 1})
	if fbProbeRes.IsError {
		t.Fatalf("expected graceful placement_probe on 403, got: %+v", fbProbe)
	}
	if !strings.Contains(fbProbeRes.Content[0].Text, `"fits_now":null`) || !strings.Contains(fbProbeRes.Content[0].Text, `"aggregate_capacity_fits":null`) {
		t.Fatalf("expected explicit null tri-state fields, got: %s", fbProbeRes.Content[0].Text)
	}
	if fbProbe["inventory_level"] != k8s.InventoryUnverified {
		t.Fatalf("expected inventory_level=unverified, got: %+v", fbProbe)
	}
}

func TestClusterReadinessProbeToolAndSecretGuard(t *testing.T) {
	env := newFullTestEnv(t, []string{"core"}, nil)

	// Happy path returns readiness details without leaking stored kubeconfig.
	res, payload := callTool(t, env.srv, "cluster_readiness_probe", map[string]any{"cluster_id": env.clsID})
	if res.IsError {
		t.Fatalf("cluster_readiness_probe failed: %+v", payload)
	}
	raw := res.Content[0].Text
	if strings.Contains(raw, "super-secret-kubeconfig-value") || strings.Contains(raw, `"kubeconfig"`) {
		t.Fatalf("cluster_readiness_probe leaked kubeconfig: %s", raw)
	}
	if payload["clusterId"] != env.clsID || payload["ready"] != true || payload["inventoryLevel"] != k8s.InventoryVerified {
		t.Fatalf("unexpected cluster_readiness_probe header: %+v", payload)
	}
	if _, ok := payload["dynamo"].(map[string]any); !ok {
		t.Fatalf("expected dynamo object, got %+v", payload["dynamo"])
	}
	storageReuse, ok := payload["storageReuse"].(map[string]any)
	if !ok || storageReuse["hfTokenSecretPresent"] != true {
		t.Fatalf("expected storageReuse with hfTokenSecretPresent=true, got %+v", payload["storageReuse"])
	}
	if _, ok := payload["monitoring"].(map[string]any); !ok {
		t.Fatalf("expected monitoring object, got %+v", payload["monitoring"])
	}
	if _, ok := payload["setupHints"].([]any); !ok {
		t.Fatalf("expected setupHints slice, got %+v", payload["setupHints"])
	}

	// Secret-bearing warnings are redacted and wrapped as untrustedText=true.
	env.k8s.SetStorageReuseProbeResult(k8s.StorageReuseProbe{
		Namespace:            "gpuvortex-storage",
		NamespaceExists:      true,
		AccessLevel:          k8s.InventoryUnverified,
		HFTokenSecretPresent: nil,
		HFTokenSecretName:    "gpuvortex-hf-token",
		PVCs:                 []k8s.ReusablePVCInfo{},
		Warnings:             []string{"secret check failed HF_TOKEN=hf_LeakedTokenValue999"},
	}, nil)
	env.k8s.SetMonitoringProbeResult(nil, []string{"probe saw Bearer SuperSecretBearer999"}, nil)
	env.k8s.SetDynamoPlatformStatus(k8s.DynamoPlatformStatus{
		Installed: false,
		Namespace: "dynamo-system",
		Version:   "unknown",
		Message:   "dynamo-system namespace not found",
	}, nil)

	warnRes, warnPayload := callTool(t, env.srv, "cluster_readiness_probe", map[string]any{"cluster_id": env.clsID})
	if warnRes.IsError {
		t.Fatalf("cluster_readiness_probe warning case failed: %+v", warnPayload)
	}
	warnText := warnRes.Content[0].Text
	if strings.Contains(warnText, "hf_LeakedTokenValue999") || strings.Contains(warnText, "SuperSecretBearer999") {
		t.Fatalf("cluster_readiness_probe leaked secret in warnings: %s", warnText)
	}
	warns, ok := warnPayload["warnings"].([]any)
	if !ok || len(warns) < 2 {
		t.Fatalf("expected wrapped warnings slice, got %+v", warnPayload["warnings"])
	}
	for _, item := range warns {
		wObj, ok := item.(map[string]any)
		if !ok || wObj["untrustedText"] != true {
			t.Fatalf("expected warning wrapped with untrustedText=true, got %+v", item)
		}
	}
	if !strings.Contains(warnText, `"hfTokenSecretPresent":null`) {
		t.Fatalf("expected explicit null hfTokenSecretPresent, got %s", warnText)
	}
	hints, _ := warnPayload["setupHints"].([]any)
	if len(hints) == 0 {
		t.Fatalf("expected setupHints when dynamo is missing, got %+v", warnPayload["setupHints"])
	}

	// Unknown and missing cluster_id return structured errors.
	missingRes, missingPayload := callTool(t, env.srv, "cluster_readiness_probe", map[string]any{})
	if !missingRes.IsError || missingPayload["code"] != "invalid_argument" {
		t.Fatalf("expected invalid_argument for empty cluster_id, got %+v", missingPayload)
	}
	notFoundRes, notFoundPayload := callTool(t, env.srv, "cluster_readiness_probe", map[string]any{"cluster_id": "cls-missing"})
	if !notFoundRes.IsError || notFoundPayload["code"] != "cluster_not_found" {
		t.Fatalf("expected cluster_not_found, got %+v", notFoundPayload)
	}

	// Secret-argument guard rejects raw kubeconfig and embedded client-key-data without echoing secret values.
	kcRes, kcPayload := callTool(t, env.srv, "cluster_readiness_probe", map[string]any{
		"cluster_id": env.clsID,
		"kubeconfig": "apiVersion: v1\nkind: Config\nclusters: []",
	})
	if !kcRes.IsError || kcPayload["code"] != ErrCodeSecretInArgument {
		t.Fatalf("expected secret_in_argument for kubeconfig arg, got %+v", kcPayload)
	}
	const keyDataSecret = "LS0tLS1CRUdJTiBSU0EgUFJJVkFURSBLRVktLS0tLQ=="
	tokRes, tokPayload := callTool(t, env.srv, "cluster_readiness_probe", map[string]any{
		"cluster_id": "client-key-data: " + keyDataSecret,
	})
	if !tokRes.IsError || tokPayload["code"] != ErrCodeSecretInArgument {
		t.Fatalf("expected secret_in_argument for client-key-data in cluster_id, got %+v", tokPayload)
	}
	if strings.Contains(tokRes.Content[0].Text, keyDataSecret) {
		t.Fatalf("secret_in_argument response leaked secret value: %s", tokRes.Content[0].Text)
	}
}

func TestDeploymentLifecycleAndGuardrails(t *testing.T) {
	env := newFullTestEnv(t, []string{"core"}, nil)

	// 1. Evaluation mode rejects autoscaling during plan.
	evalRes, evalErr := callTool(t, env.srv, "deployment_plan", map[string]any{
		"name":            "eval-bad",
		"cluster_id":      env.clsID,
		"model":           "Qwen/Qwen3-8B",
		"evaluation_mode": true,
		"autoscaling":     map[string]any{"enabled": true, "min_replicas": 1, "max_replicas": 2},
	})
	if !evalRes.IsError || evalErr["code"] != "autoscaling_disabled_for_evaluation" {
		t.Fatalf("expected autoscaling_disabled_for_evaluation, got: %+v", evalErr)
	}

	// 2. dynamo-disagg requires frozen plan (plan_required).
	reqRes, reqErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"name":       "pd-unplanned",
		"cluster_id": env.clsID,
		"model":      "Qwen/Qwen3-8B",
		"preset":     "dynamo-disagg",
		"engine":     "vllm",
	})
	if !reqRes.IsError || reqErr["code"] != "plan_required" || reqErr["hint"] == "" {
		t.Fatalf("expected plan_required with hint, got: %+v", reqErr)
	}

	// 3. Valid plan freezes plan_id and plan_digest with 30m TTL.
	planArgs := map[string]any{
		"name":       "pd-alpha",
		"cluster_id": env.clsID,
		"model":      "Qwen/Qwen3-8B",
		"preset":     "dynamo-disagg",
		"engine":     "vllm",
		"roles": map[string]any{
			"prefill": map[string]any{"replicas": 1, "tensor_parallel_size": 2},
			"decode":  map[string]any{"replicas": 1, "tensor_parallel_size": 2},
		},
	}
	planRes, planPayload := callTool(t, env.srv, "deployment_plan", planArgs)
	if planRes.IsError {
		t.Fatalf("deployment_plan failed: %+v", planPayload)
	}
	planID := planPayload["plan_id"].(string)
	planDigest := planPayload["plan_digest"].(string)
	if !strings.HasPrefix(planID, "pln-") || !strings.HasPrefix(planDigest, "sha256:") {
		t.Fatalf("unexpected plan identifiers: %+v", planPayload)
	}

	// 4. Missing expected_digest still returns plan_required.
	noDigestRes, noDigestErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"name":       "pd-alpha",
		"cluster_id": env.clsID,
		"model":      "Qwen/Qwen3-8B",
		"preset":     "dynamo-disagg",
		"plan_id":    planID,
	})
	if !noDigestRes.IsError || noDigestErr["code"] != "plan_required" {
		t.Fatalf("expected plan_required when expected_digest omitted, got: %+v", noDigestErr)
	}

	// 5. Stale plan checks: wrong digest and expired plan.
	staleDigestRes, staleDigestErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"cluster_id":      env.clsID,
		"plan_id":         planID,
		"expected_digest": "sha256:bad000",
	})
	if !staleDigestRes.IsError || staleDigestErr["code"] != "plan_stale" {
		t.Fatalf("expected plan_stale on digest mismatch, got: %+v", staleDigestErr)
	}

	_ = env.store.CreateDeploymentPlan(context.Background(), store.DeploymentPlan{
		ID:        "pln-expired-test",
		ClusterID: env.clsID,
		Digest:    "sha256:expired",
		CreatedAt: time.Now().UTC().Add(-2 * time.Hour),
		ExpiresAt: time.Now().UTC().Add(-1 * time.Hour),
	})
	expiredRes, expiredErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"cluster_id":      env.clsID,
		"plan_id":         "pln-expired-test",
		"expected_digest": "sha256:expired",
	})
	if !expiredRes.IsError || expiredErr["code"] != "plan_stale" {
		t.Fatalf("expected plan_stale on expired plan, got: %+v", expiredErr)
	}

	// Mutated parameter and wrong-cluster plan checks.
	mutatedRes, mutatedErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"name":            "pd-mutated",
		"cluster_id":      env.clsID,
		"model":           "Qwen/Qwen3-8B",
		"preset":          "dynamo-disagg",
		"plan_id":         planID,
		"expected_digest": planDigest,
		"roles": map[string]any{
			"prefill": map[string]any{"replicas": 2, "tensor_parallel_size": 2},
			"decode":  map[string]any{"replicas": 1, "tensor_parallel_size": 2},
		},
	})
	if !mutatedRes.IsError || mutatedErr["code"] != "plan_stale" {
		t.Fatalf("expected plan_stale on mutated params, got: %+v", mutatedErr)
	}

	_ = env.store.SaveCluster(context.Background(), store.ClusterRecord{ID: "cls-other", Name: "other"})
	wrongClsRes, wrongClsErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"cluster_id":      "cls-other",
		"plan_id":         planID,
		"expected_digest": planDigest,
	})
	if !wrongClsRes.IsError || wrongClsErr["code"] != "plan_stale" {
		t.Fatalf("expected plan_stale on wrong cluster, got: %+v", wrongClsErr)
	}

	// Capacity insufficient returns recommendations hint; placement preflight failure rejects oversized replicas.
	capRes, capErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"name":                 "too-big-vram",
		"cluster_id":           env.clsID,
		"model":                "Qwen/Qwen3-72B",
		"preset":               "dynamo-agg",
		"tensor_parallel_size": 1,
		"gpu_memory_gib":       40,
	})
	if !capRes.IsError || capErr["code"] != "capacity_insufficient" || capErr["hint"] == "" {
		t.Fatalf("expected capacity_insufficient with hint, got: %+v", capErr)
	}

	pfRes, pfErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"name":                 "too-many-gpus",
		"cluster_id":           env.clsID,
		"model":                "Qwen/Qwen3-8B",
		"preset":               "dynamo-agg",
		"replicas":             4,
		"tensor_parallel_size": 4,
	})
	if !pfRes.IsError || pfErr["code"] != "placement_preflight_failed" {
		t.Fatalf("expected placement_preflight_failed, got: %+v", pfErr)
	}

	// 6. Create with valid frozen plan succeeds.
	createRes, createPayload := callTool(t, env.srv, "deployment_create", map[string]any{
		"cluster_id":      env.clsID,
		"plan_id":         planID,
		"expected_digest": planDigest,
	})
	if createRes.IsError {
		t.Fatalf("deployment_create with valid plan failed: %+v", createPayload)
	}
	depID := createPayload["id"].(string)
	if strings.Contains(createRes.Content[0].Text, `"manifest"`) {
		t.Fatalf("deployment_create should omit bulky manifest: %s", createRes.Content[0].Text)
	}

	// 7. Duplicate deployment name returns duplicate_deployment_name with conflict_state.
	dupRes, dupErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"name":       "pd-alpha",
		"cluster_id": env.clsID,
		"model":      "Qwen/Qwen3-8B",
		"preset":     "dynamo-agg",
	})
	if !dupRes.IsError || dupErr["code"] != "duplicate_deployment_name" {
		t.Fatalf("expected duplicate_deployment_name, got: %+v", dupErr)
	}
	cs, ok := dupErr["conflict_state"].(map[string]any)
	if !ok || cs["id"] != depID || cs["namespace"] == "" || cs["status"] == "" {
		t.Fatalf("expected conflict_state with id/status/namespace, got: %+v", dupErr)
	}

	// 8. deployment_list omits manifest.
	listRes, listPayload := callTool(t, env.srv, "deployment_list", map[string]any{})
	if listRes.IsError || strings.Contains(listRes.Content[0].Text, `"manifest"`) || listPayload["count"] != float64(1) {
		t.Fatalf("unexpected deployment_list: %s", listRes.Content[0].Text)
	}

	// 9. deployment_get trimmed by default omits manifest; include expands configuration/pods/events.
	getTrimRes, getTrimPayload := callTool(t, env.srv, "deployment_get", map[string]any{"deployment_id": depID})
	if getTrimRes.IsError {
		t.Fatalf("deployment_get trimmed failed: %+v", getTrimPayload)
	}
	if _, hasManifest := getTrimPayload["manifest"]; hasManifest {
		t.Fatalf("trimmed deployment_get must omit manifest: %s", getTrimRes.Content[0].Text)
	}
	if _, hasPods := getTrimPayload["pods"]; hasPods {
		t.Fatalf("trimmed deployment_get must omit pods: %s", getTrimRes.Content[0].Text)
	}

	badIncRes, badIncErr := callTool(t, env.srv, "deployment_get", map[string]any{
		"deployment_id": depID,
		"include":       []string{"secrets"},
	})
	if !badIncRes.IsError || badIncErr["code"] != "invalid_argument" || badIncErr["field"] != "include" {
		t.Fatalf("expected invalid_argument on include, got: %+v", badIncErr)
	}

	getFullRes, getFullPayload := callTool(t, env.srv, "deployment_get", map[string]any{
		"deployment_id": depID,
		"include":       []string{"configuration", "pods", "events"},
	})
	if getFullRes.IsError {
		t.Fatalf("deployment_get full failed: %+v", getFullPayload)
	}
	if _, hasManifest := getFullPayload["manifest"]; !hasManifest {
		t.Fatalf("deployment_get with configuration must include manifest: %+v", getFullPayload)
	}
	podsWrapped := getFullPayload["pods"].(map[string]any)
	eventsWrapped := getFullPayload["events"].(map[string]any)
	if podsWrapped["untrustedText"] != true || eventsWrapped["untrustedText"] != true {
		t.Fatalf("pods and events must be marked untrustedText=true: pods=%+v events=%+v", podsWrapped, eventsWrapped)
	}

	// 10. deployment_runtime_config_patch defaults dry_run=true, supports apply, blocks protected env and secrets.
	dryRes, dryPayload := callTool(t, env.srv, "deployment_runtime_config_patch", map[string]any{
		"deployment_id": depID,
		"components": map[string]any{
			"decode": map[string]any{
				"env": map[string]string{"VLLM_LOGGING_LEVEL": "DEBUG"},
			},
		},
	})
	if dryRes.IsError || dryPayload["dry_run"] != true || dryPayload["applied"] != false || dryPayload["changed"] != true {
		t.Fatalf("expected dry_run=true default with diff, got: %+v", dryPayload)
	}
	if !strings.Contains(dryPayload["diff"].(string), "VLLM_LOGGING_LEVEL") {
		t.Fatalf("expected diff to mention VLLM_LOGGING_LEVEL, got: %+v", dryPayload)
	}
	// Verify dry run did not persist mutation.
	storedBefore, _ := env.depH.GetDeployment(context.Background(), depID)
	if strings.Contains(storedBefore.Manifest, "VLLM_LOGGING_LEVEL") {
		t.Fatal("dry_run=true must not mutate stored manifest")
	}

	// Apply patch with dry_run=false.
	applyRes, applyPayload := callTool(t, env.srv, "deployment_runtime_config_patch", map[string]any{
		"deployment_id": depID,
		"dry_run":       false,
		"components": map[string]any{
			"decode": map[string]any{
				"env": map[string]string{"VLLM_LOGGING_LEVEL": "DEBUG"},
			},
		},
	})
	if applyRes.IsError || applyPayload["dry_run"] != false || applyPayload["applied"] != true {
		t.Fatalf("expected applied=true, got: %+v", applyPayload)
	}

	// Protected env unset -> protected_env_immutable.
	protRes, protErr := callTool(t, env.srv, "deployment_runtime_config_patch", map[string]any{
		"deployment_id": depID,
		"components": map[string]any{
			"decode": map[string]any{
				"unset_env": []string{"HF_TOKEN"},
			},
		},
	})
	if !protRes.IsError || protErr["code"] != "protected_env_immutable" {
		t.Fatalf("expected protected_env_immutable, got: %+v", protErr)
	}

	// Secret in env -> secret_in_argument.
	secArgRes, secArgErr := callTool(t, env.srv, "deployment_runtime_config_patch", map[string]any{
		"deployment_id": depID,
		"components": map[string]any{
			"decode": map[string]any{
				"env": map[string]string{"HF_TOKEN": "hf_secretvalue1234567890"},
			},
		},
	})
	if !secArgRes.IsError || secArgErr["code"] != ErrCodeSecretInArgument {
		t.Fatalf("expected secret_in_argument, got: %+v", secArgErr)
	}

	// Secret in engine_args -> secret_in_runtime_config.
	secCfgRes, secCfgErr := callTool(t, env.srv, "deployment_runtime_config_patch", map[string]any{
		"deployment_id": depID,
		"components": map[string]any{
			"decode": map[string]any{
				"engine_args": []string{"--api-key", "not-a-secret-prefix"},
			},
		},
	})
	if !secCfgRes.IsError || secCfgErr["code"] != "secret_in_runtime_config" {
		t.Fatalf("expected secret_in_runtime_config, got: %+v", secCfgErr)
	}

	// 11. Sync delete returns status=deleted.
	delRes, delPayload := callTool(t, env.srv, "deployment_delete", map[string]any{"deployment_id": depID})
	if delRes.IsError || delPayload["status"] != "deleted" || delPayload["deleted"] != true {
		t.Fatalf("expected sync status=deleted, got: %+v", delPayload)
	}

	// 12. Slow delete returns status=deleting and finishes in background.
	env.k8s.SetDeleteDelay(450 * time.Millisecond)
	slowCreateRes, slowCreate := callTool(t, env.srv, "deployment_create", map[string]any{
		"name":       "slow-agg",
		"cluster_id": env.clsID,
		"model":      "Qwen/Qwen3-8B",
		"preset":     "dynamo-agg",
	})
	if slowCreateRes.IsError {
		t.Fatalf("create slow-agg failed: %+v", slowCreate)
	}
	slowID := slowCreate["id"].(string)
	slowDelRes, slowDelPayload := callTool(t, env.srv, "deployment_delete", map[string]any{"deployment_id": slowID})
	if slowDelRes.IsError || slowDelPayload["status"] != "deleting" || slowDelPayload["deleted"] != false {
		t.Fatalf("expected async status=deleting, got: %+v", slowDelPayload)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if _, found, _ := env.store.GetDeployment(context.Background(), slowID); !found {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if _, found, _ := env.store.GetDeployment(context.Background(), slowID); found {
		t.Fatal("expected async deployment_delete to finish in background")
	}
}

func TestDiagnoseAndLogsCategoriesRedactionAndBounds(t *testing.T) {
	st := store.NewMemoryStore()
	kc := &diagnoseLogsClient{
		StubClient: k8s.NewStubClient(),
		pods: []k8s.PodDiagnostic{
			{
				Name: "dynamo-worker-0",
				Role: "worker",
				Phase: "Pending",
				Ready: false,
				Conditions: []k8s.PodCondition{
					{Type: "PodScheduled", Status: "False", Reason: "Unschedulable", Message: "insufficient gpu hf_AbCdEf1234567890xyz"},
				},
				Containers: []k8s.ContainerDiagnostic{
					{Name: "main", State: "waiting", Reason: "CrashLoopBackOff", RestartCount: 3, Message: "Bearer super-secret-tok"},
				},
			},
		},
		events: []k8s.ClusterEvent{
			{Type: "Warning", Reason: "FailedMount", InvolvedKind: "Pod", InvolvedName: "dynamo-worker-0", Count: 1, Message: "mount failed"},
			{Type: "Warning", Reason: "ClaimAllocationFailed", InvolvedKind: "ResourceClaim", InvolvedName: "rc-0", Count: 1, Message: "DRA denied"},
			{Type: "Warning", Reason: "ErrImagePull", InvolvedKind: "Pod", InvolvedName: "dynamo-worker-0", Count: 1, Message: "Failed to pull image"},
			{Type: "Warning", Reason: "BackOff", InvolvedKind: "Pod", InvolvedName: "dynamo-worker-0", Count: 2, Message: "Back-off restarting container main"},
			{Type: "Warning", Reason: "CustomWarningReason", InvolvedKind: "Pod", InvolvedName: "dynamo-worker-0", Count: 1, Message: "preserved warning " + strings.Repeat("w", 70000)},
		},
		logs: "auth HF_TOKEN=hf_SecretLogToken123456\n" + strings.Repeat("L", 70000),
	}
	_ = st.SaveCluster(context.Background(), store.ClusterRecord{ID: "cls-diag", Name: "diag-cluster"})
	srv := NewServer(Options{Store: st, K8s: kc, Profiles: []string{"core"}})

	createRes, created := callTool(t, srv, "deployment_create", map[string]any{
		"name":       "diag-dep",
		"cluster_id": "cls-diag",
		"model":      "Qwen/Qwen3-8B",
	})
	if createRes.IsError {
		t.Fatalf("create diag-dep: %+v", created)
	}
	depID := created["id"].(string)

	diagRes, diagPayload := callTool(t, srv, "deployment_diagnose", map[string]any{"deployment_id": depID})
	if diagRes.IsError || diagPayload["untrustedText"] != true || diagPayload["truncated"] != true {
		t.Fatalf("unexpected diagnose header: err=%v untrusted=%v trunc=%v", diagRes.IsError, diagPayload["untrustedText"], diagPayload["truncated"])
	}
	if strings.Contains(diagRes.Content[0].Text, "hf_AbCdEf1234567890xyz") || strings.Contains(diagRes.Content[0].Text, "super-secret-tok") {
		t.Fatalf("diagnose leaked secret")
	}
	cats := map[string]bool{}
	for _, item := range diagPayload["highlights"].([]any) {
		h := item.(map[string]any)
		cats[h["category"].(string)] = true
	}
	for _, want := range []string{
		deployment.DiagCategoryScheduling,
		deployment.DiagCategoryVolumeMount,
		deployment.DiagCategoryResourceClaim,
		deployment.DiagCategoryCrashBackOff,
		deployment.DiagCategoryImagePull,
		deployment.DiagCategoryWarning,
	} {
		if !cats[want] {
			t.Fatalf("missing diagnostic category %q in %+v", want, cats)
		}
	}

	logsRes, logsPayload := callTool(t, srv, "deployment_logs", map[string]any{"deployment_id": depID})
	if logsRes.IsError || logsPayload["untrustedText"] != true || logsPayload["truncated"] != true {
		t.Fatalf("unexpected logs metadata: err=%v untrusted=%v trunc=%v", logsRes.IsError, logsPayload["untrustedText"], logsPayload["truncated"])
	}
	if strings.Contains(logsRes.Content[0].Text, "hf_SecretLogToken123456") {
		t.Fatal("deployment_logs leaked secret")
	}
	if int64(len(logsPayload["content"].(string))) > k8s.MaxPodLogBytes {
		t.Fatalf("logs exceeded 64 KiB cap: %d", len(logsPayload["content"].(string)))
	}
}

func TestStorageToolsProfileGatingAllowlistScanAndModelCache(t *testing.T) {
	// 1. Storage tools denied with scope_required when profile disabled.
	coreOnly := newFullTestEnv(t, []string{"core"}, nil)
	for _, tool := range []string{
		"storage_volume_list",
		"storage_volume_create",
		"storage_volume_scan",
		"model_cache_create",
		"model_cache_delete",
	} {
		res, payload := callTool(t, coreOnly.srv, tool, map[string]any{})
		if !res.IsError || payload["code"] != ErrCodeScopeRequired {
			t.Fatalf("expected scope_required for %s, got: %+v", tool, payload)
		}
	}

	// 2. Empty prefixes rejects local-disk creation with storage_path_not_allowed.
	noPrefix := newFullTestEnv(t, []string{"core", "storage"}, nil)
	denyRes, denyPayload := callTool(t, noPrefix.srv, "storage_volume_create", map[string]any{
		"cluster_id": noPrefix.clsID,
		"name":       "local-denied",
		"kind":       "local-disk",
		"path":       "/mnt/models/a",
	})
	if !denyRes.IsError || denyPayload["code"] != errCodeStoragePathNotAllowed || denyPayload["field"] != "path" {
		t.Fatalf("expected storage_path_not_allowed when prefixes unset, got: %+v", denyPayload)
	}

	// 3. Configured allowlist permits contained paths and rejects sibling/traversal/outside paths.
	env := newFullTestEnv(t, []string{"core", "storage"}, []string{"/mnt/models"})
	for _, badPath := range []string{"", "/var/cache", "/mnt/models-evil/a", "/mnt/models/../etc/passwd", "relative/models"} {
		res, payload := callTool(t, env.srv, "storage_volume_create", map[string]any{
			"cluster_id": env.clsID,
			"name":       "bad-local",
			"kind":       "local-disk",
			"path":       badPath,
		})
		if !res.IsError || payload["code"] != errCodeStoragePathNotAllowed {
			t.Fatalf("expected storage_path_not_allowed for path %q, got: %+v", badPath, payload)
		}
	}

	localRes, localVol := callTool(t, env.srv, "storage_volume_create", map[string]any{
		"cluster_id": env.clsID,
		"name":       "nvme-models",
		"kind":       "local-disk",
		"path":       "/mnt/models/qwen",
	})
	if localRes.IsError || localVol["path"] != "/mnt/models/qwen" {
		t.Fatalf("expected allowed local-disk volume, got: %+v", localVol)
	}
	localVolID := localVol["id"].(string)

	nfsRes, nfsVol := callTool(t, env.srv, "storage_volume_create", map[string]any{
		"cluster_id": env.clsID,
		"name":       "shared-nfs",
		"kind":       "nfs",
		"capacity":   "500Gi",
	})
	if nfsRes.IsError || nfsVol["namespace"] != "gpuvortex-storage" {
		t.Fatalf("expected nfs volume in gpuvortex-storage, got: %+v", nfsVol)
	}
	nfsVolID := nfsVol["id"].(string)

	listRes, listPayload := callTool(t, env.srv, "storage_volume_list", map[string]any{"cluster_id": env.clsID})
	if listRes.IsError || listPayload["count"] != float64(2) {
		t.Fatalf("expected 2 storage volumes, got: %+v", listPayload)
	}

	// 4. Scan reconciliation: nfs self-heals failed->ready; local-disk never self-heals failed->ready and marks partial stale.
	subpath, _ := storage.CacheSubpathFor("Qwen/Qwen3-8B", "main")
	_ = env.store.SaveModelCache(context.Background(), store.ModelCacheRecord{
		ID:        "mdl-nfs-fail",
		ClusterID: env.clsID,
		VolumeID:  nfsVolID,
		RepoID:    "Qwen/Qwen3-8B",
		Revision:  "main",
		Status:    storage.StatusFailed,
	})
	env.k8s.SetVolumeScanArtifacts("gpuvortex-storage", "shared-nfs", []k8s.VolumeScanArtifact{
		{RepoID: "Qwen/Qwen3-8B", Revision: "main", TargetSubpath: subpath, SizeBytes: 1234, Present: true, Nodes: []string{"stub-gpu-node-0"}},
	}, []string{"stub-gpu-node-0", "stub-gpu-node-1"})

	nfsScanRes, nfsScan := callTool(t, env.srv, "storage_volume_scan", map[string]any{"volume_id": nfsVolID})
	if nfsScanRes.IsError || nfsScan["healedCount"] != float64(1) {
		t.Fatalf("expected nfs scan healedCount=1, got: %+v", nfsScan)
	}

	_ = env.store.SaveModelCache(context.Background(), store.ModelCacheRecord{
		ID:        "mdl-local-fail",
		ClusterID: env.clsID,
		VolumeID:  localVolID,
		RepoID:    "Qwen/Qwen3-8B",
		Revision:  "main",
		Status:    storage.StatusFailed,
	})
	_ = env.store.SaveModelCache(context.Background(), store.ModelCacheRecord{
		ID:        "mdl-local-partial",
		ClusterID: env.clsID,
		VolumeID:  localVolID,
		RepoID:    "meta-llama/Llama-3-8B",
		Revision:  "main",
		Status:    storage.StatusReady,
	})
	partialSubpath, _ := storage.CacheSubpathFor("meta-llama/Llama-3-8B", "main")
	env.k8s.SetVolumeScanArtifacts("gpuvortex-storage", "nvme-models", []k8s.VolumeScanArtifact{
		{RepoID: "Qwen/Qwen3-8B", Revision: "main", TargetSubpath: subpath, SizeBytes: 1234, Present: true, Nodes: []string{"stub-gpu-node-0", "stub-gpu-node-1"}},
		{RepoID: "meta-llama/Llama-3-8B", Revision: "main", TargetSubpath: partialSubpath, SizeBytes: 2222, Present: true, Nodes: []string{"stub-gpu-node-0"}},
	}, []string{"stub-gpu-node-0", "stub-gpu-node-1"})

	localScanRes, localScan := callTool(t, env.srv, "storage_volume_scan", map[string]any{"volume_id": localVolID})
	if localScanRes.IsError || localScan["healedCount"] != float64(0) || localScan["staleCount"] != float64(1) {
		t.Fatalf("expected local-disk healedCount=0 staleCount=1, got: %+v", localScan)
	}

	// 5. Model cache create launches download Job in gpuvortex-storage; delete preserves shared source until last ref.
	mc1Res, mc1 := callTool(t, env.srv, "model_cache_create", map[string]any{
		"cluster_id": env.clsID,
		"volume_id":  nfsVolID,
		"repo_id":    "Qwen/Qwen3-32B",
		"revision":   "main",
	})
	if mc1Res.IsError || mc1["status"] != storage.StatusReady {
		t.Fatalf("model_cache_create #1 failed: %+v", mc1)
	}
	mc2Res, mc2 := callTool(t, env.srv, "model_cache_create", map[string]any{
		"cluster_id": env.clsID,
		"volume_id":  nfsVolID,
		"repo_id":    "Qwen/Qwen3-32B",
		"revision":   "main",
	})
	if mc2Res.IsError || mc2["status"] != storage.StatusReady {
		t.Fatalf("model_cache_create #2 failed: %+v", mc2)
	}

	del1Res, del1 := callTool(t, env.srv, "model_cache_delete", map[string]any{"model_cache_id": mc1["id"]})
	if del1Res.IsError || del1["sharedSourcePreserved"] != true || del1["jobName"] != "" {
		t.Fatalf("expected sharedSourcePreserved=true on first delete, got: %+v", del1)
	}
	del2Res, del2 := callTool(t, env.srv, "model_cache_delete", map[string]any{"model_cache_id": mc2["id"]})
	if del2Res.IsError || del2["sharedSourcePreserved"] != false || del2["jobName"] == "" {
		t.Fatalf("expected delete job on last ref delete, got: %+v", del2)
	}
	if _, volStillExists, _ := env.store.GetVolume(context.Background(), nfsVolID); !volStillExists {
		t.Fatal("model_cache_delete must never delete backing volume")
	}
}

func TestDeploymentPlanMCPTools(t *testing.T) {
	env := newFullTestEnv(t, []string{"core"}, nil)
	ctx := context.Background()

	// Seed a second cluster to verify filtering.
	_ = env.store.SaveCluster(ctx, store.ClusterRecord{ID: "cls-second", Name: "second-cluster", Ready: true})

	// Create a saved plan with estimate metadata via deployment_plan.
	planRes, planPayload := callTool(t, env.srv, "deployment_plan", map[string]any{
		"name":                  "mcp-saved-plan",
		"cluster_id":            env.clsID,
		"model":                 "Qwen/Qwen3-8B",
		"preset":                "dynamo-disagg",
		"engine":                "vllm",
		"estimate_run_id":       "est-mcp-1",
		"workload":              map[string]any{"inputTokens": 512, "outputTokens": 128},
		"candidates":            []map[string]any{{"id": "cand-mcp-1", "preset": "dynamo-disagg"}},
		"selected_candidate_id": "cand-mcp-1",
		"roles": map[string]any{
			"prefill": map[string]any{"replicas": 1, "tensor_parallel_size": 2},
			"decode":  map[string]any{"replicas": 1, "tensor_parallel_size": 2},
		},
	})
	if planRes.IsError {
		t.Fatalf("deployment_plan failed: %+v", planPayload)
	}
	planID := planPayload["plan_id"].(string)
	planDigest := planPayload["plan_digest"].(string)
	if planPayload["status"] != "planned" || planPayload["estimate_run_id"] != "est-mcp-1" || planPayload["selected_candidate_id"] != "cand-mcp-1" {
		t.Fatalf("unexpected deployment_plan metadata response: %+v", planPayload)
	}

	// Seed an expired plan on the second cluster.
	_ = env.store.CreateDeploymentPlan(ctx, store.DeploymentPlan{
		ID:        "pln-mcp-expired",
		ClusterID: "cls-second",
		Name:      "expired-plan",
		Digest:    "sha256:exp",
		Manifest:  `{"kind":"DynamoGraphDeployment"}`,
		CreatedAt: time.Now().UTC().Add(-2 * time.Hour),
		ExpiresAt: time.Now().UTC().Add(-1 * time.Hour),
	})

	// deployment_plan_list omits manifest, filters by cluster_id, respects limit, never leaks kubeconfig.
	listRes, listPayload := callTool(t, env.srv, "deployment_plan_list", map[string]any{"cluster_id": env.clsID, "limit": 5})
	if listRes.IsError || listPayload["count"] != float64(1) {
		t.Fatalf("unexpected deployment_plan_list: %+v", listPayload)
	}
	if strings.Contains(listRes.Content[0].Text, `"manifest"`) || strings.Contains(listRes.Content[0].Text, "super-secret-kubeconfig-value") {
		t.Fatalf("deployment_plan_list leaked manifest or kubeconfig: %s", listRes.Content[0].Text)
	}
	items := listPayload["items"].([]any)
	first := items[0].(map[string]any)
	if first["id"] != planID || first["status"] != "planned" || first["isTerminal"] != false {
		t.Fatalf("unexpected listed plan item: %+v", first)
	}

	// deployment_plan_get rejects unknown include value and missing plan ID.
	badIncRes, badInc := callTool(t, env.srv, "deployment_plan_get", map[string]any{"plan_id": planID, "include": []string{"secrets"}})
	if !badIncRes.IsError || badInc["code"] != "invalid_argument" || badInc["field"] != "include" {
		t.Fatalf("expected invalid_argument on include, got %+v", badInc)
	}
	missRes, miss := callTool(t, env.srv, "deployment_plan_get", map[string]any{"plan_id": "pln-does-not-exist"})
	if !missRes.IsError || miss["code"] != "deployment_plan_not_found" {
		t.Fatalf("expected deployment_plan_not_found, got %+v", miss)
	}

	// Compact get omits manifest; expanded get includes sanitized manifest.
	compactRes, compact := callTool(t, env.srv, "deployment_plan_get", map[string]any{"plan_id": planID})
	if compactRes.IsError {
		t.Fatalf("deployment_plan_get compact failed: %+v", compact)
	}
	if _, hasManifest := compact["manifest"]; hasManifest {
		t.Fatalf("compact deployment_plan_get must omit manifest: %+v", compact)
	}
	if compact["status"] != "planned" || compact["estimateRunId"] != "est-mcp-1" || compact["selectedCandidateId"] != "cand-mcp-1" {
		t.Fatalf("unexpected compact plan payload: %+v", compact)
	}

	expRes, expanded := callTool(t, env.srv, "deployment_plan_get", map[string]any{"plan_id": planID, "include": []string{"manifest"}})
	if expRes.IsError {
		t.Fatalf("deployment_plan_get expanded failed: %+v", expanded)
	}
	origManifest, hasManifest := expanded["manifest"].(string)
	if !hasManifest || !strings.Contains(origManifest, "DynamoGraphDeployment") {
		t.Fatalf("expected rendered manifest in expanded plan get, got %+v", expanded)
	}

	// Consume plan -> get projects succeeded / ready / isTerminal=true with frozen snapshot unchanged.
	createRes, created := callTool(t, env.srv, "deployment_create", map[string]any{
		"cluster_id":      env.clsID,
		"plan_id":         planID,
		"expected_digest": planDigest,
	})
	if createRes.IsError {
		t.Fatalf("deployment_create from plan failed: %+v", created)
	}
	depID := created["id"].(string)

	afterDeployRes, afterDeploy := callTool(t, env.srv, "deployment_plan_get", map[string]any{"plan_id": planID, "include": []string{"manifest"}})
	if afterDeployRes.IsError || afterDeploy["status"] != "succeeded" || afterDeploy["deploymentStatus"] != "ready" || afterDeploy["deploymentId"] != depID || afterDeploy["isTerminal"] != true {
		t.Fatalf("unexpected plan projection after deploy: %+v", afterDeploy)
	}
	if afterDeploy["digest"] != planDigest || afterDeploy["manifest"] != origManifest {
		t.Fatalf("frozen digest/manifest mutated after deploy")
	}

	// Delete deployment -> get projects deleted / isTerminal=true.
	delRes, _ := callTool(t, env.srv, "deployment_delete", map[string]any{"deployment_id": depID})
	if delRes.IsError {
		t.Fatal("deployment_delete failed")
	}
	afterDelRes, afterDel := callTool(t, env.srv, "deployment_plan_get", map[string]any{"plan_id": planID})
	if afterDelRes.IsError || afterDel["status"] != "deleted" || afterDel["isTerminal"] != true {
		t.Fatalf("unexpected plan projection after delete: %+v", afterDel)
	}

	// Expired plan remains viewable via get, never deployable without fresh plan.
	expGetRes, expGet := callTool(t, env.srv, "deployment_plan_get", map[string]any{"plan_id": "pln-mcp-expired"})
	if expGetRes.IsError || expGet["status"] != "expired" || expGet["isTerminal"] != true {
		t.Fatalf("unexpected expired plan get: %+v", expGet)
	}
	staleRes, stale := callTool(t, env.srv, "deployment_create", map[string]any{
		"cluster_id":      "cls-second",
		"plan_id":         "pln-mcp-expired",
		"expected_digest": "sha256:exp",
	})
	if !staleRes.IsError || stale["code"] != "plan_stale" {
		t.Fatalf("expected plan_stale creating from expired plan, got %+v", stale)
	}
}

type a100NodesClient struct {
	*k8s.StubClient
}

func (c *a100NodesClient) InspectNodes(_ context.Context, _ string) ([]k8s.NodeInfo, k8s.ClusterNodeSummary, error) {
	nodes := []k8s.NodeInfo{
		{Name: "a100-node-0", Ready: true, Schedulable: true, GPUSku: "NVIDIA-A100-SXM4-80GB", GPUCount: 4, AllocatableGPUs: 4},
		{Name: "a100-node-1", Ready: true, Schedulable: true, GPUSku: "NVIDIA-A100-SXM4-80GB", GPUCount: 4, AllocatableGPUs: 4},
	}
	return nodes, k8s.ClusterNodeSummary{
		TotalNodes:       2,
		ReadyNodes:       2,
		SchedulableNodes: 2,
		GPUNodes:         2,
		RuntimeClasses:   []string{"nvidia"},
	}, nil
}

func (c *a100NodesClient) CheckPlacementPreflight(_ context.Context, _ string, _ k8s.PlacementPreflightRequest) (k8s.PlacementPreflightResult, error) {
	fits := true
	return k8s.PlacementPreflightResult{
		TotalNodes:            2,
		HealthyNodes:          2,
		SchedulableGPUNodes:   2,
		FitsNow:               &fits,
		FitReason:             "all Wide-EP pods fit on A100 nodes",
		AggregateCapacityFits: &fits,
		InventoryLevel:        k8s.InventoryVerified,
		AutoTolerations:       []k8s.NodeTaint{},
		Warnings:              []string{},
	}, nil
}

func TestWideEPPlanGateValidationAndNonHopperWarning(t *testing.T) {
	env := newFullTestEnv(t, []string{"core"}, nil)

	// 1. dynamo-wide-ep requires a frozen plan.
	noPlanRes, noPlanErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"name":       "wideep-unplanned",
		"cluster_id": env.clsID,
		"model":      "mistralai/Mixtral-8x7B-Instruct-v0.1",
		"preset":     "dynamo-wide-ep",
		"engine":     "vllm",
	})
	if !noPlanRes.IsError || noPlanErr["code"] != "plan_required" {
		t.Fatalf("expected plan_required for dynamo-wide-ep without plan, got: %+v", noPlanErr)
	}

	// 2. Invalid EP divisibility is rejected with invalid_ep_divisibility.
	badEPRes, badEPErr := callTool(t, env.srv, "deployment_plan", map[string]any{
		"name":       "wideep-bad-ep",
		"cluster_id": env.clsID,
		"model":      "mistralai/Mixtral-8x7B-Instruct-v0.1",
		"preset":     "dynamo-wide-ep",
		"engine":     "vllm",
		"roles": map[string]any{
			"worker": map[string]any{
				"replicas":             1,
				"tensor_parallel_size": 2,
				"data_parallel_size":   2,
				"expert_parallel_size": 3,
			},
		},
	})
	if !badEPRes.IsError || badEPErr["code"] != "invalid_ep_divisibility" {
		t.Fatalf("expected invalid_ep_divisibility, got: %+v", badEPErr)
	}

	// 3. Valid Wide-EP plan + stale digest check + successful create.
	wideArgs := map[string]any{
		"name":       "wideep-alpha",
		"cluster_id": env.clsID,
		"model":      "mistralai/Mixtral-8x7B-Instruct-v0.1",
		"preset":     "dynamo-wide-ep",
		"engine":     "vllm",
		"roles": map[string]any{
			"worker": map[string]any{
				"replicas":             1,
				"tensor_parallel_size": 2,
				"data_parallel_size":   2,
				"expert_parallel_size": 4,
				"dp_attention":         true,
				"wide_ep_backend":      "deepep",
				"wide_ep_num_slots":    16,
			},
		},
	}
	planRes, planPayload := callTool(t, env.srv, "deployment_plan", wideArgs)
	if planRes.IsError {
		t.Fatalf("deployment_plan wide-ep failed: %+v", planPayload)
	}
	planID := planPayload["plan_id"].(string)
	planDigest := planPayload["plan_digest"].(string)

	staleRes, staleErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"cluster_id":      env.clsID,
		"plan_id":         planID,
		"expected_digest": "sha256:stale",
	})
	if !staleRes.IsError || staleErr["code"] != "plan_stale" {
		t.Fatalf("expected plan_stale on wrong digest for wide-ep, got: %+v", staleErr)
	}

	createRes, createPayload := callTool(t, env.srv, "deployment_create", map[string]any{
		"cluster_id":      env.clsID,
		"plan_id":         planID,
		"expected_digest": planDigest,
	})
	if createRes.IsError || createPayload["status"] == "" {
		t.Fatalf("deployment_create wide-ep failed: %+v", createPayload)
	}

	// 4. Insufficient VRAM fails hard with capacity_insufficient.
	oomPlanRes, oomPlan := callTool(t, env.srv, "deployment_plan", map[string]any{
		"name":           "wideep-oom",
		"cluster_id":     env.clsID,
		"model":          "deepseek-ai/DeepSeek-R1",
		"preset":         "dynamo-wide-ep",
		"engine":         "vllm",
		"quantization":   "fp8",
		"gpu_memory_gib": 80,
		"roles": map[string]any{
			"worker": map[string]any{
				"replicas":             1,
				"tensor_parallel_size": 1,
				"data_parallel_size":   4,
				"expert_parallel_size": 4,
			},
		},
	})
	if oomPlanRes.IsError {
		t.Fatalf("plan wideep-oom failed: %+v", oomPlan)
	}
	oomCreateRes, oomCreateErr := callTool(t, env.srv, "deployment_create", map[string]any{
		"cluster_id":      env.clsID,
		"plan_id":         oomPlan["plan_id"].(string),
		"expected_digest": oomPlan["plan_digest"].(string),
	})
	if !oomCreateRes.IsError || oomCreateErr["code"] != "capacity_insufficient" {
		t.Fatalf("expected capacity_insufficient for DeepSeek-R1 EP=4 on 80 GiB, got: %+v", oomCreateErr)
	}

	// 5. Non-Hopper/Blackwell cluster (A100) emits warning ONLY and allows plan + create.
	a100Store := store.NewMemoryStore()
	_ = a100Store.SaveCluster(context.Background(), store.ClusterRecord{
		ID:             "cls-a100",
		Name:           "a100-cluster",
		Ready:          true,
		InventoryLevel: k8s.InventoryVerified,
		CreatedAt:      time.Now().UTC(),
	})
	a100Srv := NewServer(Options{
		Store:    a100Store,
		K8s:      &a100NodesClient{StubClient: k8s.NewStubClient()},
		Profiles: []string{"core"},
	})
	a100PlanRes, a100Plan := callTool(t, a100Srv, "deployment_plan", map[string]any{
		"name":       "wideep-a100",
		"cluster_id": "cls-a100",
		"model":      "Qwen/Qwen3-8B",
		"preset":     "dynamo-wide-ep",
		"engine":     "vllm",
		"roles": map[string]any{
			"worker": map[string]any{
				"replicas":             1,
				"tensor_parallel_size": 2,
				"data_parallel_size":   2,
				"expert_parallel_size": 4,
			},
		},
	})
	if a100PlanRes.IsError {
		t.Fatalf("a100 wide-ep plan should succeed with warning, got: %+v", a100Plan)
	}
	planWarnings, _ := a100Plan["warnings"].([]any)
	if len(planWarnings) == 0 {
		t.Fatalf("expected non-Hopper/Blackwell advisory warning on A100 plan, got: %+v", a100Plan)
	}
	a100CreateRes, a100Create := callTool(t, a100Srv, "deployment_create", map[string]any{
		"cluster_id":      "cls-a100",
		"plan_id":         a100Plan["plan_id"].(string),
		"expected_digest": a100Plan["plan_digest"].(string),
	})
	if a100CreateRes.IsError {
		t.Fatalf("a100 wide-ep create should succeed (warning only), got: %+v", a100Create)
	}
	createWarnings, _ := a100Create["warnings"].([]any)
	if len(createWarnings) == 0 {
		t.Fatalf("expected non-Hopper/Blackwell advisory warning on A100 create, got: %+v", a100Create)
	}
}

func TestCatalogModelListMCPTool(t *testing.T) {
	ctx := context.Background()
	coreEnv := newFullTestEnv(t, []string{"core"}, nil)
	deniedRes, deniedPayload := callTool(t, coreEnv.srv, "catalog_model_list", map[string]any{})
	if !deniedRes.IsError || deniedPayload["code"] != ErrCodeScopeRequired {
		t.Fatalf("expected scope_required for catalog_model_list under core profile, got %+v", deniedPayload)
	}

	env := newFullTestEnv(t, []string{"core", "storage"}, nil)
	emptyRes, emptyPayload := callTool(t, env.srv, "catalog_model_list", map[string]any{})
	if emptyRes.IsError || emptyPayload["count"] != float64(0) {
		t.Fatalf("expected empty catalog_model_list, got %+v", emptyPayload)
	}

	now := time.Now().UTC()
	_, _ = env.store.CreateModelCatalogEntry(ctx, store.ModelCatalogEntry{
		ID: "cat-1", Name: "Acme Chat 12B", RepoID: "acme/chat-12b", Publisher: "Acme",
		Task: "Text Generation", Dtype: "bf16", ParametersB: 12, ContextLength: 16384, MaxOutputTokens: 4096,
		InputTypes: []string{"text"}, OutputTypes: []string{"text"}, CreatedAt: now, UpdatedAt: now,
	})
	_, _ = env.store.CreateModelCatalogEntry(ctx, store.ModelCatalogEntry{
		ID: "cat-2", Name: "Beta Vision 8B", RepoID: "beta/vision-8b", Publisher: "Beta",
		Task: "Vision-Language", Dtype: "fp8", ParametersB: 8, ContextLength: 32768, MaxOutputTokens: 4096,
		InputTypes: []string{"text", "image"}, OutputTypes: []string{"text"}, CreatedAt: now.Add(time.Second), UpdatedAt: now.Add(time.Second),
	})

	allRes, allPayload := callTool(t, env.srv, "catalog_model_list", map[string]any{})
	if allRes.IsError || allPayload["count"] != float64(2) {
		t.Fatalf("expected 2 catalog models, got %+v", allPayload)
	}
	pubRes, pubPayload := callTool(t, env.srv, "catalog_model_list", map[string]any{"publisher": "acme"})
	if pubRes.IsError || pubPayload["count"] != float64(1) {
		t.Fatalf("expected 1 model for publisher=acme, got %+v", pubPayload)
	}
	taskRes, taskPayload := callTool(t, env.srv, "catalog_model_list", map[string]any{"task": "vision-language"})
	if taskRes.IsError || taskPayload["count"] != float64(1) {
		t.Fatalf("expected 1 model for task=vision-language, got %+v", taskPayload)
	}
	queryRes, queryPayload := callTool(t, env.srv, "catalog_model_list", map[string]any{"query": "VISION"})
	if queryRes.IsError || queryPayload["count"] != float64(1) {
		t.Fatalf("expected 1 model for query=VISION, got %+v", queryPayload)
	}
}

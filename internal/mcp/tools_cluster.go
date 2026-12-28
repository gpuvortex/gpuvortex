// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/cluster"
	"github.com/gpuvortex/gpuvortex/internal/deployment"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/storage"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

type mcpPlacementPreflightView struct {
	ClusterID             string          `json:"cluster_id,omitempty"`
	TotalNodes            int             `json:"total_nodes"`
	HealthyNodes          int             `json:"healthy_nodes"`
	SchedulableGPUNodes   int             `json:"schedulable_gpu_nodes"`
	FitsNow               *bool           `json:"fits_now"`
	FitReason             string          `json:"fit_reason"`
	AggregateCapacityFits *bool           `json:"aggregate_capacity_fits"`
	AutoTolerations       []k8s.NodeTaint `json:"auto_tolerations"`
	ResolvedRuntimeClass  string          `json:"resolved_runtime_class,omitempty"`
	InventoryLevel        string          `json:"inventory_level"`
	NodeDiagnostics       []k8s.NodeInfo  `json:"node_diagnostics,omitempty"`
	Warnings              []string        `json:"warnings"`
}

func (s *Server) registerClusterTools() {
	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "cluster_list",
			Description: "List registered Kubernetes clusters (excluding kubeconfig secrets) along with GPUVortex server metadata.",
			InputSchema: map[string]any{
				"type":                 "object",
				"properties":           map[string]any{},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "List Clusters",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleClusterList,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "cluster_get",
			Description: "Fetch a registered cluster summary, inventoryLevel, nodeSummary, discovered GPUs, and warnings (never raw kubeconfig).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id": map[string]any{"type": "string", "description": "Cluster ID returned by cluster_list."},
					"clusterId":  map[string]any{"type": "string", "description": "Alias for cluster_id."},
					"id":         map[string]any{"type": "string", "description": "Alias for cluster_id."},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Get Cluster",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleClusterGet,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "cluster_nodes_get",
			Description: "Inspect live node health, pressure conditions, static vs condition taints, RuntimeClasses, and RBAC unverified degradation.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id": map[string]any{"type": "string", "description": "Cluster ID returned by cluster_list."},
					"clusterId":  map[string]any{"type": "string", "description": "Alias for cluster_id."},
					"id":         map[string]any{"type": "string", "description": "Alias for cluster_id."},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Get Cluster Nodes",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleClusterNodesGet,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "cluster_readiness_probe",
			Description: "Run a read-only readiness probe for a registered cluster (Dynamo platform, reusable storage PVCs, HF token Secret existence only, monitoring stack, setup hints, and redacted warnings wrapped as untrustedText).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id":        map[string]any{"type": "string", "description": "Registered cluster ID returned by cluster_list. Raw kubeconfig is never accepted."},
					"clusterId":         map[string]any{"type": "string", "description": "Alias for cluster_id."},
					"id":                map[string]any{"type": "string", "description": "Alias for cluster_id."},
					"storage_namespace": map[string]any{"type": "string", "description": "Optional storage namespace to inspect for reusable PVCs (defaults to configured storage namespace)."},
					"storageNamespace":  map[string]any{"type": "string", "description": "Alias for storage_namespace."},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Cluster Readiness Probe",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleClusterReadinessProbe,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "placement_probe",
			Description: "Run placement preflight and return tri-state fits_now, aggregate_capacity_fits, auto_tolerations, resolved_runtime_class, inventory_level, and warnings.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id":           map[string]any{"type": "string", "description": "Target cluster ID."},
					"clusterId":            map[string]any{"type": "string", "description": "Alias for cluster_id."},
					"replicas":             map[string]any{"type": "integer", "minimum": 1},
					"tensor_parallel_size": map[string]any{"type": "integer", "minimum": 1},
					"tensorParallelSize":   map[string]any{"type": "integer", "minimum": 1},
					"require_gpu":          map[string]any{"type": "boolean", "default": true},
					"requireGpu":           map[string]any{"type": "boolean", "default": true},
					"runtime_class_name":   map[string]any{"type": "string"},
					"runtimeClassName":     map[string]any{"type": "string"},
					"role_demands": map[string]any{
						"type": "array",
						"items": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"role":             map[string]any{"type": "string"},
								"replicas":         map[string]any{"type": "integer", "minimum": 1},
								"gpus_per_replica": map[string]any{"type": "integer", "minimum": 1},
								"gpusPerReplica":   map[string]any{"type": "integer", "minimum": 1},
							},
						},
					},
					"roleDemands": map[string]any{
						"type": "array",
						"items": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"role":             map[string]any{"type": "string"},
								"replicas":         map[string]any{"type": "integer", "minimum": 1},
								"gpus_per_replica": map[string]any{"type": "integer", "minimum": 1},
								"gpusPerReplica":   map[string]any{"type": "integer", "minimum": 1},
							},
						},
					},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Placement Probe",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handlePlacementProbe,
	})
}

func (s *Server) handleClusterList(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct{}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.clusters == nil {
		return ToolErrorResult("service_unavailable", "cluster service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	items, err := s.clusters.ListClusters(ctx)
	if err != nil {
		return mapDomainError(err), nil
	}
	for i := range items {
		items[i].Kubeconfig = ""
	}
	return ToolResultJSON(map[string]any{
		"server": map[string]any{
			"product":  "gpuvortex",
			"version":  s.buildInfo.Version,
			"commit":   s.buildInfo.Commit,
			"profiles": s.registry.EnabledProfiles(),
		},
		"items": items,
		"count": len(items),
	}), nil
}

func (s *Server) handleClusterGet(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake string `json:"cluster_id"`
		ClusterIDCamel string `json:"clusterId"`
		ID             string `json:"id"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.clusters == nil {
		return ToolErrorResult("service_unavailable", "cluster service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	clusterID := firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel, args.ID)
	cls, err := s.clusters.GetCluster(ctx, clusterID)
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(sanitizeClusterRecord(cls)), nil
}

func (s *Server) handleClusterNodesGet(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake string `json:"cluster_id"`
		ClusterIDCamel string `json:"clusterId"`
		ID             string `json:"id"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.clusters == nil {
		return ToolErrorResult("service_unavailable", "cluster service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	clusterID := firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel, args.ID)
	resp, err := s.clusters.GetClusterNodes(ctx, clusterID)
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(resp), nil
}

func (s *Server) handleClusterReadinessProbe(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake string `json:"cluster_id"`
		ClusterIDCamel string `json:"clusterId"`
		ID             string `json:"id"`
		StorageNSSnake string `json:"storage_namespace"`
		StorageNSCamel string `json:"storageNamespace"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.clusters == nil {
		return ToolErrorResult("service_unavailable", "cluster service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	clusterID := firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel, args.ID)
	storageNS := firstNonEmpty(args.StorageNSSnake, args.StorageNSCamel)
	probe, cls, err := s.clusters.ProbeRegisteredCluster(ctx, clusterID, storageNS)
	if err != nil {
		return mapDomainError(err), nil
	}

	wrapWarnings := func(source string, items []string) []map[string]any {
		out := make([]map[string]any, 0, len(items))
		for _, w := range items {
			out = append(out, WrapUntrustedText(source, w))
		}
		return out
	}

	pvcs := probe.StorageReuse.PVCs
	if pvcs == nil {
		pvcs = []k8s.ReusablePVCInfo{}
	}
	storageReuseView := map[string]any{
		"namespace":            probe.StorageReuse.Namespace,
		"namespaceExists":      probe.StorageReuse.NamespaceExists,
		"accessLevel":          probe.StorageReuse.AccessLevel,
		"hfTokenSecretPresent": probe.StorageReuse.HFTokenSecretPresent,
		"hfTokenSecretName":    probe.StorageReuse.HFTokenSecretName,
		"pvcs":                 pvcs,
		"warnings":             wrapWarnings("cluster:storage-warning", probe.StorageReuse.Warnings),
	}

	monitoringView := map[string]any{
		"stackComponents": probe.Monitoring.StackComponents,
		"prometheus":      probe.Monitoring.Prometheus,
		"warnings":        wrapWarnings("cluster:monitoring-warning", probe.Monitoring.Warnings),
	}

	gpus := probe.GPUs
	if gpus == nil {
		gpus = []k8s.GPUGroup{}
	}
	hints := probe.SetupHints
	if hints == nil {
		hints = []cluster.SetupHint{}
	}

	return ToolResultJSON(map[string]any{
		"clusterId":      cls.ID,
		"clusterName":    cls.Name,
		"ready":          probe.Ready,
		"k8sVersion":     probe.K8sVersion,
		"inventoryLevel": probe.InventoryLevel,
		"gpus":           gpus,
		"nodeSummary":    probe.NodeSummary,
		"dynamo":         probe.Dynamo,
		"storageReuse":   storageReuseView,
		"monitoring":     monitoringView,
		"setupHints":     hints,
		"warnings":       wrapWarnings("cluster:readiness-warning", probe.Warnings),
	}), nil
}

type roleDemandArg struct {
	Role                string `json:"role"`
	Replicas            int    `json:"replicas"`
	GPUsPerReplicaSnake int    `json:"gpus_per_replica"`
	GPUsPerReplicaCamel int    `json:"gpusPerReplica"`
}

func (s *Server) handlePlacementProbe(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake   string          `json:"cluster_id"`
		ClusterIDCamel   string          `json:"clusterId"`
		Replicas         int             `json:"replicas"`
		TPSnake          int             `json:"tensor_parallel_size"`
		TPCamel          int             `json:"tensorParallelSize"`
		RequireGPUSnake  *bool           `json:"require_gpu"`
		RequireGPUCamel  *bool           `json:"requireGpu"`
		RuntimeSnake     string          `json:"runtime_class_name"`
		RuntimeCamel     string          `json:"runtimeClassName"`
		RoleDemandsSnake []roleDemandArg `json:"role_demands"`
		RoleDemandsCamel []roleDemandArg `json:"roleDemands"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.clusters == nil {
		return ToolErrorResult("service_unavailable", "cluster service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	clusterID := firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel)
	if args.Replicas < 0 {
		return ToolErrorResultWithField("invalid_argument", "replicas must be >= 0", "replicas", "Omit replicas for default (1) or pass a positive integer."), nil
	}
	tp := args.TPSnake
	if tp == 0 {
		tp = args.TPCamel
	}
	if tp < 0 {
		return ToolErrorResultWithField("invalid_argument", "tensor_parallel_size must be >= 0", "tensor_parallel_size", "Omit tensor_parallel_size for default (1) or pass a positive integer."), nil
	}
	requireGPU := true
	if args.RequireGPUSnake != nil {
		requireGPU = *args.RequireGPUSnake
	} else if args.RequireGPUCamel != nil {
		requireGPU = *args.RequireGPUCamel
	}
	rawDemands := args.RoleDemandsSnake
	if len(rawDemands) == 0 {
		rawDemands = args.RoleDemandsCamel
	}
	demands := make([]k8s.RolePlacementDemand, 0, len(rawDemands))
	for _, d := range rawDemands {
		gpus := d.GPUsPerReplicaSnake
		if gpus == 0 {
			gpus = d.GPUsPerReplicaCamel
		}
		if d.Replicas < 0 {
			return ToolErrorResultWithField("invalid_argument", "role_demands.replicas must be >= 0", "role_demands", "Provide a positive replica count for each role demand."), nil
		}
		if gpus < 0 {
			return ToolErrorResultWithField("invalid_argument", "role_demands.gpus_per_replica must be >= 0", "role_demands", "Provide a positive GPU count per replica for each role demand."), nil
		}
		demands = append(demands, k8s.RolePlacementDemand{
			Role:           strings.TrimSpace(d.Role),
			Replicas:       d.Replicas,
			GPUsPerReplica: gpus,
		})
	}

	res, err := s.clusters.RunPlacementProbe(ctx, clusterID, k8s.PlacementPreflightRequest{
		Replicas:           args.Replicas,
		TensorParallelSize: tp,
		RequireGPU:         requireGPU,
		RuntimeClassName:   firstNonEmpty(args.RuntimeSnake, args.RuntimeCamel),
		RoleDemands:        demands,
	})
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(mcpPreflightFromK8s(clusterID, res, true)), nil
}

func sanitizeClusterRecord(cls store.ClusterRecord) store.ClusterRecord {
	cls.Kubeconfig = ""
	if cls.GPUs == nil {
		cls.GPUs = []k8s.GPUGroup{}
	}
	if cls.Warnings == nil {
		cls.Warnings = []string{}
	}
	if cls.NodeSummary.CommonStaticTaints == nil {
		cls.NodeSummary.CommonStaticTaints = []k8s.NodeTaint{}
	}
	if cls.NodeSummary.RuntimeClasses == nil {
		cls.NodeSummary.RuntimeClasses = []string{}
	}
	if cls.NodeSummary.Warnings == nil {
		cls.NodeSummary.Warnings = []string{}
	}
	return cls
}

func mcpPreflightFromK8s(clusterID string, r k8s.PlacementPreflightResult, includeNodes bool) mcpPlacementPreflightView {
	autoTols := r.AutoTolerations
	if autoTols == nil {
		autoTols = []k8s.NodeTaint{}
	}
	view := mcpPlacementPreflightView{
		ClusterID:             strings.TrimSpace(clusterID),
		TotalNodes:            r.TotalNodes,
		HealthyNodes:          r.HealthyNodes,
		SchedulableGPUNodes:   r.SchedulableGPUNodes,
		FitsNow:               r.FitsNow,
		FitReason:             r.FitReason,
		AggregateCapacityFits: r.AggregateCapacityFits,
		AutoTolerations:       autoTols,
		ResolvedRuntimeClass:  r.ResolvedRuntimeClass,
		InventoryLevel:        r.InventoryLevel,
		Warnings:              nonNilStrings(r.Warnings),
	}
	if includeNodes && len(r.NodeDiagnostics) > 0 {
		view.NodeDiagnostics = r.NodeDiagnostics
	}
	return view
}

func decodeArgs(raw json.RawMessage, dst any) *CallToolResult {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		res := ToolErrorResultWithField("invalid_argument", err.Error(), "", "Check the tool inputSchema and retry with valid arguments.")
		return &res
	}
	return nil
}

func mapDomainError(err error) CallToolResult {
	var clsErr *cluster.APIError
	if errors.As(err, &clsErr) {
		return ToolErrorResultPayload(ToolErrorPayload{
			Code:    clsErr.Code,
			Message: clsErr.Message,
			Field:   clsErr.Field,
			Hint:    clsErr.Hint,
		})
	}
	var depErr *deployment.APIError
	if errors.As(err, &depErr) {
		var cs *ConflictState
		if depErr.ConflictState != nil {
			cs = &ConflictState{
				ID:        depErr.ConflictState.ID,
				Name:      depErr.ConflictState.Name,
				Status:    depErr.ConflictState.Status,
				Namespace: depErr.ConflictState.Namespace,
			}
		}
		return ToolErrorResultPayload(ToolErrorPayload{
			Code:          depErr.Code,
			Message:       depErr.Message,
			Field:         depErr.Field,
			Hint:          depErr.Hint,
			ConflictState: cs,
		})
	}
	var stErr *storage.APIError
	if errors.As(err, &stErr) {
		return ToolErrorResultPayload(ToolErrorPayload{
			Code:    stErr.Code,
			Message: stErr.Message,
			Field:   stErr.Field,
			Hint:    stErr.Hint,
		})
	}
	return ToolErrorResult("invalid_request", err.Error(), "Review input arguments and retry.")
}

func nonNilStrings(items []string) []string {
	if len(items) == 0 {
		return []string{}
	}
	return items
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			return trimmed
		}
	}
	return ""
}

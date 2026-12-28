// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/storage"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

const errCodeStoragePathNotAllowed = "storage_path_not_allowed"

func (s *Server) registerStorageTools() {
	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileStorage,
		Spec: ToolSpec{
			Name:        "storage_volume_list",
			Description: "List registered storage volumes in gpuvortex-storage.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id": map[string]any{"type": "string", "description": "Optional cluster ID filter."},
					"clusterId":  map[string]any{"type": "string", "description": "Alias for cluster_id."},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "List Storage Volumes",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleStorageVolumeList,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileStorage,
		Spec: ToolSpec{
			Name:        "storage_volume_create",
			Description: "Create a storage volume in gpuvortex-storage. For local-disk, path must fall under GPUVORTEX_MCP_STORAGE_PATH_PREFIXES.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id": map[string]any{"type": "string"},
					"clusterId":  map[string]any{"type": "string"},
					"name":       map[string]any{"type": "string"},
					"kind":       map[string]any{"type": "string", "enum": []string{"local-disk", "nfs", "pvc"}},
					"namespace":  map[string]any{"type": "string"},
					"capacity":   map[string]any{"type": "string"},
					"path":       map[string]any{"type": "string"},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Create Storage Volume",
				ReadOnlyHint:    false,
				DestructiveHint: false,
				IdempotentHint:  false,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleStorageVolumeCreate,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileStorage,
		Spec: ToolSpec{
			Name:        "storage_volume_scan",
			Description: "Scan a storage volume and reconcile model cache entries (nfs self-heals failed->ready; local-disk never self-heals).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"volume_id": map[string]any{"type": "string"},
					"volumeId":  map[string]any{"type": "string"},
					"id":        map[string]any{"type": "string"},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Scan Storage Volume",
				ReadOnlyHint:    false,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleStorageVolumeScan,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileStorage,
		Spec: ToolSpec{
			Name:        "model_cache_create",
			Description: "Create a model cache entry and launch a download Job in gpuvortex-storage.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id": map[string]any{"type": "string"},
					"clusterId":  map[string]any{"type": "string"},
					"volume_id":  map[string]any{"type": "string"},
					"volumeId":   map[string]any{"type": "string"},
					"repo_id":    map[string]any{"type": "string"},
					"repoId":     map[string]any{"type": "string"},
					"revision":   map[string]any{"type": "string"},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Create Model Cache Entry",
				ReadOnlyHint:    false,
				DestructiveHint: false,
				IdempotentHint:  false,
				OpenWorldHint:   true,
			},
		},
		Handler: s.handleModelCacheCreate,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileStorage,
		Spec: ToolSpec{
			Name:        "model_cache_delete",
			Description: "Delete a model cache entry using shared-source preservation (never deletes the backing storage volume).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"model_cache_id": map[string]any{"type": "string"},
					"modelCacheId":   map[string]any{"type": "string"},
					"id":             map[string]any{"type": "string"},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Delete Model Cache Entry",
				ReadOnlyHint:    false,
				DestructiveHint: true,
				IdempotentHint:  false,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleModelCacheDelete,
	})

	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileStorage,
		Spec: ToolSpec{
			Name:        "catalog_model_list",
			Description: "List user-defined custom model catalog entries stored in GPUVortex.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"publisher": map[string]any{"type": "string", "description": "Optional case-insensitive publisher filter."},
					"task":      map[string]any{"type": "string", "description": "Optional case-insensitive task filter."},
					"query":     map[string]any{"type": "string", "description": "Optional case-insensitive substring match over name, repoId, publisher, and task."},
				},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "List Custom Catalog Models",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleCatalogModelList,
	})
}

func (s *Server) handleStorageVolumeList(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake string `json:"cluster_id"`
		ClusterIDCamel string `json:"clusterId"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.storage == nil {
		return ToolErrorResult("service_unavailable", "storage service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	items, err := s.storage.Volumes(ctx)
	if err != nil {
		return mapDomainError(err), nil
	}
	clusterFilter := firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel)
	filtered := make([]store.VolumeRecord, 0, len(items))
	for _, v := range items {
		if clusterFilter != "" && v.ClusterID != clusterFilter {
			continue
		}
		filtered = append(filtered, v)
	}
	return ToolResultJSON(map[string]any{
		"items": filtered,
		"count": len(filtered),
	}), nil
}

func (s *Server) handleStorageVolumeCreate(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake string `json:"cluster_id"`
		ClusterIDCamel string `json:"clusterId"`
		Name           string `json:"name"`
		Kind           string `json:"kind"`
		Namespace      string `json:"namespace"`
		Capacity       string `json:"capacity"`
		Path           string `json:"path"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.storage == nil {
		return ToolErrorResult("service_unavailable", "storage service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}

	kind := strings.TrimSpace(args.Kind)
	if kind == "" {
		kind = "local-disk"
	}
	volumePath := args.Path
	if kind == "local-disk" {
		cleanPath, errRes := s.validateLocalDiskPath(volumePath)
		if errRes != nil {
			return *errRes, nil
		}
		volumePath = cleanPath
	}

	vol, err := s.storage.CreateVolumeRecord(ctx, storage.CreateVolumeRequest{
		ClusterID: firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel),
		Name:      args.Name,
		Kind:      kind,
		Namespace: args.Namespace,
		Capacity:  args.Capacity,
		Path:      volumePath,
	})
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(vol), nil
}

func (s *Server) validateLocalDiskPath(rawPath string) (string, *CallToolResult) {
	if len(s.storagePathPrefixes) == 0 {
		res := ToolErrorResultWithField(
			errCodeStoragePathNotAllowed,
			"local-disk volume creation via MCP is disabled because GPUVORTEX_MCP_STORAGE_PATH_PREFIXES is unset",
			"path",
			"Configure GPUVORTEX_MCP_STORAGE_PATH_PREFIXES with allowed absolute path prefixes or use kind=pvc/nfs.",
		)
		return "", &res
	}
	if strings.TrimSpace(rawPath) == "" {
		res := ToolErrorResultWithField(
			errCodeStoragePathNotAllowed,
			"local-disk volume creation via MCP requires an explicit path within GPUVORTEX_MCP_STORAGE_PATH_PREFIXES",
			"path",
			"Provide an absolute path under an allowed prefix: "+strings.Join(s.storagePathPrefixes, ", "),
		)
		return "", &res
	}
	if !strings.HasPrefix(rawPath, "/") || strings.Contains(rawPath, "..") {
		res := ToolErrorResultWithField(
			errCodeStoragePathNotAllowed,
			"local-disk path must be a clean absolute path without traversal sequences",
			"path",
			"Provide an absolute path under an allowed prefix: "+strings.Join(s.storagePathPrefixes, ", "),
		)
		return "", &res
	}
	cleanPath, err := storage.ValidateVolumePath(rawPath)
	if err != nil {
		res := ToolErrorResultWithField(
			"invalid_path",
			err.Error(),
			"path",
			"Provide a clean absolute path without traversal segments or shell characters.",
		)
		return "", &res
	}
	if cleanPath == "/" || cleanPath == "." {
		res := ToolErrorResultWithField(
			errCodeStoragePathNotAllowed,
			"local-disk root path is not allowed",
			"path",
			"Provide a path under an allowed prefix: "+strings.Join(s.storagePathPrefixes, ", "),
		)
		return "", &res
	}
	for _, prefix := range s.storagePathPrefixes {
		if cleanPath == prefix || strings.HasPrefix(cleanPath, prefix+"/") {
			return cleanPath, nil
		}
	}
	res := ToolErrorResultWithField(
		errCodeStoragePathNotAllowed,
		fmt.Sprintf("local-disk path %q is outside allowed MCP storage path prefixes", cleanPath),
		"path",
		"Choose a path under an allowed prefix: "+strings.Join(s.storagePathPrefixes, ", "),
	)
	return "", &res
}

func (s *Server) handleStorageVolumeScan(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		VolumeIDSnake string `json:"volume_id"`
		VolumeIDCamel string `json:"volumeId"`
		ID            string `json:"id"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.storage == nil {
		return ToolErrorResult("service_unavailable", "storage service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	volID := firstNonEmpty(args.VolumeIDSnake, args.VolumeIDCamel, args.ID)
	resp, err := s.storage.ScanVolumeByID(ctx, volID)
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(resp), nil
}

func (s *Server) handleModelCacheCreate(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake string `json:"cluster_id"`
		ClusterIDCamel string `json:"clusterId"`
		VolumeIDSnake  string `json:"volume_id"`
		VolumeIDCamel  string `json:"volumeId"`
		RepoIDSnake    string `json:"repo_id"`
		RepoIDCamel    string `json:"repoId"`
		Revision       string `json:"revision"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.storage == nil {
		return ToolErrorResult("service_unavailable", "storage service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	entry, err := s.storage.CreateModelCache(ctx, storage.CreateModelCacheRequest{
		ClusterID: firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel),
		VolumeID:  firstNonEmpty(args.VolumeIDSnake, args.VolumeIDCamel),
		RepoID:    firstNonEmpty(args.RepoIDSnake, args.RepoIDCamel),
		Revision:  args.Revision,
	})
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(entry), nil
}

func (s *Server) handleModelCacheDelete(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ModelCacheIDSnake string `json:"model_cache_id"`
		ModelCacheIDCamel string `json:"modelCacheId"`
		ID                string `json:"id"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.storage == nil {
		return ToolErrorResult("service_unavailable", "storage service is not configured", "Start GPUVortex with store and Kubernetes client configured."), nil
	}
	id := firstNonEmpty(args.ModelCacheIDSnake, args.ModelCacheIDCamel, args.ID)
	resp, err := s.storage.DeleteModelCache(ctx, id)
	if err != nil {
		return mapDomainError(err), nil
	}
	return ToolResultJSON(resp), nil
}

func (s *Server) handleCatalogModelList(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		Publisher string `json:"publisher"`
		Task      string `json:"task"`
		Query     string `json:"query"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.store == nil {
		return ToolErrorResult("service_unavailable", "store is not configured", "Start GPUVortex with a store configured."), nil
	}
	items, err := s.store.ListModelCatalogEntries(ctx)
	if err != nil {
		return mapDomainError(err), nil
	}
	pubFilter := strings.ToLower(strings.TrimSpace(args.Publisher))
	taskFilter := strings.ToLower(strings.TrimSpace(args.Task))
	queryFilter := strings.ToLower(strings.TrimSpace(args.Query))
	filtered := make([]store.ModelCatalogEntry, 0, len(items))
	for _, e := range items {
		if pubFilter != "" && strings.ToLower(strings.TrimSpace(e.Publisher)) != pubFilter {
			continue
		}
		if taskFilter != "" && strings.ToLower(strings.TrimSpace(e.Task)) != taskFilter {
			continue
		}
		if queryFilter != "" {
			haystack := strings.ToLower(e.Name + " " + e.RepoID + " " + e.Publisher + " " + e.Task)
			if !strings.Contains(haystack, queryFilter) {
				continue
			}
		}
		filtered = append(filtered, e)
	}
	return ToolResultJSON(map[string]any{
		"items": filtered,
		"count": len(filtered),
	}), nil
}

func normalizeStoragePrefixes(raw []string) []string {
	if len(raw) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(raw))
	out := make([]string, 0, len(raw))
	for _, p := range raw {
		trimmed := strings.TrimSpace(p)
		if trimmed == "" || !strings.HasPrefix(trimmed, "/") || strings.Contains(trimmed, "..") {
			continue
		}
		cleaned := filepath.Clean(trimmed)
		if cleaned == "/" || cleaned == "." {
			continue
		}
		if _, exists := seen[cleaned]; exists {
			continue
		}
		seen[cleaned] = struct{}{}
		out = append(out, cleaned)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

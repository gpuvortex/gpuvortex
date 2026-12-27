// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strconv"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// ComponentRuntimeConfig exposes live editable runtime fields for one Dynamo component.
// Secret-backed (valueFrom) env variable names appear only in ProtectedEnvKeys; their values are never exposed.
type ComponentRuntimeConfig struct {
	Name                 string            `json:"name"`
	Type                 string            `json:"type"`
	Replicas             int               `json:"replicas"`
	EngineArgs           []string          `json:"engineArgs"`
	MaxModelLen          int               `json:"maxModelLen,omitempty"`
	GPUMemoryUtilization float64           `json:"gpuMemoryUtilization,omitempty"`
	Env                  map[string]string `json:"env"`
	ProtectedEnvKeys     []string          `json:"protectedEnvKeys"`
}

// RuntimeConfigResponse is returned by GET /api/v1/deployments/{id}/runtime-config.
type RuntimeConfigResponse struct {
	DeploymentID     string                            `json:"deploymentId"`
	Name             string                            `json:"name"`
	Namespace        string                            `json:"namespace"`
	Engine           string                            `json:"engine"`
	Preset           string                            `json:"preset"`
	Source           string                            `json:"source"`
	Components       map[string]ComponentRuntimeConfig `json:"components"`
	RouterEnv        map[string]string                 `json:"routerEnv"`
	ProtectedEnvKeys []string                          `json:"protectedEnvKeys"`
	Manifest         string                            `json:"manifest"`
	Warnings         []string                          `json:"warnings,omitempty"`
}

// ComponentRuntimePatch specifies live updates for a single Dynamo component.
type ComponentRuntimePatch struct {
	Replicas             *int              `json:"replicas,omitempty"`
	EngineArgs           *[]string         `json:"engineArgs,omitempty"`
	Env                  map[string]string `json:"env,omitempty"`
	UnsetEnv             []string          `json:"unsetEnv,omitempty"`
	MaxModelLen          *int              `json:"maxModelLen,omitempty"`
	GPUMemoryUtilization *float64          `json:"gpuMemoryUtilization,omitempty"`
}

// RuntimeConfigPatchRequest is decoded strictly for PATCH /api/v1/deployments/{id}/runtime-config.
type RuntimeConfigPatchRequest struct {
	DryRun     bool                             `json:"dryRun"`
	Components map[string]ComponentRuntimePatch `json:"components,omitempty"`
	RouterEnv  map[string]string                `json:"routerEnv,omitempty"`
}

// RuntimeConfigPatchResponse returns dry-run diff previews or applied live patch results.
type RuntimeConfigPatchResponse struct {
	DryRun           bool     `json:"dryRun"`
	Applied          bool     `json:"applied"`
	Changed          bool     `json:"changed"`
	Diff             string   `json:"diff"`
	ChangedFields    []string `json:"changedFields"`
	BeforeManifest   string   `json:"beforeManifest,omitempty"`
	AfterManifest    string   `json:"afterManifest,omitempty"`
	Manifest         string   `json:"manifest,omitempty"`
	ProtectedEnvKeys []string `json:"protectedEnvKeys"`
	Warnings         []string `json:"warnings,omitempty"`
}

type parsedManifest struct {
	doc        map[string]any
	components map[string]ComponentRuntimeConfig
	compIndex  map[string]int
	routerEnv  map[string]string
	protected  []string
}

var sensitiveArgFlags = map[string]struct{}{
	"--api-key":         {},
	"--hf-token":        {},
	"--token":           {},
	"--password":        {},
	"--secret":          {},
	"--client-secret":   {},
	"--private-key":     {},
	"--auth-token":      {},
	"--access-token":    {},
	"--hf_token":        {},
	"--api_key":         {},
	"--client_secret":   {},
	"--private_key":     {},
	"--auth_token":      {},
	"--access_token":    {},
}

// GetDeploymentRuntimeConfig loads the live or stored editable runtime configuration for a deployment.
func (h *Handler) GetDeploymentRuntimeConfig(ctx context.Context, id string) (RuntimeConfigResponse, error) {
	rec, err := h.GetDeployment(ctx, id)
	if err != nil {
		return RuntimeConfigResponse{}, err
	}
	cls, _, err := h.store.GetCluster(ctx, rec.ClusterID)
	if err != nil {
		return RuntimeConfigResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	manifest, source, warnings := h.loadCurrentManifest(ctx, rec, cls)
	parsed, err := parseRuntimeConfigFromManifest(manifest, rec.Engine)
	if err != nil {
		return RuntimeConfigResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "manifest_parse_error",
			Message: err.Error(),
		}
	}
	canonical, err := marshalCanonicalJSON(parsed.doc)
	if err != nil {
		return RuntimeConfigResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "manifest_encode_error",
			Message: err.Error(),
		}
	}

	return RuntimeConfigResponse{
		DeploymentID:     rec.ID,
		Name:             rec.Name,
		Namespace:        rec.Namespace,
		Engine:           rec.Engine,
		Preset:           rec.Preset,
		Source:           source,
		Components:       parsed.components,
		RouterEnv:        parsed.routerEnv,
		ProtectedEnvKeys: parsed.protected,
		Manifest:         canonical,
		Warnings:         warnings,
	}, nil
}

// GetRuntimeConfig returns the live or stored editable runtime configuration for a deployment.
func (h *Handler) GetRuntimeConfig(w http.ResponseWriter, r *http.Request) {
	resp, err := h.GetDeploymentRuntimeConfig(r.Context(), r.PathValue("id"))
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, resp)
}

// PatchDeploymentRuntimeConfig validates, diffs, and optionally applies live runtime configuration edits.
func (h *Handler) PatchDeploymentRuntimeConfig(ctx context.Context, id string, req RuntimeConfigPatchRequest) (RuntimeConfigPatchResponse, error) {
	rec, err := h.GetDeployment(ctx, id)
	if err != nil {
		return RuntimeConfigPatchResponse{}, err
	}
	cls, _, err := h.store.GetCluster(ctx, rec.ClusterID)
	if err != nil {
		return RuntimeConfigPatchResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	manifest, _, warnings := h.loadCurrentManifest(ctx, rec, cls)
	res, updatedRoles, updatedReplicas, err := applyRuntimeConfigPatch(manifest, rec.Engine, req)
	if err != nil {
		return RuntimeConfigPatchResponse{}, err
	}
	res.Warnings = warnings

	if req.DryRun {
		res.DryRun = true
		res.Applied = false
		res.Manifest = ""
		return res, nil
	}

	unlock := h.lockCluster(rec.ClusterID)
	defer unlock()

	if !res.Changed {
		res.DryRun = false
		res.Applied = false
		res.Manifest = res.BeforeManifest
		res.BeforeManifest = ""
		res.AfterManifest = ""
		return res, nil
	}

	patched, err := h.k8s.PatchDynamoDeployment(ctx, cls.Kubeconfig, rec.Namespace, "dynamo", []byte(res.AfterManifest))
	if err != nil {
		if k8s.IsForbiddenError(err) {
			return RuntimeConfigPatchResponse{}, &APIError{
				Status:  http.StatusForbidden,
				Code:    "rbac_forbidden",
				Message: "insufficient Kubernetes RBAC permission to patch deployment: " + err.Error(),
			}
		}
		return RuntimeConfigPatchResponse{}, &APIError{
			Status:  http.StatusBadGateway,
			Code:    "patch_failed",
			Message: err.Error(),
		}
	}

	if strings.TrimSpace(patched) != "" {
		rec.Manifest = patched
	} else {
		rec.Manifest = res.AfterManifest
	}
	applyRoleRecordUpdates(&rec, updatedRoles, updatedReplicas)
	if err := h.store.SaveDeployment(ctx, rec); err != nil {
		return RuntimeConfigPatchResponse{}, &APIError{
			Status:  http.StatusInternalServerError,
			Code:    "store_error",
			Message: err.Error(),
		}
	}

	res.DryRun = false
	res.Applied = true
	res.Manifest = rec.Manifest
	res.BeforeManifest = ""
	res.AfterManifest = ""
	return res, nil
}

// PatchRuntimeConfig validates, diffs, and optionally applies live runtime configuration edits.
func (h *Handler) PatchRuntimeConfig(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var req RuntimeConfigPatchRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	if strings.EqualFold(strings.TrimSpace(r.URL.Query().Get("dryRun")), "true") {
		req.DryRun = true
	}
	res, err := h.PatchDeploymentRuntimeConfig(r.Context(), id, req)
	if err != nil {
		writeDeploymentError(w, err)
		return
	}
	httpx.WriteJSON(w, http.StatusOK, res)
}

func (h *Handler) loadCurrentManifest(ctx context.Context, rec store.DeploymentRecord, cls store.ClusterRecord) (string, string, []string) {
	target := k8s.ClusterTarget{ID: rec.ClusterID, Kubeconfig: cls.Kubeconfig}
	st, err := h.k8s.GetDynamoDeployment(ctx, target, rec.Namespace, "dynamo")
	if err == nil && strings.TrimSpace(st.Manifest) != "" {
		return st.Manifest, "live", nil
	}
	if err != nil {
		if k8s.IsForbiddenError(err) {
			return rec.Manifest, "stored", []string{"live DynamoGraphDeployment fetch restricted by Kubernetes RBAC (403 Forbidden); showing stored manifest"}
		}
		return rec.Manifest, "stored", []string{fmt.Sprintf("live DynamoGraphDeployment fetch unavailable; showing stored manifest: %v", err)}
	}
	return rec.Manifest, "stored", nil
}

func parseRuntimeConfigFromManifest(manifest, engine string) (parsedManifest, error) {
	var doc map[string]any
	if err := json.Unmarshal([]byte(manifest), &doc); err != nil {
		return parsedManifest{}, fmt.Errorf("parse manifest json: %w", err)
	}
	maxLenFlag, gpuMemFlag := engineTuningFlags(engine)
	pm := parsedManifest{
		doc:        doc,
		components: make(map[string]ComponentRuntimeConfig),
		compIndex:  make(map[string]int),
		routerEnv:  make(map[string]string),
		protected:  []string{},
	}

	rawComps := getComponentSlice(doc)
	globalProtected := make(map[string]struct{})
	for i, raw := range rawComps {
		comp, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		compType := strings.ToLower(strings.TrimSpace(asString(comp["type"])))
		compName := strings.TrimSpace(asString(comp["name"]))
		if compType == "" {
			compType = strings.ToLower(compName)
		}
		if compType == "" {
			continue
		}

		cfg := ComponentRuntimeConfig{
			Name:             compName,
			Type:             compType,
			Replicas:         asInt(comp["replicas"]),
			EngineArgs:       []string{},
			Env:              make(map[string]string),
			ProtectedEnvKeys: []string{},
		}
		ctr := getPrimaryContainer(comp)
		if ctr != nil {
			cfg.EngineArgs = extractStringSlice(ctr["args"])
			cfg.MaxModelLen = parseIntFlag(cfg.EngineArgs, maxLenFlag)
			cfg.GPUMemoryUtilization = parseFloatFlag(cfg.EngineArgs, gpuMemFlag)
			protectedSet := make(map[string]struct{})
			for _, envEntry := range extractEnvSlice(ctr["env"]) {
				name := strings.TrimSpace(asString(envEntry["name"]))
				if name == "" {
					continue
				}
				if hasValueFrom(envEntry) {
					protectedSet[name] = struct{}{}
					globalProtected[name] = struct{}{}
					continue
				}
				val := asString(envEntry["value"])
				cfg.Env[name] = val
				if compType == "frontend" && strings.HasPrefix(name, "DYN_ROUTER_") {
					pm.routerEnv[name] = val
				}
			}
			cfg.ProtectedEnvKeys = sortedSetKeys(protectedSet)
		}
		pm.components[compType] = cfg
		pm.compIndex[compType] = i
	}
	pm.protected = sortedSetKeys(globalProtected)
	return pm, nil
}

type roleFieldUpdate struct {
	replicas *int
	maxLen   *int
	gpuUtil  *float64
}

func applyRuntimeConfigPatch(manifest, engine string, req RuntimeConfigPatchRequest) (RuntimeConfigPatchResponse, map[string]roleFieldUpdate, *int, error) {
	parsed, err := parseRuntimeConfigFromManifest(manifest, engine)
	if err != nil {
		return RuntimeConfigPatchResponse{}, nil, nil, err
	}
	beforeManifest, err := marshalCanonicalJSON(parsed.doc)
	if err != nil {
		return RuntimeConfigPatchResponse{}, nil, nil, err
	}

	globalProtected := make(map[string]struct{}, len(parsed.protected))
	for _, k := range parsed.protected {
		globalProtected[k] = struct{}{}
	}

	// Validate all routerEnv updates before mutating.
	routerKeys := make([]string, 0, len(req.RouterEnv))
	for k, v := range req.RouterEnv {
		key := strings.TrimSpace(k)
		if key == "" {
			return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_router_env",
				Field:   "router_env",
				Message: "routerEnv key cannot be empty",
				Hint:    "Provide non-empty DYN_ROUTER_* environment variable names.",
			}
		}
		if _, isProtected := globalProtected[key]; isProtected {
			return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
				Status:  http.StatusUnprocessableEntity,
				Code:    "protected_env_immutable",
				Field:   "router_env." + key,
				Message: fmt.Sprintf("environment variable %q is Secret-backed (valueFrom) and cannot be modified or unset", key),
				Hint:    "Update the backing Kubernetes Secret directly instead of patching this env var.",
			}
		}
		if !strings.HasPrefix(key, "DYN_ROUTER_") {
			return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_router_env",
				Field:   "router_env." + key,
				Message: fmt.Sprintf("routerEnv key %q must start with DYN_ROUTER_", key),
				Hint:    "Only DYN_ROUTER_* keys are permitted in router_env.",
			}
		}
		if v != "" && (redact.ContainsPlaintextSecret(v) || redact.ContainsPlaintextSecret(key+"="+v) || redact.IsSensitiveEnvKey(key)) {
			return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
				Status:  http.StatusUnprocessableEntity,
				Code:    "secret_in_runtime_config",
				Field:   "router_env." + key,
				Message: fmt.Sprintf("plaintext secret detected in routerEnv %q; use a Kubernetes Secret valueFrom reference instead", key),
				Hint:    "Store credentials in a Kubernetes Secret and reference them via valueFrom.",
			}
		}
		routerKeys = append(routerKeys, key)
	}
	sort.Strings(routerKeys)

	// Normalize and validate component keys deterministically.
	compKeys := make([]string, 0, len(req.Components))
	for rawKey := range req.Components {
		compKeys = append(compKeys, rawKey)
	}
	sort.Strings(compKeys)

	rawComps := getComponentSlice(parsed.doc)
	changedSet := make(map[string]struct{})
	roleUpdates := make(map[string]roleFieldUpdate)
	maxLenFlag, gpuMemFlag := engineTuningFlags(engine)
	var summaryReplicas *int

	for _, rawKey := range compKeys {
		compKey := strings.ToLower(strings.TrimSpace(rawKey))
		idx, ok := parsed.compIndex[compKey]
		if !ok {
			return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "unknown_component",
				Field:   "components." + rawKey,
				Message: fmt.Sprintf("component %q does not exist in deployment manifest", rawKey),
				Hint:    "Call deployment_get with include=[\"configuration\"] to inspect valid component names.",
			}
		}
		patch := req.Components[rawKey]
		compCfg := parsed.components[compKey]
		compProtected := make(map[string]struct{}, len(compCfg.ProtectedEnvKeys))
		for _, k := range compCfg.ProtectedEnvKeys {
			compProtected[k] = struct{}{}
		}

		if patch.Replicas != nil && *patch.Replicas < 1 {
			return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_runtime_config",
				Field:   "components." + compKey + ".replicas",
				Message: fmt.Sprintf("component %q replicas must be >= 1", compKey),
				Hint:    "Set replicas to an integer >= 1.",
			}
		}
		if patch.MaxModelLen != nil && *patch.MaxModelLen < 0 {
			return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_runtime_config",
				Field:   "components." + compKey + ".max_model_len",
				Message: fmt.Sprintf("component %q maxModelLen must be >= 0", compKey),
				Hint:    "Set max_model_len to 0 (unset) or a positive integer.",
			}
		}
		if patch.GPUMemoryUtilization != nil && *patch.GPUMemoryUtilization != 0 && (*patch.GPUMemoryUtilization <= 0 || *patch.GPUMemoryUtilization > 1) {
			return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_runtime_config",
				Field:   "components." + compKey + ".gpu_memory_utilization",
				Message: fmt.Sprintf("component %q gpuMemoryUtilization must be in (0, 1]", compKey),
				Hint:    "Provide a fraction strictly greater than 0 and at most 1.0 (or 0 to unset).",
			}
		}

		compObj, _ := rawComps[idx].(map[string]any)
		readOnlyCache := hasReadOnlyModelCacheMount(compObj)

		// Validate protected env immutability on unsetEnv and env.
		for _, u := range patch.UnsetEnv {
			key := strings.TrimSpace(u)
			if key == "" {
				continue
			}
			if _, isProt := compProtected[key]; isProt {
				return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
					Status:  http.StatusUnprocessableEntity,
					Code:    "protected_env_immutable",
					Field:   "components." + compKey + ".unset_env." + key,
					Message: fmt.Sprintf("environment variable %q on component %q is Secret-backed (valueFrom) and cannot be unset", key, compKey),
					Hint:    "Secret-backed valueFrom env vars are preserved and immutable via runtime-config patches.",
				}
			}
			if readOnlyCache && isReadOnlyModelCacheEnvKey(key) {
				return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
					Status:  http.StatusUnprocessableEntity,
					Code:    "protected_env_immutable",
					Field:   "components." + compKey + ".unset_env." + key,
					Message: fmt.Sprintf("environment variable %q on component %q is required for read-only model-cache serving and cannot be unset", key, compKey),
					Hint:    "Read-only model-cache HF_* env vars are preserved across runtime-config patches.",
				}
			}
		}
		envPatchKeys := make([]string, 0, len(patch.Env))
		for k, v := range patch.Env {
			key := strings.TrimSpace(k)
			if key == "" {
				return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
					Status:  http.StatusBadRequest,
					Code:    "invalid_runtime_config",
					Field:   "components." + compKey + ".env",
					Message: fmt.Sprintf("component %q has an empty env key", compKey),
					Hint:    "Provide non-empty environment variable names.",
				}
			}
			if _, isProt := compProtected[key]; isProt {
				return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
					Status:  http.StatusUnprocessableEntity,
					Code:    "protected_env_immutable",
					Field:   "components." + compKey + ".env." + key,
					Message: fmt.Sprintf("environment variable %q on component %q is Secret-backed (valueFrom) and cannot be modified", key, compKey),
					Hint:    "Secret-backed valueFrom env vars are preserved and immutable via runtime-config patches.",
				}
			}
			if readOnlyCache && key == "HF_MODULES_CACHE" && strings.TrimSpace(v) == "" {
				return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
					Status:  http.StatusUnprocessableEntity,
					Code:    "protected_env_immutable",
					Field:   "components." + compKey + ".env." + key,
					Message: fmt.Sprintf("environment variable %q on component %q is required for read-only model-cache serving and cannot be cleared", key, compKey),
					Hint:    "Keep HF_MODULES_CACHE pointed at the writable hf-modules-scratch emptyDir mount.",
				}
			}
			if redact.ContainsPlaintextSecret(v) || redact.ContainsPlaintextSecret(key+"="+v) || (v != "" && redact.IsSensitiveEnvKey(key)) {
				return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
					Status:  http.StatusUnprocessableEntity,
					Code:    "secret_in_runtime_config",
					Field:   "components." + compKey + ".env." + key,
					Message: fmt.Sprintf("plaintext secret detected in component %q env %q; use a Kubernetes Secret valueFrom reference instead", compKey, key),
					Hint:    "Store credentials in a Kubernetes Secret and reference them via valueFrom.",
				}
			}
			envPatchKeys = append(envPatchKeys, k)
		}
		sort.Strings(envPatchKeys)

		if patch.EngineArgs != nil {
			if err := validateEngineArgsNoSecrets(*patch.EngineArgs, compKey); err != nil {
				return RuntimeConfigPatchResponse{}, nil, nil, err
			}
		}

		ctr := ensurePrimaryContainer(compObj)

		// Apply replicas.
		if patch.Replicas != nil {
			oldReplicas := asInt(compObj["replicas"])
			if oldReplicas != *patch.Replicas {
				compObj["replicas"] = *patch.Replicas
				changedSet["components."+compKey+".replicas"] = struct{}{}
			}
			ru := roleUpdates[compKey]
			rep := *patch.Replicas
			ru.replicas = &rep
			roleUpdates[compKey] = ru
			if compKey == "decode" || (compKey == "worker" && summaryReplicas == nil) {
				v := *patch.Replicas
				summaryReplicas = &v
			}
		}

		// Apply engine args and tuning flags.
		if ctr != nil && (patch.EngineArgs != nil || patch.MaxModelLen != nil || patch.GPUMemoryUtilization != nil) {
			oldArgs := extractStringSlice(ctr["args"])
			newArgs := make([]string, len(oldArgs))
			copy(newArgs, oldArgs)
			if patch.EngineArgs != nil {
				cleaned := make([]string, 0, len(*patch.EngineArgs))
				for _, a := range *patch.EngineArgs {
					if trimmed := strings.TrimSpace(a); trimmed != "" {
						cleaned = append(cleaned, trimmed)
					}
				}
				newArgs = cleaned
			}
			if patch.MaxModelLen != nil {
				if *patch.MaxModelLen == 0 {
					newArgs = removeFlag(newArgs, maxLenFlag)
				} else {
					newArgs = upsertFlag(newArgs, maxLenFlag, strconv.Itoa(*patch.MaxModelLen))
				}
				ru := roleUpdates[compKey]
				ml := *patch.MaxModelLen
				ru.maxLen = &ml
				roleUpdates[compKey] = ru
				if parseIntFlag(oldArgs, maxLenFlag) != *patch.MaxModelLen {
					changedSet["components."+compKey+".maxModelLen"] = struct{}{}
				}
			}
			if patch.GPUMemoryUtilization != nil {
				if *patch.GPUMemoryUtilization == 0 {
					newArgs = removeFlag(newArgs, gpuMemFlag)
				} else {
					valStr := strconv.FormatFloat(*patch.GPUMemoryUtilization, 'f', -1, 64)
					newArgs = upsertFlag(newArgs, gpuMemFlag, valStr)
				}
				ru := roleUpdates[compKey]
				gu := *patch.GPUMemoryUtilization
				ru.gpuUtil = &gu
				roleUpdates[compKey] = ru
				if parseFloatFlag(oldArgs, gpuMemFlag) != *patch.GPUMemoryUtilization {
					changedSet["components."+compKey+".gpuMemoryUtilization"] = struct{}{}
				}
			}
			if !stringSlicesEqual(oldArgs, newArgs) {
				if patch.EngineArgs != nil {
					changedSet["components."+compKey+".engineArgs"] = struct{}{}
				}
				argsAny := make([]any, len(newArgs))
				for i, a := range newArgs {
					argsAny[i] = a
				}
				ctr["args"] = argsAny
			}
		}

		// Apply plain env unset/set while preserving all valueFrom entries verbatim.
		if ctr != nil && (len(patch.UnsetEnv) > 0 || len(envPatchKeys) > 0) {
			envEntries := extractEnvSlice(ctr["env"])
			envChanged := false

			if len(patch.UnsetEnv) > 0 {
				unsetSet := make(map[string]struct{}, len(patch.UnsetEnv))
				for _, u := range patch.UnsetEnv {
					if trimmed := strings.TrimSpace(u); trimmed != "" {
						unsetSet[trimmed] = struct{}{}
					}
				}
				filtered := make([]map[string]any, 0, len(envEntries))
				for _, entry := range envEntries {
					name := strings.TrimSpace(asString(entry["name"]))
					if _, drop := unsetSet[name]; drop && !hasValueFrom(entry) {
						envChanged = true
						changedSet["components."+compKey+".env."+name] = struct{}{}
						continue
					}
					filtered = append(filtered, entry)
				}
				envEntries = filtered
			}

			for _, rawEnvKey := range envPatchKeys {
				key := strings.TrimSpace(rawEnvKey)
				val := patch.Env[rawEnvKey]
				updated, didChange := upsertPlainEnv(envEntries, key, val)
				envEntries = updated
				if didChange {
					envChanged = true
					changedSet["components."+compKey+".env."+key] = struct{}{}
				}
			}

			if envChanged {
				ctr["env"] = envMapsToAny(envEntries)
			}
		}
	}

	// Apply routerEnv onto frontend component.
	if len(routerKeys) > 0 {
		feIdx, hasFE := parsed.compIndex["frontend"]
		if !hasFE {
			return RuntimeConfigPatchResponse{}, nil, nil, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "unknown_component",
				Field:   "router_env",
				Message: "frontend component not found in deployment manifest",
				Hint:    "Ensure the deployment includes a frontend component before setting router_env.",
			}
		}
		feObj, _ := rawComps[feIdx].(map[string]any)
		feCtr := ensurePrimaryContainer(feObj)
		if feCtr != nil {
			envEntries := extractEnvSlice(feCtr["env"])
			routerChanged := false
			for _, key := range routerKeys {
				val := req.RouterEnv[key]
				if val == "" {
					filtered := make([]map[string]any, 0, len(envEntries))
					for _, entry := range envEntries {
						name := strings.TrimSpace(asString(entry["name"]))
						if name == key && !hasValueFrom(entry) {
							routerChanged = true
							changedSet["routerEnv."+key] = struct{}{}
							continue
						}
						filtered = append(filtered, entry)
					}
					envEntries = filtered
					continue
				}
				updated, didChange := upsertPlainEnv(envEntries, key, val)
				envEntries = updated
				if didChange {
					routerChanged = true
					changedSet["routerEnv."+key] = struct{}{}
				}
			}
			if routerChanged {
				feCtr["env"] = envMapsToAny(envEntries)
			}
		}
	}

	afterManifest, err := marshalCanonicalJSON(parsed.doc)
	if err != nil {
		return RuntimeConfigPatchResponse{}, nil, nil, err
	}

	changed := beforeManifest != afterManifest
	diff := ""
	changedFields := []string{}
	if changed {
		diff = UnifiedDiff("a/manifest.json", "b/manifest.json", beforeManifest, afterManifest)
		changedFields = sortedSetKeys(changedSet)
	}

	return RuntimeConfigPatchResponse{
		Changed:          changed,
		Diff:             diff,
		ChangedFields:    changedFields,
		BeforeManifest:   beforeManifest,
		AfterManifest:    afterManifest,
		ProtectedEnvKeys: parsed.protected,
	}, roleUpdates, summaryReplicas, nil
}

func validateEngineArgsNoSecrets(args []string, compKey string) error {
	for i := 0; i < len(args); i++ {
		arg := strings.TrimSpace(args[i])
		if arg == "" {
			continue
		}
		if redact.ContainsPlaintextSecret(arg) {
			return &APIError{
				Status:  http.StatusUnprocessableEntity,
				Code:    "secret_in_runtime_config",
				Field:   "components." + compKey + ".engine_args",
				Message: fmt.Sprintf("plaintext secret detected in component %q engineArgs; use a Kubernetes Secret valueFrom reference instead", compKey),
				Hint:    "Store credentials in a Kubernetes Secret and reference them via valueFrom.",
			}
		}
		lower := strings.ToLower(arg)
		if idx := strings.Index(lower, "="); idx > 0 {
			flag := lower[:idx]
			val := strings.TrimSpace(arg[idx+1:])
			if _, sensitive := sensitiveArgFlags[flag]; sensitive && val != "" && !strings.HasPrefix(val, "[REDACTED") {
				return &APIError{
					Status:  http.StatusUnprocessableEntity,
					Code:    "secret_in_runtime_config",
					Field:   "components." + compKey + ".engine_args",
					Message: fmt.Sprintf("plaintext secret flag %q rejected in component %q engineArgs", flag, compKey),
					Hint:    "Store credentials in a Kubernetes Secret and reference them via valueFrom.",
				}
			}
			continue
		}
		if _, sensitive := sensitiveArgFlags[lower]; sensitive && i+1 < len(args) {
			nextVal := strings.TrimSpace(args[i+1])
			if nextVal != "" && !strings.HasPrefix(nextVal, "-") && !strings.HasPrefix(nextVal, "[REDACTED") {
				return &APIError{
					Status:  http.StatusUnprocessableEntity,
					Code:    "secret_in_runtime_config",
					Field:   "components." + compKey + ".engine_args",
					Message: fmt.Sprintf("plaintext secret flag %q rejected in component %q engineArgs", lower, compKey),
					Hint:    "Store credentials in a Kubernetes Secret and reference them via valueFrom.",
				}
			}
		}
	}
	return nil
}

func applyRoleRecordUpdates(rec *store.DeploymentRecord, updates map[string]roleFieldUpdate, summaryReplicas *int) {
	if summaryReplicas != nil && *summaryReplicas > 0 {
		rec.Replicas = *summaryReplicas
	}
	if len(updates) == 0 {
		return
	}
	if rec.Roles == nil {
		rec.Roles = &DeploymentRoles{}
	}
	applyOne := func(target **RoleConfig, upd roleFieldUpdate) {
		if *target == nil {
			tp := rec.TensorPar
			if tp < 1 {
				tp = 1
			}
			rep := rec.Replicas
			if rep < 1 {
				rep = 1
			}
			*target = &RoleConfig{
				Replicas:             rep,
				TensorParallelSize:   tp,
				PipelineParallelSize: 1,
				DataParallelSize:     1,
			}
		}
		if upd.replicas != nil {
			(*target).Replicas = *upd.replicas
		}
		if upd.maxLen != nil {
			(*target).MaxModelLen = *upd.maxLen
		}
		if upd.gpuUtil != nil {
			(*target).GPUMemoryUtilization = *upd.gpuUtil
		}
	}
	if upd, ok := updates["worker"]; ok {
		applyOne(&rec.Roles.Worker, upd)
	}
	if upd, ok := updates["prefill"]; ok {
		applyOne(&rec.Roles.Prefill, upd)
	}
	if upd, ok := updates["decode"]; ok {
		applyOne(&rec.Roles.Decode, upd)
	}
}

func engineTuningFlags(engine string) (maxLenFlag, gpuMemFlag string) {
	switch engine {
	case EngineSGLang:
		return "--context-length", "--mem-fraction-static"
	case EngineTRTLLM:
		return "--max-seq-len", "--kv-cache-free-gpu-memory-fraction"
	default:
		return "--max-model-len", "--gpu-memory-utilization"
	}
}

func parseIntFlag(args []string, flag string) int {
	val, ok := findFlagValue(args, flag)
	if !ok {
		return 0
	}
	n, err := strconv.Atoi(val)
	if err != nil {
		return 0
	}
	return n
}

func parseFloatFlag(args []string, flag string) float64 {
	val, ok := findFlagValue(args, flag)
	if !ok {
		return 0
	}
	f, err := strconv.ParseFloat(val, 64)
	if err != nil {
		return 0
	}
	return f
}

func findFlagValue(args []string, flag string) (string, bool) {
	prefix := flag + "="
	for i := 0; i < len(args); i++ {
		if strings.HasPrefix(args[i], prefix) {
			return strings.TrimPrefix(args[i], prefix), true
		}
		if args[i] == flag && i+1 < len(args) {
			return args[i+1], true
		}
	}
	return "", false
}

func removeFlag(args []string, flag string) []string {
	prefix := flag + "="
	out := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		if strings.HasPrefix(args[i], prefix) {
			continue
		}
		if args[i] == flag {
			if i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
				i++
			}
			continue
		}
		out = append(out, args[i])
	}
	return out
}

func upsertFlag(args []string, flag, value string) []string {
	prefix := flag + "="
	out := make([]string, 0, len(args)+2)
	replaced := false
	for i := 0; i < len(args); i++ {
		if strings.HasPrefix(args[i], prefix) {
			if !replaced {
				out = append(out, flag, value)
				replaced = true
			}
			continue
		}
		if args[i] == flag {
			if !replaced {
				out = append(out, flag, value)
				replaced = true
			}
			if i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
				i++
			}
			continue
		}
		out = append(out, args[i])
	}
	if !replaced {
		out = append(out, flag, value)
	}
	return out
}

func upsertPlainEnv(entries []map[string]any, key, value string) ([]map[string]any, bool) {
	for _, entry := range entries {
		name := strings.TrimSpace(asString(entry["name"]))
		if name != key {
			continue
		}
		if hasValueFrom(entry) {
			return entries, false
		}
		if asString(entry["value"]) == value {
			return entries, false
		}
		entry["value"] = value
		return entries, true
	}
	return append(entries, map[string]any{
		"name":  key,
		"value": value,
	}), true
}

func hasReadOnlyModelCacheMount(comp map[string]any) bool {
	ctr := getPrimaryContainer(comp)
	if ctr == nil {
		return false
	}
	mounts, ok := ctr["volumeMounts"].([]any)
	if !ok {
		return false
	}
	for _, raw := range mounts {
		m, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		if strings.TrimSpace(asString(m["name"])) != "model-cache" {
			continue
		}
		if ro, ok := m["readOnly"].(bool); ok && ro {
			return true
		}
	}
	return false
}

func isReadOnlyModelCacheEnvKey(key string) bool {
	switch strings.TrimSpace(key) {
	case "HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_MODULES_CACHE":
		return true
	default:
		return false
	}
}

func hasValueFrom(entry map[string]any) bool {
	vf, exists := entry["valueFrom"]
	return exists && vf != nil
}

func getComponentSlice(doc map[string]any) []any {
	spec, ok := doc["spec"].(map[string]any)
	if !ok {
		return nil
	}
	comps, ok := spec["components"].([]any)
	if !ok {
		return nil
	}
	return comps
}

func getPrimaryContainer(comp map[string]any) map[string]any {
	pt, ok := comp["podTemplate"].(map[string]any)
	if !ok {
		return nil
	}
	podSpec, ok := pt["spec"].(map[string]any)
	if !ok {
		return nil
	}
	ctrs, ok := podSpec["containers"].([]any)
	if !ok || len(ctrs) == 0 {
		return nil
	}
	ctr, _ := ctrs[0].(map[string]any)
	return ctr
}

func ensurePrimaryContainer(comp map[string]any) map[string]any {
	if comp == nil {
		return nil
	}
	if ctr := getPrimaryContainer(comp); ctr != nil {
		return ctr
	}
	pt, ok := comp["podTemplate"].(map[string]any)
	if !ok {
		pt = map[string]any{}
		comp["podTemplate"] = pt
	}
	podSpec, ok := pt["spec"].(map[string]any)
	if !ok {
		podSpec = map[string]any{}
		pt["spec"] = podSpec
	}
	ctr := map[string]any{"name": "main"}
	podSpec["containers"] = []any{ctr}
	return ctr
}

func extractStringSlice(raw any) []string {
	slice, ok := raw.([]any)
	if !ok || len(slice) == 0 {
		return []string{}
	}
	out := make([]string, 0, len(slice))
	for _, item := range slice {
		out = append(out, asString(item))
	}
	return out
}

func extractEnvSlice(raw any) []map[string]any {
	slice, ok := raw.([]any)
	if !ok || len(slice) == 0 {
		return []map[string]any{}
	}
	out := make([]map[string]any, 0, len(slice))
	for _, item := range slice {
		if m, ok := item.(map[string]any); ok {
			out = append(out, m)
		}
	}
	return out
}

func envMapsToAny(entries []map[string]any) []any {
	out := make([]any, len(entries))
	for i, e := range entries {
		out[i] = e
	}
	return out
}

func asString(v any) string {
	s, _ := v.(string)
	return s
}

func asInt(v any) int {
	switch n := v.(type) {
	case int:
		return n
	case int64:
		return int(n)
	case float64:
		return int(n)
	default:
		return 0
	}
}

func marshalCanonicalJSON(doc map[string]any) (string, error) {
	raw, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return "", fmt.Errorf("encode canonical manifest: %w", err)
	}
	return string(raw) + "\n", nil
}

func sortedSetKeys(set map[string]struct{}) []string {
	if len(set) == 0 {
		return []string{}
	}
	out := make([]string, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func stringSlicesEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

type diffOp struct {
	kind byte // ' ', '-', '+'
	text string
	oldN int // 1-based line number in old (0 for '+')
	newN int // 1-based line number in new (0 for '-')
}

// UnifiedDiff generates a standard unified diff between before and after using only the Go stdlib.
func UnifiedDiff(fromLabel, toLabel, before, after string) string {
	if before == after {
		return ""
	}
	oldLines := splitDiffLines(before)
	newLines := splitDiffLines(after)

	prefix := 0
	for prefix < len(oldLines) && prefix < len(newLines) && oldLines[prefix] == newLines[prefix] {
		prefix++
	}
	suffix := 0
	for suffix < len(oldLines)-prefix && suffix < len(newLines)-prefix && oldLines[len(oldLines)-1-suffix] == newLines[len(newLines)-1-suffix] {
		suffix++
	}

	ops := make([]diffOp, 0, len(oldLines)+len(newLines))
	for i := 0; i < prefix; i++ {
		ops = append(ops, diffOp{kind: ' ', text: oldLines[i], oldN: i + 1, newN: i + 1})
	}

	midOld := oldLines[prefix : len(oldLines)-suffix]
	midNew := newLines[prefix : len(newLines)-suffix]
	midOps := diffMiddle(midOld, midNew, prefix+1, prefix+1)
	ops = append(ops, midOps...)

	oldTailStart := len(oldLines) - suffix
	newTailStart := len(newLines) - suffix
	for i := 0; i < suffix; i++ {
		ops = append(ops, diffOp{
			kind: ' ',
			text: oldLines[oldTailStart+i],
			oldN: oldTailStart + i + 1,
			newN: newTailStart + i + 1,
		})
	}

	const contextLines = 3
	type hunkRange struct{ start, end int }
	var hunks []hunkRange
	for i, op := range ops {
		if op.kind == ' ' {
			continue
		}
		start := i - contextLines
		if start < 0 {
			start = 0
		}
		end := i + contextLines + 1
		if end > len(ops) {
			end = len(ops)
		}
		if len(hunks) > 0 && start <= hunks[len(hunks)-1].end {
			if end > hunks[len(hunks)-1].end {
				hunks[len(hunks)-1].end = end
			}
		} else {
			hunks = append(hunks, hunkRange{start: start, end: end})
		}
	}
	if len(hunks) == 0 {
		return ""
	}

	var b strings.Builder
	fmt.Fprintf(&b, "--- %s\n", fromLabel)
	fmt.Fprintf(&b, "+++ %s\n", toLabel)
	for _, h := range hunks {
		slice := ops[h.start:h.end]
		oldStart, newStart := 0, 0
		oldCount, newCount := 0, 0
		for _, op := range slice {
			if op.kind == ' ' || op.kind == '-' {
				if oldStart == 0 {
					oldStart = op.oldN
				}
				oldCount++
			}
			if op.kind == ' ' || op.kind == '+' {
				if newStart == 0 {
					newStart = op.newN
				}
				newCount++
			}
		}
		if oldStart == 0 && len(slice) > 0 {
			oldStart = 1
		}
		if newStart == 0 && len(slice) > 0 {
			newStart = 1
		}
		fmt.Fprintf(&b, "@@ -%d,%d +%d,%d @@\n", oldStart, oldCount, newStart, newCount)
		for _, op := range slice {
			b.WriteByte(op.kind)
			b.WriteString(op.text)
			b.WriteByte('\n')
		}
	}
	return b.String()
}

func diffMiddle(a, b []string, oldBase, newBase int) []diffOp {
	m, n := len(a), len(b)
	if m == 0 && n == 0 {
		return nil
	}
	if m*n > 2_000_000 {
		ops := make([]diffOp, 0, m+n)
		for i, line := range a {
			ops = append(ops, diffOp{kind: '-', text: line, oldN: oldBase + i})
		}
		for j, line := range b {
			ops = append(ops, diffOp{kind: '+', text: line, newN: newBase + j})
		}
		return ops
	}

	dp := make([][]int, m+1)
	for i := range dp {
		dp[i] = make([]int, n+1)
	}
	for i := m - 1; i >= 0; i-- {
		for j := n - 1; j >= 0; j-- {
			if a[i] == b[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}

	ops := make([]diffOp, 0, m+n)
	i, j := 0, 0
	for i < m && j < n {
		if a[i] == b[j] {
			ops = append(ops, diffOp{kind: ' ', text: a[i], oldN: oldBase + i, newN: newBase + j})
			i++
			j++
		} else if dp[i+1][j] >= dp[i][j+1] {
			ops = append(ops, diffOp{kind: '-', text: a[i], oldN: oldBase + i})
			i++
		} else {
			ops = append(ops, diffOp{kind: '+', text: b[j], newN: newBase + j})
			j++
		}
	}
	for ; i < m; i++ {
		ops = append(ops, diffOp{kind: '-', text: a[i], oldN: oldBase + i})
	}
	for ; j < n; j++ {
		ops = append(ops, diffOp{kind: '+', text: b[j], newN: newBase + j})
	}
	return ops
}

func splitDiffLines(s string) []string {
	if s == "" {
		return nil
	}
	s = strings.TrimSuffix(s, "\n")
	return strings.Split(s, "\n")
}

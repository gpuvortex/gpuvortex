// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package catalog

import (
	"fmt"
	"math"
	"net/http"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/store"
)

var (
	validInputTypes = map[string]struct{}{
		"text": {}, "image": {}, "audio": {}, "video": {},
	}
	validOutputTypes = map[string]struct{}{
		"text": {}, "image": {}, "audio": {}, "video": {}, "embedding": {}, "score": {},
	}
	validEngines = map[string]struct{}{
		"vllm": {}, "sglang": {}, "trtllm": {},
	}
	validPresets = map[string]struct{}{
		"dynamo-agg": {}, "dynamo-kv-router": {}, "dynamo-disagg": {}, "dynamo-wide-ep": {},
	}
)

// APIError represents a structured HTTP error returned by catalog endpoints.
type APIError struct {
	Status  int
	Code    string
	Message string
	Field   string
}

func (e *APIError) Error() string {
	return e.Message
}

// UpsertModelCatalogRequest defines the JSON payload for creating or updating a custom model catalog entry.
type UpsertModelCatalogRequest struct {
	Name            string   `json:"name"`
	RepoID          string   `json:"repoId"`
	Publisher       string   `json:"publisher"`
	Task            string   `json:"task"`
	Dtype           string   `json:"dtype"`
	WeightGiB       float64  `json:"weightGiB"`
	ContextLength   int      `json:"contextLength"`
	MaxOutputTokens int      `json:"maxOutputTokens"`
	ParametersB     float64  `json:"parametersB"`
	InputTypes      []string `json:"inputTypes"`
	OutputTypes     []string `json:"outputTypes"`
	DefaultEngine   string   `json:"defaultEngine"`
	DefaultPreset   string   `json:"defaultPreset"`
}

// validateAndNormalize validates custom model catalog fields without inheriting built-in metadata.
func validateAndNormalize(req UpsertModelCatalogRequest) (store.ModelCatalogEntry, error) {
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return store.ModelCatalogEntry{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_name",
			Field:   "name",
			Message: "name is required",
		}
	}
	repoID := strings.TrimSpace(req.RepoID)
	if repoID == "" || strings.ContainsAny(repoID, " \t\r\n") {
		return store.ModelCatalogEntry{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_repo_id",
			Field:   "repoId",
			Message: "repoId is required and must not contain whitespace",
		}
	}
	inTypes, err := normalizeModalities(req.InputTypes, validInputTypes, "inputTypes", "invalid_input_types")
	if err != nil {
		return store.ModelCatalogEntry{}, err
	}
	outTypes, err := normalizeModalities(req.OutputTypes, validOutputTypes, "outputTypes", "invalid_output_types")
	if err != nil {
		return store.ModelCatalogEntry{}, err
	}
	if req.ContextLength <= 0 {
		return store.ModelCatalogEntry{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_context_length",
			Field:   "contextLength",
			Message: "contextLength must be > 0",
		}
	}
	if req.MaxOutputTokens <= 0 || req.MaxOutputTokens > req.ContextLength {
		return store.ModelCatalogEntry{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_max_output_tokens",
			Field:   "maxOutputTokens",
			Message: "maxOutputTokens must be > 0 and <= contextLength",
		}
	}
	if math.IsNaN(req.ParametersB) || math.IsInf(req.ParametersB, 0) || req.ParametersB <= 0 {
		return store.ModelCatalogEntry{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_parameters_b",
			Field:   "parametersB",
			Message: "parametersB must be > 0",
		}
	}
	if math.IsNaN(req.WeightGiB) || math.IsInf(req.WeightGiB, 0) || req.WeightGiB < 0 {
		return store.ModelCatalogEntry{}, &APIError{
			Status:  http.StatusBadRequest,
			Code:    "invalid_weight_gib",
			Field:   "weightGiB",
			Message: "weightGiB must be >= 0",
		}
	}

	defaultEngine := strings.ToLower(strings.TrimSpace(req.DefaultEngine))
	if defaultEngine != "" {
		if _, ok := validEngines[defaultEngine]; !ok {
			return store.ModelCatalogEntry{}, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_default_engine",
				Field:   "defaultEngine",
				Message: fmt.Sprintf("unsupported defaultEngine %q", req.DefaultEngine),
			}
		}
	}
	defaultPreset := strings.ToLower(strings.TrimSpace(req.DefaultPreset))
	if defaultPreset != "" {
		if _, ok := validPresets[defaultPreset]; !ok {
			return store.ModelCatalogEntry{}, &APIError{
				Status:  http.StatusBadRequest,
				Code:    "invalid_default_preset",
				Field:   "defaultPreset",
				Message: fmt.Sprintf("unsupported defaultPreset %q", req.DefaultPreset),
			}
		}
	}

	return store.ModelCatalogEntry{
		Name:            name,
		RepoID:          repoID,
		Publisher:       strings.TrimSpace(req.Publisher),
		Task:            strings.TrimSpace(req.Task),
		Dtype:           strings.TrimSpace(req.Dtype),
		WeightGiB:       req.WeightGiB,
		ContextLength:   req.ContextLength,
		MaxOutputTokens: req.MaxOutputTokens,
		ParametersB:     req.ParametersB,
		InputTypes:      inTypes,
		OutputTypes:     outTypes,
		DefaultEngine:   defaultEngine,
		DefaultPreset:   defaultPreset,
	}, nil
}

func normalizeModalities(raw []string, allowed map[string]struct{}, field, code string) ([]string, error) {
	seen := make(map[string]struct{}, len(raw))
	out := make([]string, 0, len(raw))
	for _, item := range raw {
		val := strings.ToLower(strings.TrimSpace(item))
		if val == "" {
			continue
		}
		if _, ok := allowed[val]; !ok {
			return nil, &APIError{
				Status:  http.StatusBadRequest,
				Code:    code,
				Field:   field,
				Message: fmt.Sprintf("unsupported %s value %q", field, item),
			}
		}
		if _, dup := seen[val]; dup {
			continue
		}
		seen[val] = struct{}{}
		out = append(out, val)
	}
	if len(out) == 0 {
		return nil, &APIError{
			Status:  http.StatusBadRequest,
			Code:    code,
			Field:   field,
			Message: fmt.Sprintf("%s must contain at least one valid modality", field),
		}
	}
	return out, nil
}

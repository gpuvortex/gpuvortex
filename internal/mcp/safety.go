// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/redact"
)

const (
	// ErrCodeSecretInArgument is returned when a tool argument contains a plaintext secret.
	ErrCodeSecretInArgument = "secret_in_argument"
	// ErrCodeScopeRequired is returned when a tool belongs to a disabled MCP profile.
	ErrCodeScopeRequired = "scope_required"
)

// SafetyError describes a guardrail violation with a structured error code, field, and remediation hint.
type SafetyError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Field   string `json:"field,omitempty"`
	Hint    string `json:"hint,omitempty"`
}

func (e *SafetyError) Error() string {
	return e.Message
}

// ValidateArgumentsNoSecrets recursively inspects JSON tool arguments and rejects plaintext secrets
// or non-redacted values assigned to sensitive environment/credential keys without echoing secret values.
func ValidateArgumentsNoSecrets(raw json.RawMessage) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	var val any
	if err := json.Unmarshal(trimmed, &val); err != nil {
		return err
	}
	return scanValueForSecrets(val, "$")
}

func scanValueForSecrets(val any, path string) error {
	switch typed := val.(type) {
	case string:
		if redact.ContainsPlaintextSecret(typed) {
			return &SafetyError{
				Code:    ErrCodeSecretInArgument,
				Message: fmt.Sprintf("argument %s appears to contain a plaintext secret", path),
				Field:   path,
				Hint:    "Pass a Kubernetes Secret name reference instead of raw credentials",
			}
		}
	case []any:
		for i, item := range typed {
			if err := scanValueForSecrets(item, fmt.Sprintf("%s[%d]", path, i)); err != nil {
				return err
			}
		}
	case map[string]any:
		keys := make([]string, 0, len(typed))
		for k := range typed {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			childPath := path + "." + k
			v := typed[k]
			if s, ok := v.(string); ok {
				if redact.IsSensitiveEnvKey(k) && strings.TrimSpace(s) != "" && !strings.HasPrefix(s, "[REDACTED") {
					return &SafetyError{
						Code:    ErrCodeSecretInArgument,
						Message: fmt.Sprintf("argument %s assigns a value to sensitive key %q", childPath, k),
						Field:   childPath,
						Hint:    "Pass a Kubernetes Secret name reference instead of raw credentials",
					}
				}
			}
			if err := scanValueForSecrets(v, childPath); err != nil {
				return err
			}
		}
	}
	return nil
}

// SanitizeOutput redacts sensitive credentials from tool outputs and diagnostics.
func SanitizeOutput(s string) string {
	return redact.Sanitize(s)
}

// WrapUntrustedText marks externally sourced text (logs, events, manifests) as untrusted and redacts secrets.
func WrapUntrustedText(source, text string) map[string]any {
	return map[string]any{
		"untrustedText": true,
		"source":        strings.TrimSpace(source),
		"content":       SanitizeOutput(text),
	}
}

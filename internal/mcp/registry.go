// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
)

// Profile groups MCP tools into operator-selectable capability sets.
type Profile string

const (
	ProfileCore       Profile = "core"
	ProfileStorage    Profile = "storage"
	ProfileEstimate   Profile = "estimate"
	ProfileSimulation Profile = "simulation"
)

// IsValidProfile reports whether p is a recognized MCP profile name.
func IsValidProfile(p string) bool {
	switch Profile(strings.ToLower(strings.TrimSpace(p))) {
	case ProfileCore, ProfileStorage, ProfileEstimate, ProfileSimulation:
		return true
	default:
		return false
	}
}

// ToolHandler executes an MCP tool call with validated JSON arguments.
type ToolHandler func(ctx context.Context, args json.RawMessage) (CallToolResult, error)

// ToolDefinition binds an MCP tool specification to its gating profile and execution handler.
type ToolDefinition struct {
	Spec    ToolSpec
	Profile Profile
	Handler ToolHandler
}

// Registry is a thread-safe store of MCP tools gated by enabled profiles.
type Registry struct {
	mu              sync.RWMutex
	enabled         map[Profile]bool
	enabledProfiles []string
	tools           map[string]ToolDefinition
}

// NewRegistry creates a tool registry with the specified enabled profile names.
// When enabledProfiles is empty, the default "core" profile is enabled.
func NewRegistry(enabledProfiles []string) *Registry {
	seen := make(map[Profile]bool)
	ordered := make([]string, 0, len(enabledProfiles))
	for _, raw := range enabledProfiles {
		p := Profile(strings.ToLower(strings.TrimSpace(raw)))
		if p == "" || seen[p] {
			continue
		}
		if IsValidProfile(string(p)) {
			seen[p] = true
			ordered = append(ordered, string(p))
		}
	}
	if len(ordered) == 0 {
		seen[ProfileCore] = true
		ordered = []string{string(ProfileCore)}
	}
	return &Registry{
		enabled:         seen,
		enabledProfiles: ordered,
		tools:           make(map[string]ToolDefinition),
	}
}

// Register adds a tool definition to the registry.
func (r *Registry) Register(def ToolDefinition) error {
	name := strings.TrimSpace(def.Spec.Name)
	if name == "" {
		return errors.New("tool name is required")
	}
	if def.Handler == nil {
		return fmt.Errorf("tool %q requires a non-nil handler", name)
	}
	profile := Profile(strings.ToLower(strings.TrimSpace(string(def.Profile))))
	if !IsValidProfile(string(profile)) {
		return fmt.Errorf("tool %q has invalid profile %q", name, def.Profile)
	}
	def.Spec.Name = name
	def.Profile = profile
	if def.Spec.InputSchema == nil {
		def.Spec.InputSchema = map[string]any{
			"type":       "object",
			"properties": map[string]any{},
		}
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.tools[name]; exists {
		return fmt.Errorf("tool %q is already registered", name)
	}
	r.tools[name] = def
	return nil
}

// ListEnabled returns specifications for all registered tools whose profile is enabled, sorted by name.
func (r *Registry) ListEnabled() []ToolSpec {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]ToolSpec, 0, len(r.tools))
	for _, def := range r.tools {
		if r.enabled[def.Profile] {
			out = append(out, def.Spec)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// Lookup finds a registered tool regardless of whether its profile is enabled.
func (r *Registry) Lookup(name string) (ToolDefinition, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	def, ok := r.tools[strings.TrimSpace(name)]
	return def, ok
}

// IsProfileEnabled reports whether profile p is enabled in this registry.
func (r *Registry) IsProfileEnabled(p Profile) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.enabled[p]
}

// EnabledProfiles returns a copy of the enabled profile names.
func (r *Registry) EnabledProfiles() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]string, len(r.enabledProfiles))
	copy(out, r.enabledProfiles)
	return out
}

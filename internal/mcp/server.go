// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/cluster"
	"github.com/gpuvortex/gpuvortex/internal/deployment"
	"github.com/gpuvortex/gpuvortex/internal/estimate"
	"github.com/gpuvortex/gpuvortex/internal/evaluation"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/simulation"
	"github.com/gpuvortex/gpuvortex/internal/storage"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// BuildInfo carries build-time version metadata embedded via ldflags.
type BuildInfo struct {
	Version string
	Commit  string
}

// Options configures a stateless MCP Server instance.
type Options struct {
	Store               store.Store
	K8s                 k8s.ClusterClient
	Profiles            []string
	StoragePathPrefixes []string
	StorageNamespace    string
	PrometheusURL       string
	DeploymentOptions   deployment.Options
	Clusters            *cluster.Handler
	Deployments         *deployment.Handler
	Storage             *storage.Handler
	Estimate            *estimate.Service
	Simulation          *simulation.Handler
	Evaluation          *evaluation.Handler
	BuildInfo           BuildInfo
	Logger              *slog.Logger
}

// Server dispatches stateless MCP JSON-RPC 2.0 requests over HTTP or stdio.
type Server struct {
	registry            *Registry
	store               store.Store
	k8s                 k8s.ClusterClient
	clusters            *cluster.Handler
	deployments         *deployment.Handler
	storage             *storage.Handler
	estimate            *estimate.Service
	simulation          *simulation.Handler
	evaluation          *evaluation.Handler
	storagePathPrefixes []string
	buildInfo           BuildInfo
	logger              *slog.Logger
}

// NewServer constructs an MCP Server and registers tools across all four profiles.
func NewServer(opts Options) *Server {
	info := opts.BuildInfo
	if strings.TrimSpace(info.Version) == "" {
		info.Version = "0.3.0"
	}
	if strings.TrimSpace(info.Commit) == "" {
		info.Commit = "dev"
	}
	stgNS := strings.TrimSpace(opts.StorageNamespace)
	if stgNS == "" {
		stgNS = strings.TrimSpace(opts.DeploymentOptions.StorageNamespace)
	}
	stg := opts.Storage
	if stg == nil && opts.Store != nil && opts.K8s != nil {
		stg = storage.NewHandler(opts.Store, opts.K8s, stgNS)
	}
	clusters := opts.Clusters
	if clusters == nil && opts.Store != nil && opts.K8s != nil {
		clusters = cluster.NewHandlerWithOptions(opts.Store, opts.K8s, cluster.Options{
			StorageNamespace: stgNS,
			PrometheusURL:    opts.PrometheusURL,
			Storage:          stg,
		})
	}
	deployments := opts.Deployments
	if deployments == nil && opts.Store != nil && opts.K8s != nil {
		depOpts := opts.DeploymentOptions
		if strings.TrimSpace(depOpts.StorageNamespace) == "" {
			depOpts.StorageNamespace = opts.StorageNamespace
		}
		deployments = deployment.NewHandlerWithOptions(opts.Store, opts.K8s, depOpts)
	}
	evalH := opts.Evaluation
	if evalH == nil && opts.Store != nil {
		evalH = evaluation.NewHandler(opts.Store, evaluation.HandlerOptions{})
	}
	reg := NewRegistry(opts.Profiles)
	s := &Server{
		registry:            reg,
		store:               opts.Store,
		k8s:                 opts.K8s,
		clusters:            clusters,
		deployments:         deployments,
		storage:             stg,
		estimate:            opts.Estimate,
		simulation:          opts.Simulation,
		evaluation:          evalH,
		storagePathPrefixes: normalizeStoragePrefixes(opts.StoragePathPrefixes),
		buildInfo:           info,
		logger:              opts.Logger,
	}
	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileCore,
		Spec: ToolSpec{
			Name:        "server_info",
			Description: "Return GPUVortex server version, commit, and enabled MCP profiles.",
			InputSchema: map[string]any{
				"type":                 "object",
				"properties":           map[string]any{},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Server Info",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: func(_ context.Context, _ json.RawMessage) (CallToolResult, error) {
			return ToolResultJSON(map[string]any{
				"product":  "gpuvortex",
				"version":  s.buildInfo.Version,
				"commit":   s.buildInfo.Commit,
				"profiles": s.registry.EnabledProfiles(),
			}), nil
		},
	})
	s.registerClusterTools()
	s.registerDeploymentTools()
	s.registerStorageTools()
	s.registerEstimateTools()
	s.registerSimulationTools()
	return s
}

// Registry returns the server's tool registry.
func (s *Server) Registry() *Registry {
	return s.registry
}

// HandleRequest processes a single JSON-RPC 2.0 request and returns nil for notifications.
func (s *Server) HandleRequest(ctx context.Context, req Request) *Response {
	if req.JSONRPC != JSONRPCVersion || strings.TrimSpace(req.Method) == "" {
		return newErrorResponse(req.ID, ErrCodeInvalidRequest, "invalid JSON-RPC 2.0 request", nil)
	}

	switch req.Method {
	case "initialize":
		var params InitializeParams
		if len(bytes.TrimSpace(req.Params)) > 0 {
			if err := json.Unmarshal(req.Params, &params); err != nil {
				return newErrorResponse(req.ID, ErrCodeInvalidParams, "invalid initialize params", nil)
			}
		}
		return newResultResponse(req.ID, InitializeResult{
			ProtocolVersion: negotiateProtocolVersion(params.ProtocolVersion),
			Capabilities: ServerCapabilities{
				Tools: &ToolsCapability{ListChanged: false},
			},
			ServerInfo: EntityInfo{
				Name:    "gpuvortex",
				Version: s.buildInfo.Version,
			},
		})

	case "notifications/initialized":
		if req.IsNotification() || bytes.Equal(bytes.TrimSpace(req.ID), []byte("null")) {
			return nil
		}
		return newResultResponse(req.ID, map[string]any{})

	case "ping":
		return newResultResponse(req.ID, map[string]any{})

	case "tools/list":
		return newResultResponse(req.ID, ListToolsResult{
			Tools: s.registry.ListEnabled(),
		})

	case "tools/call":
		return s.handleToolCall(ctx, req)

	default:
		if strings.HasPrefix(req.Method, "notifications/") && req.IsNotification() {
			return nil
		}
		if req.IsNotification() {
			return nil
		}
		return newErrorResponse(req.ID, ErrCodeMethodNotFound, fmt.Sprintf("method %q not found", req.Method), nil)
	}
}

func (s *Server) handleToolCall(ctx context.Context, req Request) *Response {
	var params CallToolParams
	if err := json.Unmarshal(req.Params, &params); err != nil {
		return newErrorResponse(req.ID, ErrCodeInvalidParams, "invalid tools/call params", nil)
	}
	name := strings.TrimSpace(params.Name)
	if name == "" {
		return newErrorResponse(req.ID, ErrCodeInvalidParams, "tool name is required", nil)
	}

	def, ok := s.registry.Lookup(name)
	if !ok {
		return newErrorResponse(req.ID, ErrCodeInvalidParams, fmt.Sprintf("unknown tool %q", name), nil)
	}

	if err := ValidateArgumentsNoSecrets(params.Arguments); err != nil {
		var se *SafetyError
		if errors.As(err, &se) {
			return newResultResponse(req.ID, ToolErrorResultWithField(se.Code, se.Message, se.Field, se.Hint))
		}
		return newErrorResponse(req.ID, ErrCodeInvalidParams, "invalid tool arguments", nil)
	}

	if !s.registry.IsProfileEnabled(def.Profile) {
		msg := fmt.Sprintf("tool %q requires MCP profile %q which is not enabled", def.Spec.Name, def.Profile)
		hint := fmt.Sprintf("Enable profile %q via GPUVORTEX_MCP_PROFILES", def.Profile)
		return newResultResponse(req.ID, ToolErrorResultWithField(ErrCodeScopeRequired, msg, "profile", hint))
	}

	res, err := def.Handler(ctx, params.Arguments)
	if err != nil {
		return newResultResponse(req.ID, ToolErrorResult("tool_error", err.Error(), ""))
	}
	if res.Content == nil {
		res.Content = []TextContent{}
	}
	for i := range res.Content {
		res.Content[i].Text = SanitizeOutput(res.Content[i].Text)
	}
	return newResultResponse(req.ID, res)
}

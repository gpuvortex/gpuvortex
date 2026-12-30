// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/auth"
	"github.com/gpuvortex/gpuvortex/internal/catalog"
	"github.com/gpuvortex/gpuvortex/internal/cluster"
	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/deployment"
	"github.com/gpuvortex/gpuvortex/internal/estimate"
	"github.com/gpuvortex/gpuvortex/internal/evaluation"
	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/mcp"
	"github.com/gpuvortex/gpuvortex/internal/simulation"
	"github.com/gpuvortex/gpuvortex/internal/storage"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
)

// RouterOptions configures optional build metadata and MCP server wiring.
type RouterOptions struct {
	Version   string
	Commit    string
	MCPServer *mcp.Server
}

// NewRouter constructs the HTTP handler tree for GPUVortex with default options.
func NewRouter(
	cfg config.Config,
	authSvc *auth.Service,
	st store.Store,
	k8sClient k8s.ClusterClient,
	logger *slog.Logger,
) http.Handler {
	return NewRouterWithOptions(cfg, authSvc, st, k8sClient, logger, RouterOptions{})
}

// NewRouterWithOptions constructs the HTTP handler tree for GPUVortex with build and MCP options.
func NewRouterWithOptions(
	cfg config.Config,
	authSvc *auth.Service,
	st store.Store,
	k8sClient k8s.ClusterClient,
	logger *slog.Logger,
	opts RouterOptions,
) http.Handler {
	if authSvc != nil && !authSvc.HasStore() && st != nil {
		authSvc = authSvc.WithStore(st)
	}
	storageHandler := storage.NewHandler(st, k8sClient, cfg.StorageNamespace)
	catalogHandler := catalog.NewHandler(st)
	clusters := cluster.NewHandlerWithOptions(st, k8sClient, cluster.Options{
		StorageNamespace: cfg.StorageNamespace,
		PrometheusURL:    cfg.PrometheusURL,
		Storage:          storageHandler,
	})
	depOpts := deployment.Options{
		NamespacePrefix:   cfg.NamespacePrefix,
		PoolMode:          cfg.NamespacePoolMode,
		PoolPrefix:        cfg.NamespacePoolPrefix,
		StorageNamespace:  cfg.StorageNamespace,
		InstanceID:        cfg.InstanceID,
		DeleteSyncTimeout: time.Duration(cfg.DeleteSyncTimeoutSeconds) * time.Second,
	}
	deployments := deployment.NewHandlerWithOptions(st, k8sClient, depOpts)
	telemetryHandler := telemetry.NewHandler(st, k8sClient, cfg.PrometheusURL)

	estimateProvider := estimate.NewProviderFromConfig(cfg)
	estimateSvc := estimate.NewService(estimateProvider, st, estimate.ServiceOptions{
		Mode:           cfg.AISimulateMode,
		MaxConcurrency: cfg.AISimulateMaxConcurrency,
		Timeout:        time.Duration(cfg.AISimulateTimeoutSeconds) * time.Second,
	})
	estimateHandler := estimate.NewHandler(estimateSvc)

	simTimeoutSec := cfg.SimulationStartupTimeoutSeconds
	if simTimeoutSec < config.MinSimulationStartupTimeoutSeconds {
		simTimeoutSec = config.DefaultSimulationStartupTimeoutSeconds
	}
	var simRunner simulation.Runner
	switch strings.ToLower(strings.TrimSpace(cfg.SimulationMode)) {
	case config.SimulationModeInCluster:
		simRunner = simulation.NewInClusterRunner(st, k8sClient, simulation.InClusterOptions{
			AIPerfImage:           cfg.AIPerfImage,
			DefaultStartupTimeout: time.Duration(simTimeoutSec) * time.Second,
			DataDir:               cfg.SimulationDataDir,
		})
	default:
		simRunner = simulation.NewStubRunner(st)
	}
	simHandler := simulation.NewHandler(st, k8sClient, simRunner, simulation.HandlerOptions{
		DefaultStartupTimeoutSeconds: simTimeoutSec,
		DataDir:                      cfg.SimulationDataDir,
		PrometheusURL:                cfg.PrometheusURL,
		SimulationMode:               cfg.SimulationMode,
	})
	evalHandler := evaluation.NewHandler(st, evaluation.HandlerOptions{
		PrometheusURL: cfg.PrometheusURL,
	})

	mcpSrv := opts.MCPServer
	if mcpSrv == nil {
		mcpSrv = mcp.NewServer(mcp.Options{
			Store:               st,
			K8s:                 k8sClient,
			Profiles:            cfg.MCPProfiles,
			StoragePathPrefixes: cfg.MCPStoragePathPrefixes,
			StorageNamespace:    cfg.StorageNamespace,
			PrometheusURL:       cfg.PrometheusURL,
			DeploymentOptions:   depOpts,
			Clusters:            clusters,
			Deployments:         deployments,
			Storage:             storageHandler,
			Estimate:            estimateSvc,
			Simulation:          simHandler,
			Evaluation:          evalHandler,
			BuildInfo: mcp.BuildInfo{
				Version: opts.Version,
				Commit:  opts.Commit,
			},
			Logger: logger,
		})
	}

	protected := http.NewServeMux()
	protected.HandleFunc("GET /api/v1/auth/session", authSvc.HandleSession)
	protected.Handle("GET /api/v1/auth/tokens", authSvc.RequireSessionAdmin(http.HandlerFunc(authSvc.HandleListAPITokens)))
	protected.Handle("POST /api/v1/auth/tokens", authSvc.RequireSessionAdmin(http.HandlerFunc(authSvc.HandleCreateAPIToken)))
	protected.Handle("DELETE /api/v1/auth/tokens/{id}", authSvc.RequireSessionAdmin(http.HandlerFunc(authSvc.HandleRevokeAPIToken)))

	protected.HandleFunc("GET /api/v1/clusters", clusters.List)
	protected.HandleFunc("POST /api/v1/clusters", clusters.Create)
	protected.HandleFunc("POST /api/v1/clusters/probe", clusters.Probe)
	protected.HandleFunc("GET /api/v1/clusters/{id}", clusters.Get)
	protected.HandleFunc("DELETE /api/v1/clusters/{id}", clusters.Delete)
	protected.HandleFunc("GET /api/v1/clusters/{id}/dynamo", clusters.DynamoStatus)
	protected.HandleFunc("GET /api/v1/clusters/{id}/nodes", clusters.Nodes)
	protected.HandleFunc("POST /api/v1/clusters/{id}/placement-probe", clusters.PlacementProbe)

	protected.HandleFunc("POST /api/v1/capacity/estimate", deployments.EstimateCapacity)

	protected.HandleFunc("GET /api/v1/estimate/status", estimateHandler.Status)
	protected.HandleFunc("POST /api/v1/estimate/support", estimateHandler.Support)
	protected.HandleFunc("POST /api/v1/estimate/replay", estimateHandler.Replay)
	protected.HandleFunc("POST /api/v1/estimate/recommend", estimateHandler.Recommend)
	protected.HandleFunc("GET /api/v1/estimate/runs", estimateHandler.ListRuns)
	protected.HandleFunc("GET /api/v1/estimate/runs/{id}", estimateHandler.GetRun)

	protected.HandleFunc("GET /api/v1/deployments", deployments.List)
	protected.HandleFunc("POST /api/v1/deployments", deployments.Create)
	protected.HandleFunc("POST /api/v1/deployments/preview", deployments.Preview)
	protected.HandleFunc("POST /api/v1/deployments/plan", deployments.Plan)
	protected.HandleFunc("GET /api/v1/deployments/orphans", deployments.ListOrphans)
	protected.HandleFunc("POST /api/v1/deployments/orphans/clean", deployments.CleanOrphans)
	protected.HandleFunc("GET /api/v1/deployments/{id}/status", deployments.Status)
	protected.HandleFunc("GET /api/v1/deployments/{id}/runtime-config", deployments.GetRuntimeConfig)
	protected.HandleFunc("PATCH /api/v1/deployments/{id}/runtime-config", deployments.PatchRuntimeConfig)
	protected.HandleFunc("GET /api/v1/deployments/{id}/diagnose", deployments.Diagnose)
	protected.HandleFunc("GET /api/v1/deployments/{id}/logs", deployments.Logs)
	protected.HandleFunc("DELETE /api/v1/deployments/{id}", deployments.Delete)

	protected.HandleFunc("GET /api/v1/storage/volumes", storageHandler.ListVolumes)
	protected.HandleFunc("POST /api/v1/storage/volumes", storageHandler.CreateVolume)
	protected.HandleFunc("POST /api/v1/storage/volumes/{id}/scan", storageHandler.ScanVolume)
	protected.HandleFunc("DELETE /api/v1/storage/volumes/{id}", storageHandler.DeleteVolume)
	protected.HandleFunc("GET /api/v1/storage/models", storageHandler.ListModels)
	protected.HandleFunc("POST /api/v1/storage/models", storageHandler.CreateModel)
	protected.HandleFunc("DELETE /api/v1/storage/models/{id}", storageHandler.DeleteModel)

	protected.HandleFunc("GET /api/v1/catalog/models", catalogHandler.List)
	protected.HandleFunc("POST /api/v1/catalog/models", catalogHandler.Create)
	protected.HandleFunc("PUT /api/v1/catalog/models/{id}", catalogHandler.Update)
	protected.HandleFunc("DELETE /api/v1/catalog/models/{id}", catalogHandler.Delete)

	protected.HandleFunc("GET /api/v1/telemetry/overview", telemetryHandler.Overview)

	protected.HandleFunc("GET /api/v1/traces", simHandler.ListTraces)
	protected.HandleFunc("POST /api/v1/simulations", simHandler.Create)
	protected.HandleFunc("GET /api/v1/simulations", simHandler.List)
	protected.HandleFunc("GET /api/v1/simulations/{id}", simHandler.Get)
	protected.HandleFunc("GET /api/v1/simulations/{id}/telemetry/live", simHandler.TelemetryLive)
	protected.HandleFunc("GET /api/v1/simulations/{id}/telemetry/post", simHandler.TelemetryPost)
	protected.HandleFunc("GET /api/v1/simulations/{id}/forensics", simHandler.Forensics)
	protected.HandleFunc("GET /api/v1/simulations/{id}/report.html", simHandler.ReportHTML)
	protected.HandleFunc("POST /api/v1/simulations/{id}/stop", simHandler.Stop)
	protected.HandleFunc("DELETE /api/v1/simulations/{id}", simHandler.Delete)
	protected.HandleFunc("POST /api/v1/evaluations/compare", evalHandler.Compare)

	// Route /api/v1/deployments/plans* on a separate mux because plans/{id} conflicts
	// with {id}/status, {id}/runtime-config, {id}/diagnose, and {id}/logs in Go 1.22+ ServeMux.
	planMux := http.NewServeMux()
	planMux.HandleFunc("GET /api/v1/deployments/plans", deployments.ListPlans)
	planMux.HandleFunc("GET /api/v1/deployments/plans/{id}", deployments.GetPlan)

	protectedHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/v1/deployments/plans" || strings.HasPrefix(r.URL.Path, "/api/v1/deployments/plans/") {
			planMux.ServeHTTP(w, r)
			return
		}
		protected.ServeHTTP(w, r)
	})

	root := http.NewServeMux()
	root.HandleFunc("GET /api/v1/health", func(w http.ResponseWriter, _ *http.Request) {
		httpx.WriteJSON(w, http.StatusOK, map[string]string{
			"status":  "ok",
			"product": "gpuvortex",
		})
	})
	root.HandleFunc("POST /api/v1/auth/login", authSvc.HandleLogin)
	root.Handle("/api/v1/", authSvc.RequireAdmin(protectedHandler))
	root.Handle("/api/mcp", authSvc.RequireAdmin(mcpSrv.HTTPHandler()))

	if cfg.StaticDir != "" {
		root.Handle("/", spaHandler(cfg.StaticDir))
	}

	return logRequests(logger, withCORS(cfg.CORSOrigins, root))
}

func spaHandler(staticDir string) http.Handler {
	fsHandler := http.FileServer(http.Dir(staticDir))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			httpx.WriteError(w, http.StatusNotFound, "not_found", "endpoint not found")
			return
		}
		target := filepath.Join(staticDir, filepath.Clean(r.URL.Path))
		if info, err := os.Stat(target); err == nil && !info.IsDir() {
			fsHandler.ServeHTTP(w, r)
			return
		}
		http.ServeFile(w, r, filepath.Join(staticDir, "index.html"))
	})
}

func withCORS(allowedOrigins []string, next http.Handler) http.Handler {
	allowAll := len(allowedOrigins) == 0
	allowedSet := make(map[string]struct{}, len(allowedOrigins))
	for _, raw := range allowedOrigins {
		origin := strings.TrimRight(strings.TrimSpace(raw), "/")
		if origin == "" || origin == "*" {
			continue
		}
		allowedSet[origin] = struct{}{}
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if allowAll {
			w.Header().Set("Access-Control-Allow-Origin", "*")
			w.Header().Set("Access-Control-Allow-Headers", "Authorization, Content-Type, Accept, MCP-Protocol-Version")
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
			if r.Method == http.MethodOptions {
				w.WriteHeader(http.StatusNoContent)
				return
			}
			next.ServeHTTP(w, r)
			return
		}

		w.Header().Add("Vary", "Origin")
		origin := r.Header.Get("Origin")
		_, originAllowed := allowedSet[origin]
		if origin != "" && originAllowed {
			w.Header().Set("Access-Control-Allow-Origin", origin)
			w.Header().Set("Access-Control-Allow-Headers", "Authorization, Content-Type, Accept, MCP-Protocol-Version")
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
		}
		if r.Method == http.MethodOptions {
			if origin != "" && !originAllowed {
				w.WriteHeader(http.StatusForbidden)
				return
			}
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func logRequests(logger *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if logger != nil && !strings.HasPrefix(r.URL.Path, "/assets/") {
			logger.Info("http_request", "method", r.Method, "path", r.URL.Path)
		}
		next.ServeHTTP(w, r)
	})
}

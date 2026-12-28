// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/auth"
	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/deployment"
	"github.com/gpuvortex/gpuvortex/internal/estimate"
	"github.com/gpuvortex/gpuvortex/internal/evaluation"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/mcp"
	"github.com/gpuvortex/gpuvortex/internal/server"
	"github.com/gpuvortex/gpuvortex/internal/simulation"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

var (
	version = "0.2.0"
	commit  = "dev"
)

type configError struct {
	err error
}

func (e configError) Error() string {
	return e.err.Error()
}

func (e configError) Unwrap() error {
	return e.err
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if len(os.Args) > 1 && os.Args[1] == "mcp" {
		if err := runMCPStdio(ctx, os.Args[2:], os.Stdin, os.Stdout, os.Stderr); err != nil {
			var cfgErr configError
			if errors.As(err, &cfgErr) {
				os.Exit(2)
			}
			os.Exit(1)
		}
		return
	}

	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	cfg, err := config.LoadFromArgs(os.Args[1:])
	if err != nil {
		logger.Error("invalid_configuration", "error", err)
		os.Exit(2)
	}
	if cfg.UsingDefaultPass {
		logger.Warn("using default development admin password; set GPUVORTEX_ADMIN_PASSWORD in production")
	}

	st, err := openStore(ctx, cfg)
	if err != nil {
		logger.Error("sqlite_init_failed", "path", cfg.SQLitePath, "error", err)
		os.Exit(1)
	}
	defer func() {
		if err := st.Close(); err != nil {
			logger.Warn("store_close_failed", "error", err)
		}
	}()

	k8sClient := newClusterClient(cfg)
	authSvc := auth.NewServiceWithStore(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret, st)
	handler := server.NewRouterWithOptions(cfg, authSvc, st, k8sClient, logger, server.RouterOptions{
		Version: version,
		Commit:  commit,
	})

	srv := &http.Server{
		Addr:              cfg.Addr,
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		logger.Info("gpuvortex_starting",
			"addr", cfg.Addr,
			"version", version,
			"commit", commit,
			"k8sMode", cfg.K8sMode,
			"storeMode", cfg.StoreMode,
			"simulationMode", cfg.SimulationMode,
			"namespacePrefix", cfg.NamespacePrefix,
			"namespacePoolMode", cfg.NamespacePoolMode,
			"namespacePoolPrefix", cfg.NamespacePoolPrefix,
			"instanceId", cfg.InstanceID,
			"storageNamespace", cfg.StorageNamespace,
			"aisimulateMode", cfg.AISimulateMode,
			"mcpProfiles", cfg.MCPProfiles,
		)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			logger.Error("server_failed", "error", err)
			os.Exit(1)
		}
	}()

	<-ctx.Done()
	logger.Info("gpuvortex_shutting_down")
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = srv.Shutdown(shutdownCtx)
}

func runMCPStdio(ctx context.Context, args []string, in io.Reader, out, errOut io.Writer) error {
	logger := slog.New(slog.NewTextHandler(errOut, &slog.HandlerOptions{Level: slog.LevelInfo}))
	cfg, err := config.LoadFromArgs(args)
	if err != nil {
		logger.Error("invalid_configuration", "error", err)
		return configError{err: err}
	}

	st, err := openStore(ctx, cfg)
	if err != nil {
		logger.Error("sqlite_init_failed", "path", cfg.SQLitePath, "error", err)
		return err
	}
	defer func() {
		if err := st.Close(); err != nil {
			logger.Warn("store_close_failed", "error", err)
		}
	}()

	k8sClient := newClusterClient(cfg)
	estimateProvider := estimate.NewProviderFromConfig(cfg)
	estimateSvc := estimate.NewService(estimateProvider, st, estimate.ServiceOptions{
		Mode:           cfg.AISimulateMode,
		MaxConcurrency: cfg.AISimulateMaxConcurrency,
		Timeout:        time.Duration(cfg.AISimulateTimeoutSeconds) * time.Second,
	})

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

	mcpSrv := mcp.NewServer(mcp.Options{
		Store:               st,
		K8s:                 k8sClient,
		Profiles:            cfg.MCPProfiles,
		StoragePathPrefixes: cfg.MCPStoragePathPrefixes,
		StorageNamespace:    cfg.StorageNamespace,
		PrometheusURL:       cfg.PrometheusURL,
		DeploymentOptions: deployment.Options{
			NamespacePrefix:   cfg.NamespacePrefix,
			PoolMode:          cfg.NamespacePoolMode,
			PoolPrefix:        cfg.NamespacePoolPrefix,
			StorageNamespace:  cfg.StorageNamespace,
			InstanceID:        cfg.InstanceID,
			DeleteSyncTimeout: time.Duration(cfg.DeleteSyncTimeoutSeconds) * time.Second,
		},
		Estimate:   estimateSvc,
		Simulation: simHandler,
		Evaluation: evalHandler,
		BuildInfo: mcp.BuildInfo{
			Version: version,
			Commit:  commit,
		},
		Logger: logger,
	})
	return mcpSrv.ServeStdio(ctx, in, out)
}

func openStore(ctx context.Context, cfg config.Config) (store.Store, error) {
	if cfg.StoreMode == config.StoreModeSQLite {
		return store.NewSQLiteStore(ctx, cfg.SQLitePath)
	}
	return store.NewMemoryStore(), nil
}

func newClusterClient(cfg config.Config) k8s.ClusterClient {
	if cfg.K8sMode == config.K8sModeKube {
		kc := k8s.NewKubeClient(cfg.Kubeconfig, cfg.NamespacePrefix, cfg.StorageNamespace)
		kc.SetNamespacePoolPrefix(cfg.NamespacePoolPrefix)
		return kc
	}
	return k8s.NewStubClient()
}

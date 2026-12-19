// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/auth"
	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/server"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func main() {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	cfg, err := config.LoadFromArgs(os.Args[1:])
	if err != nil {
		logger.Error("invalid_configuration", "error", err)
		os.Exit(2)
	}
	if cfg.UsingDefaultPass {
		logger.Warn("using default development admin password; set GPUVORTEX_ADMIN_PASSWORD in production")
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	var st store.Store
	switch cfg.StoreMode {
	case config.StoreModeSQLite:
		sqliteStore, err := store.NewSQLiteStore(ctx, cfg.SQLitePath)
		if err != nil {
			logger.Error("sqlite_init_failed", "path", cfg.SQLitePath, "error", err)
			os.Exit(1)
		}
		st = sqliteStore
	default:
		st = store.NewMemoryStore()
	}
	defer func() {
		if err := st.Close(); err != nil {
			logger.Warn("store_close_failed", "error", err)
		}
	}()

	var k8sClient k8s.ClusterClient
	switch cfg.K8sMode {
	case config.K8sModeKube:
		kc := k8s.NewKubeClient(cfg.Kubeconfig, cfg.NamespacePrefix, cfg.StorageNamespace)
		kc.SetNamespacePoolPrefix(cfg.NamespacePoolPrefix)
		k8sClient = kc
	default:
		k8sClient = k8s.NewStubClient()
	}

	authSvc := auth.NewService(cfg.AdminUsername, cfg.AdminPassword, cfg.SessionSecret)
	handler := server.NewRouter(cfg, authSvc, st, k8sClient, logger)

	srv := &http.Server{
		Addr:              cfg.Addr,
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		logger.Info("gpuvortex_starting",
			"addr", cfg.Addr,
			"k8sMode", cfg.K8sMode,
			"storeMode", cfg.StoreMode,
			"simulationMode", cfg.SimulationMode,
			"namespacePrefix", cfg.NamespacePrefix,
			"namespacePoolMode", cfg.NamespacePoolMode,
			"namespacePoolPrefix", cfg.NamespacePoolPrefix,
			"instanceId", cfg.InstanceID,
			"storageNamespace", cfg.StorageNamespace,
			"aisimulateMode", cfg.AISimulateMode,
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

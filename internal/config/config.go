// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package config

import (
	"crypto/rand"
	"encoding/hex"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
)

const (
	K8sModeStub = "stub"
	K8sModeKube = "kube"

	StoreModeMemory = "memory"
	StoreModeSQLite = "sqlite"
)

// Config holds runtime settings loaded from GPUVORTEX_* environment variables and CLI flags.
type Config struct {
	Addr             string
	AdminUsername    string
	AdminPassword    string
	UsingDefaultPass bool
	SessionSecret    []byte
	NamespacePrefix  string
	StorageNamespace string
	StaticDir        string
	K8sMode          string
	Kubeconfig       string
	StoreMode        string
	SQLitePath       string
}

// Load reads Config from the process environment with safe development defaults.
func Load() Config {
	adminPass := os.Getenv("GPUVORTEX_ADMIN_PASSWORD")
	usingDefault := false
	if adminPass == "" {
		adminPass = "admin"
		usingDefault = true
	}

	secretRaw := os.Getenv("GPUVORTEX_SESSION_SECRET")
	var secret []byte
	if secretRaw != "" {
		secret = []byte(secretRaw)
	} else {
		buf := make([]byte, 32)
		_, _ = rand.Read(buf)
		secret = []byte(hex.EncodeToString(buf))
	}

	sqlitePath := strings.TrimSpace(os.Getenv("GPUVORTEX_SQLITE_PATH"))
	storeMode := strings.ToLower(strings.TrimSpace(os.Getenv("GPUVORTEX_STORE_MODE")))
	if storeMode == "" {
		if sqlitePath != "" {
			storeMode = StoreModeSQLite
		} else {
			storeMode = StoreModeMemory
		}
	}
	if storeMode == StoreModeSQLite && sqlitePath == "" {
		sqlitePath = "gpuvortex.db"
	}

	k8sMode := strings.ToLower(strings.TrimSpace(envOr("GPUVORTEX_K8S_MODE", K8sModeStub)))
	kubeconfig := strings.TrimSpace(os.Getenv("GPUVORTEX_KUBECONFIG"))
	if kubeconfig == "" {
		kubeconfig = strings.TrimSpace(os.Getenv("KUBECONFIG"))
	}

	return Config{
		Addr:             envOr("GPUVORTEX_ADDR", ":8080"),
		AdminUsername:    envOr("GPUVORTEX_ADMIN_USERNAME", "admin"),
		AdminPassword:    adminPass,
		UsingDefaultPass: usingDefault,
		SessionSecret:    secret,
		NamespacePrefix:  envOr("GPUVORTEX_NAMESPACE_PREFIX", "gpuvortex-run-"),
		StorageNamespace: envOr("GPUVORTEX_STORAGE_NAMESPACE", "gpuvortex-storage"),
		StaticDir:        os.Getenv("GPUVORTEX_STATIC_DIR"),
		K8sMode:          k8sMode,
		Kubeconfig:       kubeconfig,
		StoreMode:        storeMode,
		SQLitePath:       sqlitePath,
	}
}

// LoadFromArgs loads environment configuration and applies CLI flag overrides.
func LoadFromArgs(args []string) (Config, error) {
	cfg := Load()
	fs := flag.NewFlagSet("gpuvortex", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	fs.StringVar(&cfg.Addr, "addr", cfg.Addr, "HTTP listen address")
	fs.StringVar(&cfg.AdminUsername, "admin-username", cfg.AdminUsername, "Administrator username")
	fs.StringVar(&cfg.AdminPassword, "admin-password", cfg.AdminPassword, "Administrator password")
	fs.StringVar(&cfg.NamespacePrefix, "namespace-prefix", cfg.NamespacePrefix, "Workload namespace prefix")
	fs.StringVar(&cfg.StorageNamespace, "storage-namespace", cfg.StorageNamespace, "Storage namespace")
	fs.StringVar(&cfg.StaticDir, "static-dir", cfg.StaticDir, "Built frontend static directory")
	fs.StringVar(&cfg.K8sMode, "k8s-mode", cfg.K8sMode, "Kubernetes client mode: stub or kube")
	fs.StringVar(&cfg.Kubeconfig, "kubeconfig", cfg.Kubeconfig, "Path to kubeconfig file")
	fs.StringVar(&cfg.StoreMode, "store-mode", cfg.StoreMode, "Persistence backend: memory or sqlite")
	fs.StringVar(&cfg.SQLitePath, "sqlite-path", cfg.SQLitePath, "SQLite database file path")

	if err := fs.Parse(args); err != nil {
		return Config{}, err
	}

	// Re-evaluate default password warning if password was overridden via flag.
	if os.Getenv("GPUVORTEX_ADMIN_PASSWORD") == "" && cfg.AdminPassword != "admin" {
		cfg.UsingDefaultPass = false
	}

	cfg.K8sMode = strings.ToLower(strings.TrimSpace(cfg.K8sMode))
	switch cfg.K8sMode {
	case K8sModeStub, K8sModeKube:
	default:
		return Config{}, fmt.Errorf("unsupported k8s mode %q (expected %q or %q)", cfg.K8sMode, K8sModeStub, K8sModeKube)
	}

	cfg.StoreMode = strings.ToLower(strings.TrimSpace(cfg.StoreMode))
	switch cfg.StoreMode {
	case StoreModeMemory:
	case StoreModeSQLite:
		if strings.TrimSpace(cfg.SQLitePath) == "" {
			cfg.SQLitePath = "gpuvortex.db"
		}
	default:
		return Config{}, fmt.Errorf("unsupported store mode %q (expected %q or %q)", cfg.StoreMode, StoreModeMemory, StoreModeSQLite)
	}

	return cfg, nil
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package config

import "testing"

func TestLoadDefaultsAndFlags(t *testing.T) {
	t.Setenv("GPUVORTEX_K8S_MODE", "")
	t.Setenv("GPUVORTEX_STORE_MODE", "")
	t.Setenv("GPUVORTEX_SQLITE_PATH", "")
	t.Setenv("GPUVORTEX_KUBECONFIG", "")
	t.Setenv("KUBECONFIG", "")
	t.Setenv("GPUVORTEX_NAMESPACE_POOL_MODE", "")
	t.Setenv("GPUVORTEX_NAMESPACE_POOL_PREFIX", "")
	t.Setenv("GPUVORTEX_INSTANCE_ID", "")
	t.Setenv("GPUVORTEX_PROMETHEUS_URL", "")
	t.Setenv("GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS", "")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs defaults: %v", err)
	}
	if cfg.K8sMode != K8sModeStub || cfg.StoreMode != StoreModeMemory {
		t.Fatalf("unexpected default modes: k8s=%q store=%q", cfg.K8sMode, cfg.StoreMode)
	}
	if cfg.NamespacePoolMode != NamespacePoolModeDynamic || cfg.NamespacePoolPrefix != DefaultNamespacePoolPrefix {
		t.Fatalf("unexpected default pool settings: mode=%q prefix=%q", cfg.NamespacePoolMode, cfg.NamespacePoolPrefix)
	}
	if cfg.InstanceID == "" {
		t.Fatal("expected non-empty default InstanceID")
	}
	if cfg.PrometheusURL != "" || cfg.DeleteSyncTimeoutSeconds != DefaultDeleteSyncTimeoutSeconds {
		t.Fatalf("unexpected default telemetry/delete settings: prom=%q timeout=%d", cfg.PrometheusURL, cfg.DeleteSyncTimeoutSeconds)
	}

	cfg, err = LoadFromArgs([]string{
		"--k8s-mode=kube",
		"--kubeconfig=/tmp/kube.yaml",
		"--store-mode=sqlite",
		"--sqlite-path=/var/lib/gpuvortex/state.db",
		"--namespace-pool-mode=pool",
		"--namespace-pool-prefix=custom-pool-",
		"--instance-id=ctrl-a",
		"--prometheus-url=http://prom.monitoring.svc:9090/",
		"--delete-sync-timeout-seconds=60",
	})
	if err != nil {
		t.Fatalf("LoadFromArgs flags: %v", err)
	}
	if cfg.K8sMode != K8sModeKube || cfg.Kubeconfig != "/tmp/kube.yaml" {
		t.Fatalf("unexpected k8s flag override: %+v", cfg)
	}
	if cfg.StoreMode != StoreModeSQLite || cfg.SQLitePath != "/var/lib/gpuvortex/state.db" {
		t.Fatalf("unexpected store flag override: %+v", cfg)
	}
	if cfg.NamespacePoolMode != NamespacePoolModePool || cfg.NamespacePoolPrefix != "custom-pool-" || cfg.InstanceID != "ctrl-a" {
		t.Fatalf("unexpected pool flag override: %+v", cfg)
	}
	if cfg.PrometheusURL != "http://prom.monitoring.svc:9090" || cfg.DeleteSyncTimeoutSeconds != 60 {
		t.Fatalf("unexpected prom/delete flag override: %+v", cfg)
	}
}

func TestLoadPoolAndTelemetryEnvValidation(t *testing.T) {
	t.Setenv("GPUVORTEX_NAMESPACE_POOL_MODE", "POOL")
	t.Setenv("GPUVORTEX_NAMESPACE_POOL_PREFIX", "gv-slot-")
	t.Setenv("GPUVORTEX_INSTANCE_ID", "instance-01")
	t.Setenv("GPUVORTEX_PROMETHEUS_URL", "https://prom.example.com/")
	t.Setenv("GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS", "30")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs env: %v", err)
	}
	if cfg.NamespacePoolMode != NamespacePoolModePool || cfg.NamespacePoolPrefix != "gv-slot-" || cfg.InstanceID != "instance-01" {
		t.Fatalf("unexpected env pool config: %+v", cfg)
	}
	if cfg.PrometheusURL != "https://prom.example.com" || cfg.DeleteSyncTimeoutSeconds != 30 {
		t.Fatalf("unexpected env prom/delete config: %+v", cfg)
	}

	// Non-numeric timeout env fails validation unless overridden by a valid CLI flag.
	t.Setenv("GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS", "abc")
	if _, err := LoadFromArgs(nil); err == nil {
		t.Fatal("expected error for non-integer GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS")
	}
	overridden, err := LoadFromArgs([]string{"--delete-sync-timeout-seconds=15"})
	if err != nil || overridden.DeleteSyncTimeoutSeconds != 15 {
		t.Fatalf("expected flag override to recover from invalid env timeout, got cfg=%+v err=%v", overridden, err)
	}

	// Invalid values are rejected cleanly.
	t.Setenv("GPUVORTEX_DELETE_SYNC_TIMEOUT_SECONDS", "")
	if _, err := LoadFromArgs([]string{"--namespace-pool-mode=static"}); err == nil {
		t.Fatal("expected error for invalid namespace pool mode")
	}
	if _, err := LoadFromArgs([]string{"--delete-sync-timeout-seconds=0"}); err == nil {
		t.Fatal("expected error for delete sync timeout < 1")
	}
	if _, err := LoadFromArgs([]string{"--prometheus-url=ftp://prom.local"}); err == nil {
		t.Fatal("expected error for invalid prometheus URL scheme")
	}
	if _, err := LoadFromArgs([]string{"--prometheus-url=http://"}); err == nil {
		t.Fatal("expected error for prometheus URL without host")
	}
}

func TestLoadAutoEnablesSQLiteWhenPathSet(t *testing.T) {
	t.Setenv("GPUVORTEX_STORE_MODE", "")
	t.Setenv("GPUVORTEX_SQLITE_PATH", "/tmp/gv.db")

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs: %v", err)
	}
	if cfg.StoreMode != StoreModeSQLite || cfg.SQLitePath != "/tmp/gv.db" {
		t.Fatalf("expected sqlite mode when path is set, got %+v", cfg)
	}
}

func TestLoadRejectsInvalidModes(t *testing.T) {
	if _, err := LoadFromArgs([]string{"--k8s-mode=invalid"}); err == nil {
		t.Fatal("expected error for invalid k8s mode")
	}
	if _, err := LoadFromArgs([]string{"--store-mode=invalid"}); err == nil {
		t.Fatal("expected error for invalid store mode")
	}
}

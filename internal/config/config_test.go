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

	cfg, err := LoadFromArgs(nil)
	if err != nil {
		t.Fatalf("LoadFromArgs defaults: %v", err)
	}
	if cfg.K8sMode != K8sModeStub || cfg.StoreMode != StoreModeMemory {
		t.Fatalf("unexpected default modes: k8s=%q store=%q", cfg.K8sMode, cfg.StoreMode)
	}

	cfg, err = LoadFromArgs([]string{
		"--k8s-mode=kube",
		"--kubeconfig=/tmp/kube.yaml",
		"--store-mode=sqlite",
		"--sqlite-path=/var/lib/gpuvortex/state.db",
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

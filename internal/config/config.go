// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package config

import (
	"crypto/rand"
	"encoding/hex"
	"os"
)

// Config holds runtime settings loaded from GPUVORTEX_* environment variables.
type Config struct {
	Addr             string
	AdminUsername    string
	AdminPassword    string
	UsingDefaultPass bool
	SessionSecret    []byte
	NamespacePrefix  string
	StorageNamespace string
	StaticDir        string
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

	return Config{
		Addr:             envOr("GPUVORTEX_ADDR", ":8080"),
		AdminUsername:    envOr("GPUVORTEX_ADMIN_USERNAME", "admin"),
		AdminPassword:    adminPass,
		UsingDefaultPass: usingDefault,
		SessionSecret:    secret,
		NamespacePrefix:  envOr("GPUVORTEX_NAMESPACE_PREFIX", "gpuvortex-run-"),
		StorageNamespace: envOr("GPUVORTEX_STORAGE_NAMESPACE", "gpuvortex-storage"),
		StaticDir:        os.Getenv("GPUVORTEX_STATIC_DIR"),
	}
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package auth

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

const (
	// APITokenPrefix identifies long-lived revocable admin API tokens.
	APITokenPrefix     = "gv-tok-"
	maxAPITokenNameLen = 128
	maxExpiryDays      = 36500
)

type createAPITokenRequest struct {
	Name          string `json:"name"`
	ExpiresInDays *int   `json:"expiresInDays,omitempty"`
	ExpiresAt     string `json:"expiresAt,omitempty"`
}

type createAPITokenResponse struct {
	store.APIToken
	Token string `json:"token"`
}

// CreateAPIToken mints a cryptographically random revocable admin API token.
// Only the SHA-256 hash of the secret segment is persisted; plaintext is returned once.
func (s *Service) CreateAPIToken(ctx context.Context, name string, expiresAt *time.Time) (store.APIToken, string, error) {
	if s.store == nil {
		return store.APIToken{}, "", errors.New("api token store is not configured")
	}
	trimmedName := strings.TrimSpace(name)
	if trimmedName == "" {
		return store.APIToken{}, "", errors.New("token name is required")
	}
	if len(trimmedName) > maxAPITokenNameLen {
		return store.APIToken{}, "", fmt.Errorf("token name must be <= %d characters", maxAPITokenNameLen)
	}
	now := s.now().UTC()
	var expPtr *time.Time
	if expiresAt != nil {
		expUTC := expiresAt.UTC()
		if !expUTC.After(now) {
			return store.APIToken{}, "", errors.New("expiresAt must be in the future")
		}
		expPtr = &expUTC
	}

	idBytes := make([]byte, 8)
	if _, err := rand.Read(idBytes); err != nil {
		return store.APIToken{}, "", fmt.Errorf("generate token id: %w", err)
	}
	secretBytes := make([]byte, 32)
	if _, err := rand.Read(secretBytes); err != nil {
		return store.APIToken{}, "", fmt.Errorf("generate token secret: %w", err)
	}

	idHex := hex.EncodeToString(idBytes)
	secret := base64.RawURLEncoding.EncodeToString(secretBytes)
	prefix := APITokenPrefix + idHex
	plaintext := prefix + "." + secret

	rec := store.APIToken{
		ID:         idHex,
		Name:       trimmedName,
		Prefix:     prefix,
		SecretHash: hashTokenSecret(secret),
		ExpiresAt:  expPtr,
		CreatedAt:  now,
	}
	if err := s.store.CreateAPIToken(ctx, rec); err != nil {
		return store.APIToken{}, "", err
	}
	return rec, plaintext, nil
}

// VerifyAPIToken validates a gv-tok-<id>.<secret> token against stored hashes, revocation, and expiry.
// Touch failures are ignored so transient write errors never break authentication.
func (s *Service) VerifyAPIToken(ctx context.Context, token string) (store.APIToken, error) {
	if s.store == nil {
		return store.APIToken{}, errors.New("api token authentication is not configured")
	}
	if !strings.HasPrefix(token, APITokenPrefix) {
		return store.APIToken{}, errors.New("invalid api token")
	}
	parts := strings.Split(token, ".")
	if len(parts) != 2 || len(parts[0]) <= len(APITokenPrefix) || parts[1] == "" {
		return store.APIToken{}, errors.New("malformed api token")
	}
	prefix, secret := parts[0], parts[1]

	rec, ok, err := s.store.GetAPITokenByPrefix(ctx, prefix)
	if err != nil || !ok {
		return store.APIToken{}, errors.New("invalid api token")
	}
	gotHash := hashTokenSecret(secret)
	if subtle.ConstantTimeCompare([]byte(gotHash), []byte(rec.SecretHash)) != 1 {
		return store.APIToken{}, errors.New("invalid api token")
	}
	if rec.RevokedAt != nil {
		return store.APIToken{}, errors.New("api token revoked")
	}
	now := s.now().UTC()
	if rec.ExpiresAt != nil && !now.Before(*rec.ExpiresAt) {
		return store.APIToken{}, errors.New("api token expired")
	}
	_ = s.store.TouchAPIToken(ctx, rec.ID, now)
	return rec, nil
}

// HandleListAPITokens handles GET /api/v1/auth/tokens.
func (s *Service) HandleListAPITokens(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", "api token store is not configured")
		return
	}
	items, err := s.store.ListAPITokens(r.Context())
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if items == nil {
		items = []store.APIToken{}
	}
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	httpx.WriteJSON(w, http.StatusOK, map[string]any{"items": items})
}

// HandleCreateAPIToken handles POST /api/v1/auth/tokens.
func (s *Service) HandleCreateAPIToken(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", "api token store is not configured")
		return
	}
	var req createAPITokenRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	name := strings.TrimSpace(req.Name)
	if name == "" || len(name) > maxAPITokenNameLen {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_name", fmt.Sprintf("token name is required and must be <= %d characters", maxAPITokenNameLen))
		return
	}
	rawExpiry := strings.TrimSpace(req.ExpiresAt)
	if req.ExpiresInDays != nil && rawExpiry != "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_expiry", "specify either expiresInDays or expiresAt, not both")
		return
	}

	var expiresAt *time.Time
	now := s.now().UTC()
	if req.ExpiresInDays != nil {
		if *req.ExpiresInDays <= 0 || *req.ExpiresInDays > maxExpiryDays {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_expiry", fmt.Sprintf("expiresInDays must be between 1 and %d", maxExpiryDays))
			return
		}
		exp := now.Add(time.Duration(*req.ExpiresInDays) * 24 * time.Hour)
		expiresAt = &exp
	} else if rawExpiry != "" {
		parsed, err := time.Parse(time.RFC3339Nano, rawExpiry)
		if err != nil {
			parsed, err = time.Parse(time.RFC3339, rawExpiry)
		}
		if err != nil {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_expiry", "expiresAt must be an RFC3339 timestamp")
			return
		}
		expUTC := parsed.UTC()
		if !expUTC.After(now) {
			httpx.WriteError(w, http.StatusBadRequest, "invalid_expiry", "expiresAt must be in the future")
			return
		}
		expiresAt = &expUTC
	}

	rec, plaintext, err := s.CreateAPIToken(r.Context(), name, expiresAt)
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusCreated, createAPITokenResponse{
		APIToken: rec,
		Token:    plaintext,
	})
}

// HandleRevokeAPIToken handles DELETE /api/v1/auth/tokens/{id}.
func (s *Service) HandleRevokeAPIToken(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", "api token store is not configured")
		return
	}
	id := strings.TrimSpace(r.PathValue("id"))
	if id == "" {
		httpx.WriteError(w, http.StatusBadRequest, "invalid_id", "token id is required")
		return
	}
	revoked, err := s.store.RevokeAPIToken(r.Context(), id, s.now().UTC())
	if err != nil {
		httpx.WriteError(w, http.StatusInternalServerError, "store_error", err.Error())
		return
	}
	if !revoked {
		httpx.WriteError(w, http.StatusNotFound, "token_not_found", "api token not found")
		return
	}
	rec, _, _ := s.store.GetAPIToken(r.Context(), id)
	httpx.WriteJSON(w, http.StatusOK, map[string]any{
		"revoked":   id,
		"id":        id,
		"revokedAt": rec.RevokedAt,
	})
}

func hashTokenSecret(secret string) string {
	sum := sha256.Sum256([]byte(secret))
	return hex.EncodeToString(sum[:])
}

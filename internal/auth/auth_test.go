// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package auth

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/store"
)

func TestAuthenticateAndVerify(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	svc := NewService("admin", "s3cr3t", []byte("test-signing-key"))
	svc.now = func() time.Time { return now }

	if _, _, err := svc.Authenticate("admin", "wrong"); err == nil {
		t.Fatal("expected error for wrong password")
	}
	if _, _, err := svc.Authenticate("other", "s3cr3t"); err == nil {
		t.Fatal("expected error for non-admin username")
	}

	token, claims, err := svc.Authenticate("admin", "s3cr3t")
	if err != nil {
		t.Fatalf("unexpected auth error: %v", err)
	}
	if claims.Subject != "admin" || claims.Role != "admin" {
		t.Fatalf("unexpected claims: %+v", claims)
	}

	verified, err := svc.VerifyToken(token)
	if err != nil {
		t.Fatalf("expected token to verify: %v", err)
	}
	if verified.Subject != "admin" {
		t.Fatalf("expected subject admin, got %q", verified.Subject)
	}

	// Tampered token must fail.
	if _, err := svc.VerifyToken(token + "x"); err == nil {
		t.Fatal("expected tampered token to be rejected")
	}

	// Expired token must fail.
	svc.now = func() time.Time { return now.Add(25 * time.Hour) }
	if _, err := svc.VerifyToken(token); err == nil {
		t.Fatal("expected expired token to be rejected")
	}
}

type failingTouchStore struct {
	*store.MemoryStore
}

func (f *failingTouchStore) TouchAPIToken(_ context.Context, _ string, _ time.Time) error {
	return errors.New("simulated touch failure")
}

func TestAPITokenLifecycleAndMiddlewares(t *testing.T) {
	ctx := context.Background()
	now := time.Unix(1_700_000_000, 0).UTC()
	st := store.NewMemoryStore()
	svc := NewServiceWithStore("admin", "s3cr3t", []byte("test-signing-key"), st)
	svc.now = func() time.Time { return now }

	// WithStore returns a copy without mutating a store-less receiver.
	base := NewService("admin", "s3cr3t", []byte("test-signing-key"))
	bound := base.WithStore(st)
	if base.HasStore() || !bound.HasStore() {
		t.Fatal("expected WithStore to leave base unchanged and bind copy")
	}

	// Create API token with expiry.
	exp := now.Add(48 * time.Hour)
	rec, plaintext, err := svc.CreateAPIToken(ctx, "mcp-client", &exp)
	if err != nil {
		t.Fatalf("CreateAPIToken: %v", err)
	}
	if !strings.HasPrefix(plaintext, APITokenPrefix+rec.ID+".") {
		t.Fatalf("unexpected token format: %q", plaintext)
	}
	stored, ok, err := st.GetAPIToken(ctx, rec.ID)
	if err != nil || !ok {
		t.Fatalf("GetAPIToken: ok=%v err=%v", ok, err)
	}
	secretPart := strings.Split(plaintext, ".")[1]
	if stored.SecretHash == secretPart || stored.SecretHash == plaintext || len(stored.SecretHash) != 64 {
		t.Fatalf("expected sha256 hex secret hash, got %q", stored.SecretHash)
	}
	metaBytes, err := json.Marshal(stored)
	if err != nil {
		t.Fatalf("marshal metadata: %v", err)
	}
	if strings.Contains(string(metaBytes), "secretHash") || strings.Contains(string(metaBytes), secretPart) {
		t.Fatalf("metadata JSON leaked secret: %s", string(metaBytes))
	}

	// Verify valid token updates lastUsedAt.
	if _, err := svc.VerifyAPIToken(ctx, plaintext); err != nil {
		t.Fatalf("VerifyAPIToken valid: %v", err)
	}
	afterUse, _, _ := st.GetAPIToken(ctx, rec.ID)
	if afterUse.LastUsedAt == nil || !afterUse.LastUsedAt.Equal(now) {
		t.Fatalf("expected lastUsedAt updated to %v, got %+v", now, afterUse.LastUsedAt)
	}

	// Wrong secret and unknown prefix fail.
	if _, err := svc.VerifyAPIToken(ctx, rec.Prefix+".wrongsecret"); err == nil {
		t.Fatal("expected wrong secret to fail")
	}
	if _, err := svc.VerifyAPIToken(ctx, APITokenPrefix+"unknown.secret"); err == nil {
		t.Fatal("expected unknown prefix to fail")
	}

	// Touch error must not fail authentication.
	touchErrSvc := NewServiceWithStore("admin", "s3cr3t", []byte("test-signing-key"), &failingTouchStore{MemoryStore: st})
	touchErrSvc.now = func() time.Time { return now }
	if _, err := touchErrSvc.VerifyAPIToken(ctx, plaintext); err != nil {
		t.Fatalf("expected auth to succeed despite touch error, got %v", err)
	}

	// Middleware tagging and session-only enforcement.
	sessionTok, _, err := svc.Authenticate("admin", "s3cr3t")
	if err != nil {
		t.Fatalf("Authenticate: %v", err)
	}
	echoKind := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(AuthKindFromContext(r.Context())))
	})

	// RequireAdmin accepts both session and api_token and tags context.
	adminHandler := svc.RequireAdmin(echoKind)
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	rr := httptest.NewRecorder()
	adminHandler.ServeHTTP(rr, req)
	if rr.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rr.Code)
	}

	req = httptest.NewRequest(http.MethodGet, "/", nil)
	req.Header.Set("Authorization", "Bearer "+sessionTok)
	rr = httptest.NewRecorder()
	adminHandler.ServeHTTP(rr, req)
	if rr.Code != http.StatusOK || rr.Body.String() != string(AuthKindSession) {
		t.Fatalf("expected 200 session, got %d %q", rr.Code, rr.Body.String())
	}

	req = httptest.NewRequest(http.MethodGet, "/", nil)
	req.Header.Set("Authorization", "Bearer "+plaintext)
	rr = httptest.NewRecorder()
	adminHandler.ServeHTTP(rr, req)
	if rr.Code != http.StatusOK || rr.Body.String() != string(AuthKindAPIToken) {
		t.Fatalf("expected 200 api_token, got %d %q", rr.Code, rr.Body.String())
	}

	// RequireSessionAdmin rejects valid API token with 403 session_required (nested and standalone).
	for name, h := range map[string]http.Handler{
		"nested":     svc.RequireAdmin(svc.RequireSessionAdmin(echoKind)),
		"standalone": svc.RequireSessionAdmin(echoKind),
	} {
		req = httptest.NewRequest(http.MethodGet, "/", nil)
		req.Header.Set("Authorization", "Bearer "+plaintext)
		rr = httptest.NewRecorder()
		h.ServeHTTP(rr, req)
		if rr.Code != http.StatusForbidden || !strings.Contains(rr.Body.String(), "session_required") {
			t.Fatalf("%s: expected 403 session_required for api token, got %d %s", name, rr.Code, rr.Body.String())
		}

		req = httptest.NewRequest(http.MethodGet, "/", nil)
		req.Header.Set("Authorization", "Bearer "+sessionTok)
		rr = httptest.NewRecorder()
		h.ServeHTTP(rr, req)
		if rr.Code != http.StatusOK {
			t.Fatalf("%s: expected 200 for session token, got %d %s", name, rr.Code, rr.Body.String())
		}

		req = httptest.NewRequest(http.MethodGet, "/", nil)
		req.Header.Set("Authorization", "Bearer "+rec.Prefix+".badsecret")
		rr = httptest.NewRecorder()
		h.ServeHTTP(rr, req)
		if rr.Code != http.StatusUnauthorized {
			t.Fatalf("%s: expected 401 for invalid api token, got %d %s", name, rr.Code, rr.Body.String())
		}
	}

	// HTTP token management handlers: create (expiresInDays, expiresAt, invalid), list, revoke.
	createDaysReq := httptest.NewRequest(http.MethodPost, "/api/v1/auth/tokens", bytes.NewBufferString(`{"name":"days-tok","expiresInDays":7}`))
	rr = httptest.NewRecorder()
	svc.HandleCreateAPIToken(rr, createDaysReq)
	if rr.Code != http.StatusCreated {
		t.Fatalf("HandleCreateAPIToken expiresInDays: %d %s", rr.Code, rr.Body.String())
	}
	var created struct {
		ID    string `json:"id"`
		Token string `json:"token"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &created); err != nil {
		t.Fatalf("unmarshal created: %v", err)
	}
	if !strings.HasPrefix(created.Token, APITokenPrefix) {
		t.Fatalf("expected plaintext token returned once, got %q", created.Token)
	}

	futureExp := now.Add(72 * time.Hour).Format(time.RFC3339)
	createAtReq := httptest.NewRequest(http.MethodPost, "/api/v1/auth/tokens", bytes.NewBufferString(`{"name":"at-tok","expiresAt":"`+futureExp+`"}`))
	rr = httptest.NewRecorder()
	svc.HandleCreateAPIToken(rr, createAtReq)
	if rr.Code != http.StatusCreated {
		t.Fatalf("HandleCreateAPIToken expiresAt: %d %s", rr.Code, rr.Body.String())
	}

	for _, badBody := range []string{
		`{"name":""}`,
		`{"name":"both","expiresInDays":5,"expiresAt":"` + futureExp + `"}`,
		`{"name":"zero-days","expiresInDays":0}`,
		`{"name":"past","expiresAt":"` + now.Add(-time.Hour).Format(time.RFC3339) + `"}`,
	} {
		req = httptest.NewRequest(http.MethodPost, "/api/v1/auth/tokens", bytes.NewBufferString(badBody))
		rr = httptest.NewRecorder()
		svc.HandleCreateAPIToken(rr, req)
		if rr.Code != http.StatusBadRequest {
			t.Fatalf("expected 400 for %s, got %d %s", badBody, rr.Code, rr.Body.String())
		}
	}

	listReq := httptest.NewRequest(http.MethodGet, "/api/v1/auth/tokens", nil)
	rr = httptest.NewRecorder()
	svc.HandleListAPITokens(rr, listReq)
	if rr.Code != http.StatusOK {
		t.Fatalf("HandleListAPITokens: %d %s", rr.Code, rr.Body.String())
	}
	if strings.Contains(rr.Body.String(), created.Token) || strings.Contains(rr.Body.String(), "secretHash") {
		t.Fatalf("list response leaked secret material: %s", rr.Body.String())
	}

	mux := http.NewServeMux()
	mux.HandleFunc("DELETE /api/v1/auth/tokens/{id}", svc.HandleRevokeAPIToken)
	rr = httptest.NewRecorder()
	mux.ServeHTTP(rr, httptest.NewRequest(http.MethodDelete, "/api/v1/auth/tokens/"+rec.ID, nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("HandleRevokeAPIToken: %d %s", rr.Code, rr.Body.String())
	}
	rr = httptest.NewRecorder()
	mux.ServeHTTP(rr, httptest.NewRequest(http.MethodDelete, "/api/v1/auth/tokens/does-not-exist", nil))
	if rr.Code != http.StatusNotFound {
		t.Fatalf("HandleRevokeAPIToken missing: %d %s", rr.Code, rr.Body.String())
	}

	// Revoked token must fail verification immediately.
	if _, err := svc.VerifyAPIToken(ctx, plaintext); err == nil {
		t.Fatal("expected revoked token to fail")
	}

	// Expired API token must fail verification.
	svc.now = func() time.Time { return now.Add(8 * 24 * time.Hour) }
	if _, err := svc.VerifyAPIToken(ctx, created.Token); err == nil {
		t.Fatal("expected expired api token to fail")
	}
}

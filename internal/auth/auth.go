// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package auth

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/httpx"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

const defaultTTL = 24 * time.Hour

// AuthKind identifies how a request was authenticated.
type AuthKind string

const (
	AuthKindSession  AuthKind = "session"
	AuthKindAPIToken AuthKind = "api_token"
)

type authContextKey struct{}

// AuthInfo carries verified administrator authentication metadata in request context.
type AuthInfo struct {
	Kind      AuthKind
	Subject   string
	Role      string
	TokenID   string
	ExpiresAt int64
}

// WithAuthInfo returns a derived context carrying verified authentication metadata.
func WithAuthInfo(ctx context.Context, info AuthInfo) context.Context {
	return context.WithValue(ctx, authContextKey{}, info)
}

// AuthInfoFromContext extracts verified authentication metadata from ctx, if present.
func AuthInfoFromContext(ctx context.Context) (AuthInfo, bool) {
	info, ok := ctx.Value(authContextKey{}).(AuthInfo)
	return info, ok
}

// AuthKindFromContext returns the authentication kind ("session" or "api_token") from ctx, or "".
func AuthKindFromContext(ctx context.Context) string {
	info, ok := AuthInfoFromContext(ctx)
	if !ok {
		return ""
	}
	return string(info.Kind)
}

// Claims represents a verified administrator session.
type Claims struct {
	Subject   string `json:"sub"`
	Role      string `json:"role"`
	ExpiresAt int64  `json:"exp"`
}

// Service handles single-role admin authentication, HMAC session tokens, and revocable API tokens.
type Service struct {
	username string
	password string
	secret   []byte
	store    store.Store
	now      func() time.Time
}

// NewService constructs an admin authentication service without an API token store.
func NewService(username, password string, secret []byte) *Service {
	return NewServiceWithStore(username, password, secret, nil)
}

// NewServiceWithStore constructs an admin authentication service backed by st for API tokens.
func NewServiceWithStore(username, password string, secret []byte, st store.Store) *Service {
	return &Service{
		username: username,
		password: password,
		secret:   secret,
		store:    st,
		now:      time.Now,
	}
}

// WithStore returns a shallow copy of s bound to st without mutating s.
func (s *Service) WithStore(st store.Store) *Service {
	if s == nil {
		return nil
	}
	cp := *s
	cp.store = st
	return &cp
}

// HasStore reports whether s has a backing store for revocable API tokens.
func (s *Service) HasStore() bool {
	return s != nil && s.store != nil
}

// Authenticate verifies admin credentials in constant time and issues a signed token.
func (s *Service) Authenticate(username, password string) (string, Claims, error) {
	userMatch := subtle.ConstantTimeCompare([]byte(username), []byte(s.username)) == 1
	passMatch := subtle.ConstantTimeCompare([]byte(password), []byte(s.password)) == 1
	if !userMatch || !passMatch {
		return "", Claims{}, errors.New("invalid credentials")
	}
	return s.IssueToken(s.username, defaultTTL)
}

// IssueToken signs an admin session token for the given duration.
func (s *Service) IssueToken(username string, ttl time.Duration) (string, Claims, error) {
	claims := Claims{
		Subject:   username,
		Role:      "admin",
		ExpiresAt: s.now().Add(ttl).Unix(),
	}
	raw, err := json.Marshal(claims)
	if err != nil {
		return "", Claims{}, err
	}
	payload := base64.RawURLEncoding.EncodeToString(raw)
	sig := s.sign(payload)
	return payload + "." + base64.RawURLEncoding.EncodeToString(sig), claims, nil
}

// VerifyToken checks signature integrity and expiration.
func (s *Service) VerifyToken(token string) (Claims, error) {
	parts := strings.Split(token, ".")
	if len(parts) != 2 {
		return Claims{}, errors.New("malformed token")
	}
	sig, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return Claims{}, errors.New("invalid token signature encoding")
	}
	expected := s.sign(parts[0])
	if !hmac.Equal(sig, expected) {
		return Claims{}, errors.New("invalid token signature")
	}
	raw, err := base64.RawURLEncoding.DecodeString(parts[0])
	if err != nil {
		return Claims{}, errors.New("invalid token payload")
	}
	var claims Claims
	if err := json.Unmarshal(raw, &claims); err != nil {
		return Claims{}, errors.New("corrupt token claims")
	}
	if claims.Role != "admin" || s.now().Unix() > claims.ExpiresAt {
		return Claims{}, errors.New("token expired or unauthorized")
	}
	return claims, nil
}

func (s *Service) sign(payload string) []byte {
	mac := hmac.New(sha256.New, s.secret)
	_, _ = mac.Write([]byte(payload))
	return mac.Sum(nil)
}

// RequireAdmin accepts either a valid 24h HMAC session token or a valid non-revoked API token.
func (s *Service) RequireAdmin(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		token, ok := extractBearerToken(r)
		if !ok {
			httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", "admin bearer token required")
			return
		}
		if strings.HasPrefix(token, APITokenPrefix) {
			rec, err := s.VerifyAPIToken(r.Context(), token)
			if err != nil {
				httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", err.Error())
				return
			}
			var expUnix int64
			if rec.ExpiresAt != nil {
				expUnix = rec.ExpiresAt.Unix()
			}
			info := AuthInfo{
				Kind:      AuthKindAPIToken,
				Subject:   s.username,
				Role:      "admin",
				TokenID:   rec.ID,
				ExpiresAt: expUnix,
			}
			next.ServeHTTP(w, r.WithContext(WithAuthInfo(r.Context(), info)))
			return
		}
		claims, err := s.VerifyToken(token)
		if err != nil {
			httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", err.Error())
			return
		}
		info := AuthInfo{
			Kind:      AuthKindSession,
			Subject:   claims.Subject,
			Role:      claims.Role,
			ExpiresAt: claims.ExpiresAt,
		}
		next.ServeHTTP(w, r.WithContext(WithAuthInfo(r.Context(), info)))
	})
}

// RequireSessionAdmin strictly requires an interactive HMAC session token, rejecting API tokens with 403.
func (s *Service) RequireSessionAdmin(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if info, ok := AuthInfoFromContext(r.Context()); ok {
			if info.Kind != AuthKindSession {
				httpx.WriteError(w, http.StatusForbidden, "session_required", "interactive admin session token required")
				return
			}
			next.ServeHTTP(w, r)
			return
		}
		token, ok := extractBearerToken(r)
		if !ok {
			httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", "admin bearer token required")
			return
		}
		if strings.HasPrefix(token, APITokenPrefix) {
			if _, err := s.VerifyAPIToken(r.Context(), token); err != nil {
				httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", err.Error())
				return
			}
			httpx.WriteError(w, http.StatusForbidden, "session_required", "interactive admin session token required")
			return
		}
		claims, err := s.VerifyToken(token)
		if err != nil {
			httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", err.Error())
			return
		}
		info := AuthInfo{
			Kind:      AuthKindSession,
			Subject:   claims.Subject,
			Role:      claims.Role,
			ExpiresAt: claims.ExpiresAt,
		}
		next.ServeHTTP(w, r.WithContext(WithAuthInfo(r.Context(), info)))
	})
}

func extractBearerToken(r *http.Request) (string, bool) {
	header := r.Header.Get("Authorization")
	if !strings.HasPrefix(header, "Bearer ") {
		return "", false
	}
	token := strings.TrimSpace(strings.TrimPrefix(header, "Bearer "))
	if token == "" {
		return "", false
	}
	return token, true
}

type loginRequest struct {
	Username string `json:"username"`
	Password string `json:"password"`
}

// HandleLogin handles POST /api/v1/auth/login.
func (s *Service) HandleLogin(w http.ResponseWriter, r *http.Request) {
	var req loginRequest
	if !httpx.DecodeJSON(w, r, &req) {
		return
	}
	token, claims, err := s.Authenticate(req.Username, req.Password)
	if err != nil {
		httpx.WriteError(w, http.StatusUnauthorized, "invalid_credentials", "invalid username or password")
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]any{
		"token":     token,
		"username":  claims.Subject,
		"role":      claims.Role,
		"expiresAt": claims.ExpiresAt,
	})
}

// HandleSession handles GET /api/v1/auth/session.
func (s *Service) HandleSession(w http.ResponseWriter, r *http.Request) {
	if info, ok := AuthInfoFromContext(r.Context()); ok {
		httpx.WriteJSON(w, http.StatusOK, map[string]any{
			"username":  info.Subject,
			"role":      info.Role,
			"expiresAt": info.ExpiresAt,
			"authKind":  string(info.Kind),
		})
		return
	}
	token, ok := extractBearerToken(r)
	if !ok {
		httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", "admin bearer token required")
		return
	}
	claims, err := s.VerifyToken(token)
	if err != nil {
		httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]any{
		"username":  claims.Subject,
		"role":      claims.Role,
		"expiresAt": claims.ExpiresAt,
		"authKind":  string(AuthKindSession),
	})
}

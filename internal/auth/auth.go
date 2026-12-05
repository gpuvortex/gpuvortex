// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package auth

import (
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
)

const defaultTTL = 24 * time.Hour

// Claims represents a verified administrator session.
type Claims struct {
	Subject   string `json:"sub"`
	Role      string `json:"role"`
	ExpiresAt int64  `json:"exp"`
}

// Service handles single-role admin authentication and HMAC session tokens.
type Service struct {
	username string
	password string
	secret   []byte
	now      func() time.Time
}

// NewService constructs an admin authentication service.
func NewService(username, password string, secret []byte) *Service {
	return &Service{
		username: username,
		password: password,
		secret:   secret,
		now:      time.Now,
	}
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

// RequireAdmin rejects requests without a valid admin bearer token.
func (s *Service) RequireAdmin(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		header := r.Header.Get("Authorization")
		token := strings.TrimSpace(strings.TrimPrefix(header, "Bearer"))
		if !strings.HasPrefix(header, "Bearer ") || token == "" {
			httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", "admin bearer token required")
			return
		}
		if _, err := s.VerifyToken(token); err != nil {
			httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", err.Error())
			return
		}
		next.ServeHTTP(w, r)
	})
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
	token := strings.TrimSpace(strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer "))
	claims, err := s.VerifyToken(token)
	if err != nil {
		httpx.WriteError(w, http.StatusUnauthorized, "unauthorized", err.Error())
		return
	}
	httpx.WriteJSON(w, http.StatusOK, map[string]any{
		"username":  claims.Subject,
		"role":      claims.Role,
		"expiresAt": claims.ExpiresAt,
	})
}

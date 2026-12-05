// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package auth

import (
	"testing"
	"time"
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

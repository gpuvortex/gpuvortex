// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package redact

import (
	"strings"
	"testing"
)

func TestSanitize(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		want     string
		notWant  []string
	}{
		{
			name:    "empty",
			input:   "",
			want:    "",
			notWant: nil,
		},
		{
			name:    "standalone hf token",
			input:   "token leak hf_AbCdEf1234567890xyz detected",
			want:    "token leak [REDACTED_HF_TOKEN] detected",
			notWant: []string{"hf_AbCdEf1234567890xyz"},
		},
		{
			name:    "gpuvortex api token",
			input:   "using gv-tok-0123456789abcdef.SecretPayload1234567890abcdef in header",
			want:    "using [REDACTED_API_TOKEN] in header",
			notWant: []string{"SecretPayload1234567890abcdef", "gv-tok-0123456789abcdef."},
		},
		{
			name:  "gpuvortex api token prefix metadata remains readable",
			input: "token prefix gv-tok-0123456789abcdef revoked",
			want:  "token prefix gv-tok-0123456789abcdef revoked",
		},
		{
			name:    "hf token env assignment preserves specific marker",
			input:   "HF_TOKEN=hf_AbCdEf1234567890xyz",
			want:    "HF_TOKEN=[REDACTED_HF_TOKEN]",
			notWant: []string{"hf_AbCdEf1234567890xyz"},
		},
		{
			name:    "bearer credential",
			input:   "call failed with Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
			want:    "call failed with Bearer [REDACTED]",
			notWant: []string{"eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"},
		},
		{
			name:    "authorization bearer header",
			input:   "Authorization: Bearer super-secret-token-123",
			want:    "Authorization: Bearer [REDACTED]",
			notWant: []string{"super-secret-token-123"},
		},
		{
			name:    "authorization basic header",
			input:   "Authorization: Basic dXNlcjpwYXNz",
			want:    "Authorization: Basic [REDACTED]",
			notWant: []string{"dXNlcjpwYXNz"},
		},
		{
			name:    "authorization raw header",
			input:   "Authorization: opaque-raw-credential",
			want:    "Authorization: [REDACTED]",
			notWant: []string{"opaque-raw-credential"},
		},
		{
			name:    "url embedded credentials",
			input:   "pulling https://svcuser:my-pass-42@registry.example.com/repo",
			want:    "pulling https://[REDACTED]@registry.example.com/repo",
			notWant: []string{"svcuser", "my-pass-42"},
		},
		{
			name:    "generic kv assignments",
			input:   `password=pw123 secret='sec456' api_key=key789 token=tok000 {"api_key": "jsonkey"}`,
			want:    `password=[REDACTED] secret='[REDACTED]' api_key=[REDACTED] token=[REDACTED] {"api_key": "[REDACTED]"}`,
			notWant: []string{"pw123", "sec456", "key789", "tok000", "jsonkey"},
		},
		{
			name:    "kubeconfig client key data",
			input:   `client-key-data: LS0tLS1CRUdJTiBSU0EgUFJJVkFURSBLRVktLS0tLQ==`,
			want:    `client-key-data: [REDACTED]`,
			notWant: []string{"LS0tLS1CRUdJTiBSU0EgUFJJVkFURSBLRVktLS0tLQ=="},
		},
		{
			name: "complete pem private key",
			input: "before\n-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA123456\nabcdef\n-----END RSA PRIVATE KEY-----\nafter",
			want: "before\n[REDACTED_PRIVATE_KEY]\nafter",
			notWant: []string{"MIIEowIBAAKCAQEA123456", "BEGIN RSA PRIVATE KEY"},
		},
		{
			name:    "truncated pem private key",
			input:   "log start\n-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEI123456",
			want:    "log start\n[REDACTED_PRIVATE_KEY]",
			notWant: []string{"MHcCAQEEI123456", "BEGIN EC PRIVATE KEY"},
		},
		{
			name:  "k8s event referencing secret name remains readable",
			input: `MountVolume.SetUp failed for volume "hf-vol" : secret "gpuvortex-hf-token" not found`,
			want:  `MountVolume.SetUp failed for volume "hf-vol" : secret "gpuvortex-hf-token" not found`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := Sanitize(tc.input)
			if got != tc.want {
				t.Fatalf("Sanitize() =\n%q\nwant:\n%q", got, tc.want)
			}
			for _, bad := range tc.notWant {
				if strings.Contains(got, bad) {
					t.Fatalf("Sanitize() leaked %q in %q", bad, got)
				}
			}
			if twice := Sanitize(got); twice != got {
				t.Fatalf("Sanitize() is not idempotent:\nonce:  %q\ntwice: %q", got, twice)
			}
		})
	}
}

func TestContainsPlaintextSecret(t *testing.T) {
	positives := []string{
		"hf_1234567890abcdef",
		"gv-tok-0123456789abcdef.SecretPayload1234567890abcdef",
		"Bearer abcdef123456",
		"Authorization: Bearer abc123",
		"Authorization: rawtoken",
		"https://alice:hunter2@models.example.com/qwen",
		"-----BEGIN PRIVATE KEY-----\nabc",
		"sk-1234567890abcdefghij",
		"ghp_1234567890abcdefghij",
		"github_pat_1234567890abcdefghij",
		"AKIAIOSFODNN7EXAMPLE",
		"api_key=realvalue",
		"HF_TOKEN=shortval",
		"password: mypassword",
		"client-key-data: LS0tLS1CRUdJTiBSU0EgUFJJVkFURSBLRVktLS0tLQ==",
	}
	for _, s := range positives {
		if !ContainsPlaintextSecret(s) {
			t.Errorf("expected ContainsPlaintextSecret(%q) = true", s)
		}
	}

	negatives := []string{
		"",
		"kv",
		"DEBUG",
		"https://huggingface.co/Qwen/Qwen3-8B",
		"--max-model-len 8192",
		"HF_TOKEN=[REDACTED_HF_TOKEN]",
		"Authorization: Bearer [REDACTED]",
		`secret "gpuvortex-hf-token" not found`,
		"gv-tok-0123456789abcdef",
		"[REDACTED_API_TOKEN]",
	}
	for _, s := range negatives {
		if ContainsPlaintextSecret(s) {
			t.Errorf("expected ContainsPlaintextSecret(%q) = false", s)
		}
	}
}

func TestIsSensitiveEnvKey(t *testing.T) {
	positives := []string{
		"HF_TOKEN",
		"hf_token",
		"HUGGINGFACE_HUB_TOKEN",
		"HUGGING_FACE_HUB_TOKEN",
		"TOKEN",
		"AUTH_TOKEN",
		"API_KEY",
		"OPENAI_API_KEY",
		"APIKEY",
		"SECRET",
		"CLIENT_SECRET",
		"SECRET_KEY",
		"PASSWORD",
		"DB_PASSWD",
		"PRIVATE_KEY",
		"AUTHORIZATION",
		"kubeconfig",
		"KUBECONFIG",
		"CLUSTER_KUBECONFIG",
	}
	for _, k := range positives {
		if !IsSensitiveEnvKey(k) {
			t.Errorf("expected IsSensitiveEnvKey(%q) = true", k)
		}
	}

	negatives := []string{
		"",
		"HF_HOME",
		"HF_HUB_ENABLE_HF_TRANSFER",
		"MAX_NUM_BATCHED_TOKENS",
		"TOKENIZER_PARALLELISM",
		"DYN_ROUTER_MODE",
		"VLLM_LOGGING_LEVEL",
	}
	for _, k := range negatives {
		if IsSensitiveEnvKey(k) {
			t.Errorf("expected IsSensitiveEnvKey(%q) = false", k)
		}
	}
}

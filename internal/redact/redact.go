// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package redact

import (
	"regexp"
	"strings"
)

const (
	redactedGeneric    = "[REDACTED]"
	redactedHFToken    = "[REDACTED_HF_TOKEN]"
	redactedAPIToken   = "[REDACTED_API_TOKEN]"
	redactedPrivateKey = "[REDACTED_PRIVATE_KEY]"
)

var (
	pemFullRe      = regexp.MustCompile(`(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----`)
	pemTruncatedRe = regexp.MustCompile(`(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*`)
	pemHeaderRe    = regexp.MustCompile(`-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----`)
	hfTokenRe      = regexp.MustCompile(`hf_[A-Za-z0-9]{10,}`)
	gvTokenRe      = regexp.MustCompile(`gv-tok-[A-Za-z0-9_-]+\.[A-Za-z0-9_-]{16,}`)
	urlCredsRe     = regexp.MustCompile(`([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@]+:[^/\s@]+)@`)
	authHeaderRe   = regexp.MustCompile(`(?i)\b(Authorization\s*:\s*)(?:(Bearer|Basic|Token)\s+)?([^\s"',;}\]]+)`)
	bearerRe       = regexp.MustCompile(`(?i)\b(Bearer\s+)([^\s"',;}\]]+)`)
	bearerSecretRe = regexp.MustCompile(`(?i)\bBearer\s+([^\s"',;}\]]{6,})`)
	cloudPrefixRe  = regexp.MustCompile(`(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})`)
	kvSecretRe     = regexp.MustCompile(`(?i)\b(hf_token|huggingface_hub_token|hugging_face_hub_token|api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|secret[_-]?key|client[_-]?secret|client[_-]?key[_-]?data|private[_-]?key|password|passwd|token|secret)(["']?\s*[:=]\s*)(?:"([^"\r\n]*)"|'([^'\r\n]*)'|([^\s"',;}\]]+))`)
)

// Sanitize strips or masks sensitive credentials from logs, event messages, and pod diagnostics.
// It is idempotent: Sanitize(Sanitize(s)) == Sanitize(s).
func Sanitize(input string) string {
	if input == "" {
		return ""
	}
	out := pemFullRe.ReplaceAllString(input, redactedPrivateKey)
	out = pemTruncatedRe.ReplaceAllString(out, redactedPrivateKey)
	out = hfTokenRe.ReplaceAllString(out, redactedHFToken)
	out = gvTokenRe.ReplaceAllString(out, redactedAPIToken)
	out = urlCredsRe.ReplaceAllString(out, "${1}"+redactedGeneric+"@")

	out = authHeaderRe.ReplaceAllStringFunc(out, func(match string) string {
		parts := authHeaderRe.FindStringSubmatch(match)
		if len(parts) < 4 {
			return match
		}
		prefix, scheme, val := parts[1], parts[2], parts[3]
		if strings.HasPrefix(val, "[REDACTED") {
			return match
		}
		if scheme != "" {
			return prefix + scheme + " " + redactedGeneric
		}
		return prefix + redactedGeneric
	})

	out = bearerRe.ReplaceAllStringFunc(out, func(match string) string {
		parts := bearerRe.FindStringSubmatch(match)
		if len(parts) < 3 {
			return match
		}
		prefix, val := parts[1], parts[2]
		if strings.HasPrefix(val, "[REDACTED") {
			return match
		}
		return prefix + redactedGeneric
	})

	out = kvSecretRe.ReplaceAllStringFunc(out, func(match string) string {
		idx := kvSecretRe.FindStringSubmatchIndex(match)
		if len(idx) < 12 {
			return match
		}
		// Groups: 1=key, 2=sep, 3=double-quoted value, 4=single-quoted value, 5=unquoted value.
		valGroup := -1
		for _, g := range []int{3, 4, 5} {
			if idx[2*g] >= 0 {
				valGroup = g
				break
			}
		}
		if valGroup == -1 {
			return match
		}
		start, end := idx[2*valGroup], idx[2*valGroup+1]
		val := match[start:end]
		if val == "" || strings.HasPrefix(val, "[REDACTED") {
			return match
		}
		return match[:start] + redactedGeneric + match[end:]
	})

	return out
}

// ContainsPlaintextSecret reports whether s appears to embed a plaintext credential or secret value.
func ContainsPlaintextSecret(s string) bool {
	if s == "" {
		return false
	}
	if hfTokenRe.MatchString(s) || gvTokenRe.MatchString(s) || pemHeaderRe.MatchString(s) || urlCredsRe.MatchString(s) || cloudPrefixRe.MatchString(s) {
		return true
	}
	for _, m := range authHeaderRe.FindAllStringSubmatch(s, -1) {
		if len(m) >= 4 && !strings.HasPrefix(m[3], "[REDACTED") {
			return true
		}
	}
	for _, m := range bearerSecretRe.FindAllStringSubmatch(s, -1) {
		if len(m) >= 2 && !strings.HasPrefix(m[1], "[REDACTED") {
			return true
		}
	}
	for _, m := range kvSecretRe.FindAllStringSubmatch(s, -1) {
		val := firstNonEmpty(m[3], m[4], m[5])
		if val != "" && !strings.HasPrefix(val, "[REDACTED") {
			return true
		}
	}
	return false
}

// IsSensitiveEnvKey reports whether an environment variable name conventionally carries secret credentials.
func IsSensitiveEnvKey(key string) bool {
	upper := strings.ToUpper(strings.TrimSpace(key))
	if upper == "" {
		return false
	}
	switch upper {
	case "HF_TOKEN",
		"HUGGINGFACE_HUB_TOKEN",
		"HUGGING_FACE_HUB_TOKEN",
		"TOKEN",
		"API_KEY",
		"APIKEY",
		"SECRET",
		"SECRET_KEY",
		"PASSWORD",
		"PASSWD",
		"PRIVATE_KEY",
		"AUTHORIZATION",
		"KUBECONFIG":
		return true
	}
	for _, suffix := range []string{"_TOKEN", "_API_KEY", "_SECRET", "_SECRET_KEY", "_PASSWORD", "_PASSWD", "_PRIVATE_KEY", "_KUBECONFIG"} {
		if strings.HasSuffix(upper, suffix) {
			return true
		}
	}
	return false
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package storage

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

// DefaultHFSecretName is the optional Kubernetes Secret holding HF_TOKEN in gpuvortex-storage.
const DefaultHFSecretName = "gpuvortex-hf-token"

var segmentRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$`)

// ValidateRepoID checks a HuggingFace repository identifier against path traversal and shell injection.
func ValidateRepoID(raw string) (string, error) {
	if raw == "" {
		return "", errors.New("repoId is required")
	}
	if strings.TrimSpace(raw) != raw {
		return "", errors.New("repoId must not contain leading or trailing whitespace")
	}
	if strings.ContainsAny(raw, "\\ \t\r\n;$`|&()<>'\"") || strings.ContainsRune(raw, '\x00') {
		return "", errors.New("repoId contains disallowed characters")
	}
	if strings.HasPrefix(raw, "/") || strings.HasSuffix(raw, "/") || strings.Contains(raw, "..") {
		return "", errors.New("repoId contains forbidden path sequence")
	}
	parts := strings.Split(raw, "/")
	if len(parts) < 1 || len(parts) > 2 {
		return "", errors.New("repoId must have one or two slash-separated segments")
	}
	for _, seg := range parts {
		if !segmentRe.MatchString(seg) || seg == "." || seg == ".." {
			return "", fmt.Errorf("repoId segment %q is invalid", seg)
		}
	}
	return raw, nil
}

// ValidateRevision checks a model revision (branch, tag, or commit) against traversal and shell injection.
func ValidateRevision(raw string) (string, error) {
	if raw == "" {
		return "main", nil
	}
	if strings.TrimSpace(raw) != raw {
		return "", errors.New("revision must not contain leading or trailing whitespace")
	}
	if strings.ContainsAny(raw, "\\ \t\r\n;$`|&()<>'\"") || strings.ContainsRune(raw, '\x00') {
		return "", errors.New("revision contains disallowed characters")
	}
	if strings.HasPrefix(raw, "/") || strings.HasSuffix(raw, "/") || strings.Contains(raw, "..") {
		return "", errors.New("revision contains forbidden path sequence")
	}
	parts := strings.Split(raw, "/")
	if len(parts) < 1 || len(parts) > 3 {
		return "", errors.New("revision must have at most three slash-separated segments")
	}
	for _, seg := range parts {
		if !segmentRe.MatchString(seg) || seg == "." || seg == ".." {
			return "", fmt.Errorf("revision segment %q is invalid", seg)
		}
	}
	return raw, nil
}

// ValidateVolumePath validates an optional absolute mount path for a storage volume.
func ValidateVolumePath(raw string) (string, error) {
	if raw == "" {
		return "", nil
	}
	if strings.TrimSpace(raw) != raw {
		return "", errors.New("path must not contain leading or trailing whitespace")
	}
	if !strings.HasPrefix(raw, "/") {
		return "", errors.New("path must be absolute")
	}
	if strings.ContainsAny(raw, "\\ \t\r\n;$`|&()<>'\"") || strings.ContainsRune(raw, '\x00') || strings.Contains(raw, "..") {
		return "", errors.New("path contains forbidden characters or sequence")
	}
	for i := 0; i < len(raw); i++ {
		ch := raw[i]
		ok := (ch >= 'a' && ch <= 'z') ||
			(ch >= 'A' && ch <= 'Z') ||
			(ch >= '0' && ch <= '9') ||
			ch == '/' || ch == '.' || ch == '_' || ch == '-'
		if !ok {
			return "", errors.New("path contains disallowed characters")
		}
	}
	cleaned := filepath.Clean(raw)
	if cleaned == "/" || cleaned == "." {
		return "", errors.New("path must not be root")
	}
	return cleaned, nil
}

// CacheSubpathFor maps a validated (repoID, revision) pair to a deterministic relative subpath.
func CacheSubpathFor(repoID, revision string) (string, error) {
	repo, err := ValidateRepoID(repoID)
	if err != nil {
		return "", err
	}
	rev, err := ValidateRevision(revision)
	if err != nil {
		return "", err
	}
	safeRepo := strings.ReplaceAll(repo, "/", "--")
	safeRev := strings.ReplaceAll(rev, "/", "--")
	return "models/" + safeRepo + "/" + safeRev, nil
}

// ValidateSafeLocalSubpath verifies on the local filesystem that subpath stays inside root without symlinks.
func ValidateSafeLocalSubpath(root, subpath string) (string, error) {
	if strings.TrimSpace(root) == "" {
		return "", errors.New("cache root is required")
	}
	if strings.TrimSpace(subpath) == "" || strings.HasPrefix(subpath, "/") || strings.HasSuffix(subpath, "/") {
		return "", fmt.Errorf("invalid relative subpath %q", subpath)
	}
	if strings.ContainsAny(subpath, "\\ \t\r\n;$`|&()<>'\"") || strings.ContainsRune(subpath, '\x00') || strings.Contains(subpath, "..") {
		return "", fmt.Errorf("unsafe subpath %q", subpath)
	}

	absRoot, err := filepath.Abs(root)
	if err != nil {
		return "", fmt.Errorf("resolve root: %w", err)
	}
	realRoot, err := filepath.EvalSymlinks(absRoot)
	if err != nil {
		return "", fmt.Errorf("eval root symlinks: %w", err)
	}

	cur := realRoot
	for _, seg := range strings.Split(subpath, "/") {
		if seg == "" || seg == "." || seg == ".." || !segmentRe.MatchString(seg) {
			return "", fmt.Errorf("invalid subpath segment %q", seg)
		}
		cur = filepath.Join(cur, seg)
		info, lerr := os.Lstat(cur)
		if lerr != nil {
			if os.IsNotExist(lerr) {
				continue
			}
			return "", fmt.Errorf("stat path component %q: %w", seg, lerr)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("refusing symlink path component %q", seg)
		}
	}

	rel, err := filepath.Rel(realRoot, cur)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("subpath %q escapes cache root", subpath)
	}
	if realTarget, evalErr := filepath.EvalSymlinks(cur); evalErr == nil {
		realRel, relErr := filepath.Rel(realRoot, realTarget)
		if relErr != nil || realRel == "." || realRel == ".." || strings.HasPrefix(realRel, ".."+string(os.PathSeparator)) {
			return "", fmt.Errorf("resolved subpath %q escapes cache root", subpath)
		}
	} else if !os.IsNotExist(evalErr) {
		return "", fmt.Errorf("eval target symlinks: %w", evalErr)
	}
	return cur, nil
}

// CacheJobName derives a deterministic DNS-1123 Job name for a cache operation.
func CacheJobName(operation, entryID string) string {
	prefix := "gv-cache-dl-"
	if operation == "delete" {
		prefix = "gv-cache-rm-"
	}
	cleaned := strings.ToLower(strings.TrimSpace(entryID))
	var b strings.Builder
	b.Grow(len(cleaned))
	for i := 0; i < len(cleaned); i++ {
		ch := cleaned[i]
		if (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '-' {
			b.WriteByte(ch)
		} else {
			b.WriteByte('-')
		}
	}
	suffix := strings.Trim(b.String(), "-")
	if suffix == "" {
		suffix = "job"
	}
	name := prefix + suffix
	if len(name) > 63 {
		name = strings.TrimRight(name[:63], "-")
	}
	return name
}

// hasOtherSharedCacheRefs reports whether another non-deleting entry shares the exact same canonical subpath on the same volume.
func hasOtherSharedCacheRefs(entries []store.ModelCacheRecord, target store.ModelCacheRecord) bool {
	targetSubpath, err := CacheSubpathFor(target.RepoID, target.Revision)
	if err != nil {
		return false
	}
	for _, e := range entries {
		if e.ID == target.ID {
			continue
		}
		if e.ClusterID != target.ClusterID || e.VolumeID != target.VolumeID {
			continue
		}
		if e.Status == StatusDeleting {
			continue
		}
		subpath, err := CacheSubpathFor(e.RepoID, e.Revision)
		if err != nil {
			continue
		}
		if subpath == targetSubpath {
			return true
		}
	}
	return false
}

func reconcileEntryFromJobStatus(entry *store.ModelCacheRecord, st k8s.JobStatus, now string) bool {
	changed := false
	setStatus := func(s string) {
		if entry.Status != s {
			entry.Status = s
			changed = true
		}
	}

	switch st.Phase {
	case "pending":
		setStatus(StatusPending)
	case "running":
		setStatus(StatusDownloading)
	case "succeeded":
		setStatus(StatusReady)
		if entry.FailureDetail != "" {
			entry.FailureDetail = ""
			changed = true
		}
		if st.SizeBytes > 0 && entry.SizeBytes != st.SizeBytes {
			entry.SizeBytes = st.SizeBytes
			changed = true
		}
		if strings.TrimSpace(st.NodeName) != "" {
			merged := uniqueSorted(append(append([]string{}, entry.ScannedNodes...), st.NodeName))
			if !reflect.DeepEqual(entry.ScannedNodes, merged) {
				entry.ScannedNodes = merged
				changed = true
			}
		}
	case "failed":
		setStatus(StatusFailed)
		detail := strings.TrimSpace(st.FailureDetail)
		if detail == "" {
			detail = strings.TrimSpace(st.Message)
		}
		if detail == "" {
			detail = "model cache job failed"
		}
		detail = redact.Sanitize(detail)
		if entry.FailureDetail != detail {
			entry.FailureDetail = detail
			changed = true
		}
	case "not_found":
		setStatus(StatusFailed)
		detail := "model cache job not found"
		if entry.FailureDetail != detail {
			entry.FailureDetail = detail
			changed = true
		}
	}

	if changed {
		entry.UpdatedAt = now
	}
	return changed
}

func reconcileVolumeScan(
	vol store.VolumeRecord,
	entries []store.ModelCacheRecord,
	artifacts []k8s.VolumeScanArtifact,
	scannedNodes []string,
	now string,
) (updated []store.ModelCacheRecord, healed int, stale int) {
	bySubpath := make(map[string]k8s.VolumeScanArtifact, len(artifacts))
	for _, a := range artifacts {
		bySubpath[a.TargetSubpath] = a
	}
	normScannedNodes := uniqueSorted(scannedNodes)

	for _, entry := range entries {
		if entry.VolumeID != vol.ID {
			continue
		}
		if entry.Status == StatusDeleting || entry.Status == StatusPending || entry.Status == StatusDownloading {
			continue
		}
		subpath, err := CacheSubpathFor(entry.RepoID, entry.Revision)
		if err != nil {
			continue
		}

		orig := entry
		orig.ScannedNodes = uniqueSorted(entry.ScannedNodes)
		curr := orig
		art, found := bySubpath[subpath]
		present := found && art.Present

		targetNodes := normScannedNodes
		if len(targetNodes) == 0 && len(art.Nodes) > 0 {
			targetNodes = uniqueSorted(art.Nodes)
		}

		switch vol.Kind {
		case "nfs":
			if present {
				if curr.Status == StatusFailed {
					curr.Status = StatusReady
					curr.FailureDetail = ""
					healed++
				} else if curr.Status == StatusStale {
					curr.Status = StatusReady
					curr.FailureDetail = ""
				}
				if art.SizeBytes > 0 {
					curr.SizeBytes = art.SizeBytes
				}
				curr.ScannedNodes = targetNodes
			} else {
				if curr.Status == StatusReady {
					curr.Status = StatusStale
					stale++
				}
				curr.ScannedNodes = normScannedNodes
			}
		case "local-disk":
			// local-disk must NEVER self-heal failed -> ready.
			if curr.Status == StatusFailed {
				curr.ScannedNodes = normScannedNodes
			} else {
				consistent := present && artifactCoversAllNodes(art.Nodes, normScannedNodes)
				if consistent && curr.Status == StatusReady {
					if art.SizeBytes > 0 {
						curr.SizeBytes = art.SizeBytes
					}
					curr.ScannedNodes = normScannedNodes
				} else if !consistent && curr.Status == StatusReady {
					curr.Status = StatusStale
					stale++
					curr.ScannedNodes = normScannedNodes
				} else {
					if present && art.SizeBytes > 0 {
						curr.SizeBytes = art.SizeBytes
					}
					curr.ScannedNodes = normScannedNodes
				}
			}
		case "pvc":
			if present {
				if curr.Status == StatusStale {
					curr.Status = StatusReady
					curr.FailureDetail = ""
				}
				if art.SizeBytes > 0 {
					curr.SizeBytes = art.SizeBytes
				}
				curr.ScannedNodes = targetNodes
			} else {
				if curr.Status == StatusReady {
					curr.Status = StatusStale
					stale++
				}
				curr.ScannedNodes = normScannedNodes
			}
		}

		if curr.Status != orig.Status ||
			curr.FailureDetail != orig.FailureDetail ||
			curr.SizeBytes != orig.SizeBytes ||
			!reflect.DeepEqual(curr.ScannedNodes, orig.ScannedNodes) {
			curr.UpdatedAt = now
			updated = append(updated, curr)
		}
	}
	return updated, healed, stale
}

func artifactCoversAllNodes(artifactNodes, scannedNodes []string) bool {
	if len(scannedNodes) == 0 {
		return false
	}
	present := make(map[string]struct{}, len(artifactNodes))
	for _, n := range artifactNodes {
		if trimmed := strings.TrimSpace(n); trimmed != "" {
			present[trimmed] = struct{}{}
		}
	}
	for _, n := range scannedNodes {
		if _, ok := present[n]; !ok {
			return false
		}
	}
	return true
}

func uniqueSorted(items []string) []string {
	if len(items) == 0 {
		return []string{}
	}
	seen := make(map[string]struct{}, len(items))
	out := make([]string, 0, len(items))
	for _, item := range items {
		trimmed := strings.TrimSpace(item)
		if trimmed == "" {
			continue
		}
		if _, ok := seen[trimmed]; ok {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	sort.Strings(out)
	return out
}

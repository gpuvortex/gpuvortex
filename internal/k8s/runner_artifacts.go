// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package k8s

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/redact"
)

const (
	// RunnerContainerName is the required container name inside simulation runner Pods.
	RunnerContainerName = "runner"
	// ArtifactTarGzBeginMarker delimits the start of a base64-encoded tar.gz artifact payload in runner logs.
	ArtifactTarGzBeginMarker = "---GPUVORTEX_ARTIFACTS_TAR_GZ_B64_BEGIN---"
	// ArtifactTarGzEndMarker delimits the end of a base64-encoded tar.gz artifact payload in runner logs.
	ArtifactTarGzEndMarker = "---GPUVORTEX_ARTIFACTS_TAR_GZ_B64_END---"

	maxArtifactStreamBytes = 16 << 20 // 16 MiB raw log/archive stream cap
	maxArtifactTotalBytes  = 32 << 20 // 32 MiB extracted total size cap
	maxArtifactFiles       = 256
)

// ValidateArtifactRelativePath validates that raw is a safe relative artifact path
// free of absolute prefixes, drive letters, backslashes, NUL bytes, and traversal segments.
func ValidateArtifactRelativePath(raw string) (string, error) {
	if raw == "" {
		return "", errors.New("artifact path is empty")
	}
	if strings.ContainsRune(raw, '\x00') || strings.ContainsAny(raw, "\r\n") {
		return "", fmt.Errorf("artifact path %q contains control character", raw)
	}
	if strings.Contains(raw, "\\") {
		return "", fmt.Errorf("artifact path %q must not contain backslashes", raw)
	}
	if strings.HasPrefix(raw, "/") || filepath.IsAbs(raw) {
		return "", fmt.Errorf("artifact path %q must be relative", raw)
	}
	// Reject Windows-style drive prefixes like C:foo.
	if len(raw) >= 2 && ((raw[0] >= 'a' && raw[0] <= 'z') || (raw[0] >= 'A' && raw[0] <= 'Z')) && raw[1] == ':' {
		return "", fmt.Errorf("artifact path %q must not contain drive prefix", raw)
	}
	trimmed := raw
	for strings.HasPrefix(trimmed, "./") {
		trimmed = strings.TrimPrefix(trimmed, "./")
	}
	parts := strings.Split(trimmed, "/")
	cleanParts := make([]string, 0, len(parts))
	for _, seg := range parts {
		if seg == "" {
			continue
		}
		if seg == "." || seg == ".." {
			return "", fmt.Errorf("artifact path %q contains forbidden traversal segment %q", raw, seg)
		}
		cleanParts = append(cleanParts, seg)
	}
	if len(cleanParts) == 0 {
		return "", fmt.Errorf("artifact path %q has no valid segments", raw)
	}
	return strings.Join(cleanParts, "/"), nil
}

func prepareSafeDestDir(destDir string) (string, error) {
	trimmed := strings.TrimSpace(destDir)
	if trimmed == "" {
		return "", errors.New("artifact destination directory is required")
	}
	if strings.ContainsRune(trimmed, '\x00') || strings.ContainsAny(trimmed, "\r\n") {
		return "", fmt.Errorf("artifact destination directory %q contains control character", trimmed)
	}
	for _, seg := range strings.FieldsFunc(trimmed, func(r rune) bool { return r == '/' || r == '\\' }) {
		if seg == ".." {
			return "", fmt.Errorf("artifact destination directory %q must not contain traversal segment", trimmed)
		}
	}
	absDest, err := filepath.Abs(trimmed)
	if err != nil {
		return "", fmt.Errorf("resolve artifact destDir: %w", err)
	}
	if absDest == "/" {
		return "", errors.New("artifact destination directory must not be filesystem root")
	}
	if err := os.MkdirAll(absDest, 0o750); err != nil {
		return "", fmt.Errorf("create artifact destDir: %w", err)
	}
	realDest, err := filepath.EvalSymlinks(absDest)
	if err != nil {
		return "", fmt.Errorf("eval artifact destDir symlinks: %w", err)
	}
	return realDest, nil
}

func resolveContainedTarget(realDest, relPath string) (string, error) {
	cleanRel, err := ValidateArtifactRelativePath(relPath)
	if err != nil {
		return "", err
	}
	cur := realDest
	parts := strings.Split(cleanRel, "/")
	for _, seg := range parts {
		cur = filepath.Join(cur, seg)
		info, lerr := os.Lstat(cur)
		if lerr != nil {
			if os.IsNotExist(lerr) {
				continue
			}
			return "", fmt.Errorf("stat artifact path %q: %w", cleanRel, lerr)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("refusing symlink artifact component %q", cleanRel)
		}
	}
	relCheck, err := filepath.Rel(realDest, cur)
	if err != nil || relCheck == "." || relCheck == ".." || strings.HasPrefix(relCheck, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("artifact path %q escapes destination directory", cleanRel)
	}
	if realTarget, evalErr := filepath.EvalSymlinks(cur); evalErr == nil {
		realRel, relErr := filepath.Rel(realDest, realTarget)
		if relErr != nil || realRel == "." || realRel == ".." || strings.HasPrefix(realRel, ".."+string(os.PathSeparator)) {
			return "", fmt.Errorf("resolved artifact path %q escapes destination directory", cleanRel)
		}
	} else if !os.IsNotExist(evalErr) {
		return "", fmt.Errorf("eval artifact target %q: %w", cleanRel, evalErr)
	}
	return cur, nil
}

func ensureContainedDir(realDest, dirPath string) error {
	rel, err := filepath.Rel(realDest, dirPath)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return fmt.Errorf("artifact directory %q escapes destination directory", dirPath)
	}
	if rel == "." {
		return nil
	}
	cur := realDest
	for _, seg := range strings.Split(filepath.ToSlash(rel), "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("invalid artifact directory segment %q", seg)
		}
		cur = filepath.Join(cur, seg)
		info, lerr := os.Lstat(cur)
		if lerr != nil {
			if os.IsNotExist(lerr) {
				if mkErr := os.Mkdir(cur, 0o750); mkErr != nil && !os.IsExist(mkErr) {
					return fmt.Errorf("create artifact directory %q: %w", seg, mkErr)
				}
				continue
			}
			return fmt.Errorf("stat artifact directory %q: %w", seg, lerr)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("refusing symlink directory component %q", seg)
		}
		if !info.IsDir() {
			return fmt.Errorf("artifact path component %q is not a directory", seg)
		}
	}
	return nil
}

// ExtractTarSafe extracts a tar stream strictly inside destDir, rejecting traversal paths,
// absolute paths, symlinks, hard links, special files, and excessive file counts/sizes.
func ExtractTarSafe(r io.Reader, destDir string) ([]string, error) {
	realDest, err := prepareSafeDestDir(destDir)
	if err != nil {
		return nil, err
	}

	tr := tar.NewReader(r)
	var (
		extracted  []string
		totalBytes int64
		fileCount  int
	)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("read tar entry: %w", err)
		}
		switch hdr.Typeflag {
		case tar.TypeDir:
			trimmedName := strings.TrimSuffix(hdr.Name, "/")
			for strings.HasPrefix(trimmedName, "./") {
				trimmedName = strings.TrimPrefix(trimmedName, "./")
			}
			if trimmedName == "" || trimmedName == "." {
				continue
			}
			targetPath, err := resolveContainedTarget(realDest, trimmedName)
			if err != nil {
				return nil, err
			}
			if err := ensureContainedDir(realDest, targetPath); err != nil {
				return nil, err
			}
		case tar.TypeReg, tar.TypeRegA:
			cleanRel, err := ValidateArtifactRelativePath(hdr.Name)
			if err != nil {
				return nil, err
			}
			fileCount++
			if fileCount > maxArtifactFiles {
				return nil, fmt.Errorf("artifact archive exceeds maximum file count (%d)", maxArtifactFiles)
			}
			if hdr.Size < 0 || hdr.Size > maxArtifactTotalBytes || totalBytes+hdr.Size > maxArtifactTotalBytes {
				return nil, fmt.Errorf("artifact archive exceeds maximum extracted size (%d bytes)", maxArtifactTotalBytes)
			}
			targetPath, err := resolveContainedTarget(realDest, cleanRel)
			if err != nil {
				return nil, err
			}
			if err := ensureContainedDir(realDest, filepath.Dir(targetPath)); err != nil {
				return nil, err
			}
			out, err := os.OpenFile(targetPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
			if err != nil {
				return nil, fmt.Errorf("create artifact file %q: %w", cleanRel, err)
			}
			written, copyErr := io.Copy(out, io.LimitReader(tr, maxArtifactTotalBytes-totalBytes+1))
			closeErr := out.Close()
			if copyErr != nil {
				_ = os.Remove(targetPath)
				return nil, fmt.Errorf("write artifact file %q: %w", cleanRel, copyErr)
			}
			if closeErr != nil {
				_ = os.Remove(targetPath)
				return nil, fmt.Errorf("close artifact file %q: %w", cleanRel, closeErr)
			}
			totalBytes += written
			if totalBytes > maxArtifactTotalBytes {
				_ = os.Remove(targetPath)
				return nil, fmt.Errorf("artifact archive exceeds maximum extracted size (%d bytes)", maxArtifactTotalBytes)
			}
			realTarget, evalErr := filepath.EvalSymlinks(targetPath)
			if evalErr != nil {
				_ = os.Remove(targetPath)
				return nil, fmt.Errorf("verify extracted artifact %q: %w", cleanRel, evalErr)
			}
			realRel, relErr := filepath.Rel(realDest, realTarget)
			if relErr != nil || realRel == "." || realRel == ".." || strings.HasPrefix(realRel, ".."+string(os.PathSeparator)) {
				_ = os.Remove(targetPath)
				return nil, fmt.Errorf("extracted artifact %q escaped destination directory", cleanRel)
			}
			extracted = append(extracted, cleanRel)
		default:
			return nil, fmt.Errorf("refusing unsupported tar entry type %q for %q", string(hdr.Typeflag), hdr.Name)
		}
	}
	sort.Strings(extracted)
	return extracted, nil
}

// WriteArtifactFilesSafe writes a map of relative filenames to contents strictly inside destDir.
func WriteArtifactFilesSafe(files map[string][]byte, destDir string) ([]string, error) {
	realDest, err := prepareSafeDestDir(destDir)
	if err != nil {
		return nil, err
	}
	if len(files) > maxArtifactFiles {
		return nil, fmt.Errorf("artifact set exceeds maximum file count (%d)", maxArtifactFiles)
	}
	keys := make([]string, 0, len(files))
	for k := range files {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	var (
		written    []string
		totalBytes int64
	)
	for _, relRaw := range keys {
		data := files[relRaw]
		cleanRel, err := ValidateArtifactRelativePath(relRaw)
		if err != nil {
			return nil, err
		}
		totalBytes += int64(len(data))
		if totalBytes > maxArtifactTotalBytes {
			return nil, fmt.Errorf("artifact set exceeds maximum total size (%d bytes)", maxArtifactTotalBytes)
		}
		targetPath, err := resolveContainedTarget(realDest, cleanRel)
		if err != nil {
			return nil, err
		}
		if err := ensureContainedDir(realDest, filepath.Dir(targetPath)); err != nil {
			return nil, err
		}
		if err := os.WriteFile(targetPath, data, 0o600); err != nil {
			return nil, fmt.Errorf("write artifact %q: %w", cleanRel, err)
		}
		realTarget, evalErr := filepath.EvalSymlinks(targetPath)
		if evalErr != nil {
			_ = os.Remove(targetPath)
			return nil, fmt.Errorf("verify artifact %q: %w", cleanRel, evalErr)
		}
		realRel, relErr := filepath.Rel(realDest, realTarget)
		if relErr != nil || realRel == "." || realRel == ".." || strings.HasPrefix(realRel, ".."+string(os.PathSeparator)) {
			_ = os.Remove(targetPath)
			return nil, fmt.Errorf("artifact %q escaped destination directory", cleanRel)
		}
		written = append(written, cleanRel)
	}
	sort.Strings(written)
	return written, nil
}

// ExtractPodArtifactsFromStream extracts runner artifacts from a marker-delimited base64 tar.gz stream,
// a raw tar.gz stream, a raw tar stream, or falls back to saving sanitized runner.log.
func ExtractPodArtifactsFromStream(raw []byte, destDir string) ([]string, error) {
	if len(raw) > maxArtifactStreamBytes {
		return nil, fmt.Errorf("artifact stream exceeds maximum allowed size (%d bytes)", maxArtifactStreamBytes)
	}

	// 1. Marker-delimited base64-encoded tar.gz payload.
	if beginIdx := bytes.Index(raw, []byte(ArtifactTarGzBeginMarker)); beginIdx >= 0 {
		rest := raw[beginIdx+len(ArtifactTarGzBeginMarker):]
		endIdx := bytes.Index(rest, []byte(ArtifactTarGzEndMarker))
		if endIdx < 0 {
			return nil, errors.New("unterminated base64 artifact payload in runner logs")
		}
		encoded := stripASCIIWhitespace(rest[:endIdx])
		decoded, err := base64.StdEncoding.DecodeString(string(encoded))
		if err != nil {
			return nil, fmt.Errorf("decode base64 artifact payload: %w", err)
		}
		gzr, err := gzip.NewReader(bytes.NewReader(decoded))
		if err != nil {
			return nil, fmt.Errorf("open gzip artifact payload: %w", err)
		}
		defer gzr.Close()
		return ExtractTarSafe(io.LimitReader(gzr, maxArtifactTotalBytes+1), destDir)
	}

	// 2. Raw gzip-compressed tar archive (magic bytes 0x1f 0x8b).
	if len(raw) >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
		gzr, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			return nil, fmt.Errorf("open raw gzip artifact archive: %w", err)
		}
		defer gzr.Close()
		return ExtractTarSafe(io.LimitReader(gzr, maxArtifactTotalBytes+1), destDir)
	}

	// 3. Raw uncompressed tar archive ("ustar" magic at offset 257).
	if len(raw) >= 262 && string(raw[257:262]) == "ustar" {
		return ExtractTarSafe(bytes.NewReader(raw), destDir)
	}

	// 4. Fallback: store non-empty sanitized runner log text.
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return []string{}, nil
	}
	sanitized := redact.Sanitize(string(trimmed)) + "\n"
	return WriteArtifactFilesSafe(map[string][]byte{
		"runner.log": []byte(sanitized),
	}, destDir)
}

func stripASCIIWhitespace(in []byte) []byte {
	out := make([]byte, 0, len(in))
	for _, b := range in {
		if b == ' ' || b == '\t' || b == '\r' || b == '\n' {
			continue
		}
		out = append(out, b)
	}
	return out
}

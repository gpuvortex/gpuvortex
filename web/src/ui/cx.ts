// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

export function cx(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(' ');
}

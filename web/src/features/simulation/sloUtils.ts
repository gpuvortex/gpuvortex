// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type { SLOTargets } from '../../api/client';

export type SLOKey = keyof SLOTargets;

export type SLOFormState = Record<SLOKey, string>;

export const EMPTY_SLO_FORM: SLOFormState = {
  avgTtftMs: '',
  p95TtftMs: '',
  p99TtftMs: '',
  avgTpotMs: '',
  p95TpotMs: '',
  p99TpotMs: '',
  avgE2eMs: '',
  p95E2eMs: '',
  p99E2eMs: '',
};

export const SLO_FIELD_META: Array<{ key: SLOKey; label: string; placeholder: string }> = [
  { key: 'avgTtftMs', label: 'TTFT Avg (ms)', placeholder: 'e.g. 120' },
  { key: 'p95TtftMs', label: 'TTFT P95 (ms)', placeholder: 'e.g. 250' },
  { key: 'p99TtftMs', label: 'TTFT P99 (ms)', placeholder: 'e.g. 400' },
  { key: 'avgTpotMs', label: 'TPOT Avg (ms)', placeholder: 'e.g. 20' },
  { key: 'p95TpotMs', label: 'TPOT P95 (ms)', placeholder: 'e.g. 30' },
  { key: 'p99TpotMs', label: 'TPOT P99 (ms)', placeholder: 'e.g. 45' },
  { key: 'avgE2eMs', label: 'E2E Avg (ms)', placeholder: 'e.g. 5000' },
  { key: 'p95E2eMs', label: 'E2E P95 (ms)', placeholder: 'e.g. 8000' },
  { key: 'p99E2eMs', label: 'E2E P99 (ms)', placeholder: 'e.g. 12000' },
];

export const NON_ADDITIVE_PERCENTILES_FALLBACK =
  'Latency percentiles (TTFT, TPOT, E2E P95/P99) are measured exclusively at whole-graph scope from end-to-end client observations and are never summed or averaged across Dynamo roles.';

export function parseSLOTargetsFromForm(form: SLOFormState): { targets?: SLOTargets; error?: string } {
  const out: SLOTargets = {};
  let hasAny = false;
  for (const field of SLO_FIELD_META) {
    const raw = form[field.key].trim();
    if (!raw) continue;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed) || parsed <= 0) {
      return { error: `${field.label} must be a positive number.` };
    }
    out[field.key] = parsed;
    hasAny = true;
  }
  return { targets: hasAny ? out : undefined };
}

export function isActiveSimulationStatus(status: string): boolean {
  const normalized = status.trim().toLowerCase();
  return normalized === 'pending' || normalized === 'starting' || normalized === 'running';
}

const CANONICAL_ROLE_ORDER = ['frontend', 'prefill', 'decode', 'worker'];

export function canonicalSortRoles(roles: Iterable<string>): string[] {
  const unique = Array.from(new Set(roles)).filter(Boolean);
  return unique.sort((a, b) => {
    const ia = CANONICAL_ROLE_ORDER.indexOf(a);
    const ib = CANONICAL_ROLE_ORDER.indexOf(b);
    if (ia >= 0 && ib >= 0) return ia - ib;
    if (ia >= 0) return -1;
    if (ib >= 0) return 1;
    return a.localeCompare(b);
  });
}

export function roleDisplayName(role: string): string {
  switch (role) {
    case 'graph':
      return 'Whole Graph (DynamoGraphDeployment)';
    case 'frontend':
      return 'Frontend';
    case 'prefill':
      return 'Prefill';
    case 'decode':
      return 'Decode';
    case 'worker':
      return 'Worker';
    default:
      return role ? role.charAt(0).toUpperCase() + role.slice(1) : 'Unknown';
  }
}

export function pickPreferredLiveRole(roles: string[]): string {
  const ordered = ['decode', 'worker', 'prefill', 'frontend'];
  for (const candidate of ordered) {
    if (roles.includes(candidate)) return candidate;
  }
  return roles[0] || '';
}

export function formatNumber(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value.toFixed(decimals);
}

export function formatMs(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return `${value.toFixed(decimals)} ms`;
}

export function formatRatioPct(ratio: number | null | undefined, decimals = 1): string {
  if (ratio === null || ratio === undefined || !Number.isFinite(ratio)) return '—';
  return `${(ratio * 100).toFixed(decimals)}%`;
}

export function formatTimestampShort(iso?: string): string {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().slice(11, 19);
}

export function formatDateTimeCompact(iso?: string): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${d.toISOString().slice(0, 10)} ${d.toISOString().slice(11, 19)} UTC`;
}

export function formatWindowDuration(startIso?: string, endIso?: string): string {
  if (!startIso || !endIso) return '—';
  const start = new Date(startIso).getTime();
  const end = new Date(endIso).getTime();
  if (Number.isNaN(start) || Number.isNaN(end) || end < start) return '—';
  const secs = Math.round((end - start) / 1000);
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
}

export function formatBottleneckCategory(category: string): string {
  switch (category) {
    case 'kv_transfer_saturation':
      return 'KV Transfer Saturation';
    case 'queue_contention':
      return 'Queue Contention';
    case 'prefill_bound':
      return 'Prefill Bound';
    case 'decode_bound':
      return 'Decode Bound';
    case 'pod_skew':
      return 'Pod Skew';
    case 'memory_pressure':
      return 'Memory Pressure';
    case 'thermal_throttle':
      return 'Thermal Throttle';
    case 'clock_skew':
      return 'Clock Skew';
    default:
      return category.replace(/_/g, ' ');
  }
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
}

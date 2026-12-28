// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type { HTMLAttributes } from 'react';
import { CircleCheck, CircleX, Clock3, Minus, TriangleAlert } from 'lucide-react';
import { cx } from './cx';

export type BadgeTone = 'neutral' | 'brand' | 'success' | 'info' | 'warning' | 'danger';
export type BadgeSize = 'xs' | 'sm' | 'md';

const TONES: Record<BadgeTone, string> = {
  neutral: 'bg-theme-bg text-theme-muted border border-theme-border',
  brand: 'bg-accent-tint text-accent',
  success: 'bg-ready-bg text-ready',
  info: 'bg-progress-bg text-progress',
  warning: 'bg-warning-bg text-warning',
  danger: 'bg-danger-bg text-danger',
};

const SIZES: Record<BadgeSize, string> = {
  xs: 'min-h-5 px-1.5 text-xs',
  sm: 'min-h-5 px-2 py-0.5 text-xs',
  md: 'min-h-6 px-2.5 py-1 text-sm',
};

const STATUS_ICONS: Record<BadgeTone, typeof Minus> = {
  neutral: Minus,
  brand: CircleCheck,
  success: CircleCheck,
  info: Clock3,
  warning: TriangleAlert,
  danger: CircleX,
};

export interface BadgeProps extends HTMLAttributes<HTMLSpanElement> {
  tone?: BadgeTone;
  size?: BadgeSize;
}

export function Badge({ tone = 'neutral', size = 'sm', className, children, ...props }: BadgeProps) {
  return (
    <span
      className={cx(
        'inline-flex items-center gap-1.5 rounded font-semibold select-none whitespace-nowrap',
        TONES[tone],
        SIZES[size],
        className,
      )}
      {...props}
    >
      {children}
    </span>
  );
}

const STATUS_MAP: Record<string, { tone: BadgeTone; label: string }> = {
  ready: { tone: 'success', label: 'Ready' },
  running: { tone: 'success', label: 'Running' },
  active: { tone: 'success', label: 'Active' },
  healthy: { tone: 'success', label: 'Healthy' },
  verified: { tone: 'success', label: 'Verified' },
  cached: { tone: 'success', label: 'Cached' },
  planned: { tone: 'brand', label: 'Planned' },
  deploying: { tone: 'info', label: 'Deploying' },
  starting: { tone: 'info', label: 'Starting' },
  progressing: { tone: 'info', label: 'Progressing' },
  pending: { tone: 'info', label: 'Pending' },
  downloading: { tone: 'info', label: 'Downloading' },
  info: { tone: 'info', label: 'Info' },
  succeeded: { tone: 'success', label: 'Succeeded' },
  enabled: { tone: 'success', label: 'Enabled' },
  met: { tone: 'success', label: 'SLO Met' },
  stale: { tone: 'warning', label: 'Stale' },
  expired: { tone: 'warning', label: 'Expired' },
  stopped: { tone: 'warning', label: 'Stopped' },
  deleting: { tone: 'warning', label: 'Deleting' },
  deleted: { tone: 'neutral', label: 'Deleted' },
  off: { tone: 'neutral', label: 'Off' },
  degraded: { tone: 'warning', label: 'Degraded' },
  warning: { tone: 'warning', label: 'Warning' },
  unverified: { tone: 'warning', label: 'Unverified' },
  pressured: { tone: 'warning', label: 'Pressured' },
  unschedulable: { tone: 'warning', label: 'Unschedulable' },
  none: { tone: 'neutral', label: 'None' },
  not_found: { tone: 'neutral', label: 'Not Found' },
  not_configured: { tone: 'neutral', label: 'Not Configured' },
  available: { tone: 'success', label: 'Available' },
  supported: { tone: 'success', label: 'Supported' },
  canceled: { tone: 'warning', label: 'Canceled' },
  offline: { tone: 'danger', label: 'Offline' },
  'not-ready': { tone: 'danger', label: 'Not Ready' },
  unavailable: { tone: 'danger', label: 'Unavailable' },
  unsupported: { tone: 'danger', label: 'Unsupported' },
  delete_failed: { tone: 'danger', label: 'Delete Failed' },
  critical: { tone: 'danger', label: 'Critical' },
  violated: { tone: 'danger', label: 'Violated' },
  failed: { tone: 'danger', label: 'Failed' },
  error: { tone: 'danger', label: 'Error' },
};

export interface StatusBadgeProps extends Omit<BadgeProps, 'tone'> {
  status: string;
  label?: string;
}

export function StatusBadge({ status, label, size = 'sm', className, ...props }: StatusBadgeProps) {
  const key = status.trim().toLowerCase();
  const meta = STATUS_MAP[key] || {
    tone: 'neutral' as BadgeTone,
    label: status ? status.charAt(0).toUpperCase() + status.slice(1) : 'Unknown',
  };
  const Icon = STATUS_ICONS[meta.tone] || Minus;

  return (
    <Badge tone={meta.tone} size={size} className={className} {...props}>
      <Icon className="h-3 w-3 shrink-0" aria-hidden="true" />
      <span>{label || meta.label}</span>
    </Badge>
  );
}

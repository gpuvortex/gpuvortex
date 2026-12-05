// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from 'react';
import { cx } from './cx';

export type StatTone = 'neutral' | 'brand' | 'success' | 'info' | 'warning' | 'danger';

const TONE_STYLES: Record<StatTone, { icon: string; value: string }> = {
  neutral: {
    icon: 'bg-theme-bg text-theme-muted border border-theme-border',
    value: 'text-theme-text',
  },
  brand: {
    icon: 'bg-accent-tint text-accent',
    value: 'text-accent',
  },
  success: {
    icon: 'bg-ready-bg text-ready',
    value: 'text-ready',
  },
  info: {
    icon: 'bg-progress-bg text-progress',
    value: 'text-progress',
  },
  warning: {
    icon: 'bg-warning-bg text-warning',
    value: 'text-warning',
  },
  danger: {
    icon: 'bg-danger-bg text-danger',
    value: 'text-danger',
  },
};

export interface StatCardProps {
  title: string;
  value: ReactNode;
  icon?: ReactNode;
  hint?: string;
  tone?: StatTone;
  className?: string;
}

export function StatCard({ title, value, icon, hint, tone = 'neutral', className }: StatCardProps) {
  const styles = TONE_STYLES[tone];

  return (
    <div
      className={cx(
        'rounded-lg border border-theme-border bg-theme-card p-5 flex items-start gap-3.5 transition-colors duration-[120ms]',
        className,
      )}
    >
      {icon && <div className={cx('rounded-lg p-2.5 shrink-0', styles.icon)}>{icon}</div>}
      <div className="min-w-0 flex-1">
        <div className="text-xs font-medium text-theme-muted">{title}</div>
        <div className={cx('mt-1 text-[28px] leading-tight font-bold tabular-nums', styles.value)}>{value}</div>
        {hint && <div className="mt-1 text-xs text-theme-muted">{hint}</div>}
      </div>
    </div>
  );
}

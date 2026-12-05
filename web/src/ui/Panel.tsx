// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type { HTMLAttributes, ReactNode } from 'react';
import { cx } from './cx';

export type PanelPadding = 'none' | 'sm' | 'md';
export type PanelTone = 'surface' | 'inset' | 'accent';

const PADDING: Record<PanelPadding, string> = {
  none: 'p-0',
  sm: 'p-4',
  md: 'p-6',
};

const TONES: Record<PanelTone, string> = {
  surface: 'bg-theme-card',
  inset: 'bg-theme-bg',
  accent: 'bg-accent-tint',
};

export interface PanelProps extends HTMLAttributes<HTMLDivElement> {
  title?: string;
  subtitle?: string;
  actions?: ReactNode;
  padding?: PanelPadding;
  tone?: PanelTone;
}

export function Panel({
  title,
  subtitle,
  actions,
  padding = 'md',
  tone = 'surface',
  className,
  children,
  ...props
}: PanelProps) {
  return (
    <div
      className={cx(
        'border border-theme-border rounded-lg transition-colors duration-[120ms]',
        TONES[tone],
        PADDING[padding],
        className,
      )}
      {...props}
    >
      {(title || subtitle || actions) && (
        <div
          className={cx(
            'flex min-w-0 flex-wrap items-center justify-between gap-3 mb-4',
            padding === 'none' && 'p-4 mb-0 border-b border-theme-border',
          )}
        >
          <div className="min-w-0">
            {title && <h3 className="text-[20px] leading-tight font-semibold tracking-tight text-theme-text">{title}</h3>}
            {subtitle && <p className="mt-1 text-xs text-theme-muted">{subtitle}</p>}
          </div>
          {actions && <div className="flex max-w-full flex-wrap items-center gap-2">{actions}</div>}
        </div>
      )}
      {children}
    </div>
  );
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from 'react';
import { cx } from './cx';

interface EmptyStateProps {
  icon?: ReactNode;
  title: string;
  description?: string;
  action?: ReactNode;
  className?: string;
}

export function EmptyState({ icon, title, description, action, className }: EmptyStateProps) {
  return (
    <div className={cx('flex flex-col items-center justify-center text-center gap-2 py-10 px-6', className)}>
      {icon && (
        <div className="mb-1 flex h-12 w-12 items-center justify-center rounded-lg bg-accent-tint text-accent">
          {icon}
        </div>
      )}
      <div className="text-sm font-semibold text-theme-text">{title}</div>
      {description && <p className="max-w-sm text-xs leading-relaxed text-theme-muted">{description}</p>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

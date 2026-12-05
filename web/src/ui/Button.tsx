// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { forwardRef, type ButtonHTMLAttributes } from 'react';
import { Loader2 } from 'lucide-react';
import { cx } from './cx';

export type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'dangerOutline';
export type ButtonSize = 'xs' | 'sm' | 'md' | 'icon';

const VARIANTS: Record<ButtonVariant, string> = {
  primary: 'border-transparent bg-accent text-accent-ink hover:bg-[var(--brand-accent-hover)]',
  secondary: 'border-control-line bg-theme-card text-theme-text hover:bg-theme-bg',
  ghost: 'border-transparent bg-transparent text-theme-muted hover:bg-accent-tint hover:text-accent',
  danger: 'border-transparent bg-danger text-white hover:brightness-95',
  dangerOutline: 'border-danger/50 bg-transparent text-danger hover:bg-danger-bg',
};

const SIZES: Record<ButtonSize, string> = {
  xs: 'min-h-8 px-2.5 py-1 text-xs rounded-lg gap-1',
  sm: 'min-h-11 px-3 py-2 text-sm rounded-lg gap-1.5',
  md: 'min-h-11 px-4 py-2 text-sm rounded-lg gap-2',
  icon: 'h-9 w-9 p-2 rounded-lg',
};

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  isLoading?: boolean;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = 'primary', size = 'sm', isLoading = false, disabled, className, children, type = 'button', ...props },
  ref,
) {
  return (
    <button
      ref={ref}
      type={type}
      disabled={disabled || isLoading}
      className={cx(
        'inline-flex items-center justify-center border font-semibold transition-colors duration-[120ms] whitespace-nowrap',
        'disabled:opacity-50 disabled:pointer-events-none',
        VARIANTS[variant],
        SIZES[size],
        className,
      )}
      {...props}
    >
      {isLoading && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
      {children}
    </button>
  );
});

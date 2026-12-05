// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import {
  forwardRef,
  type ComponentType,
  type InputHTMLAttributes,
  type LabelHTMLAttributes,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from 'react';
import { AlertCircle } from 'lucide-react';
import { cx } from './cx';

const FIELD_BASE =
  'w-full min-h-11 rounded-lg border border-control-line bg-theme-card px-3 py-2 text-sm text-theme-text ' +
  'placeholder:text-theme-muted hover:border-accent focus:border-accent focus:outline-none ' +
  'disabled:opacity-50 disabled:cursor-not-allowed transition-colors duration-[120ms]';

export function FieldLabel({ className, children, ...props }: LabelHTMLAttributes<HTMLLabelElement>) {
  return (
    <label className={cx('block text-xs font-semibold text-theme-text mb-1.5', className)} {...props}>
      {children}
    </label>
  );
}

export interface TextInputProps extends InputHTMLAttributes<HTMLInputElement> {
  icon?: ComponentType<{ className?: string; 'aria-hidden'?: boolean }>;
  hasError?: boolean;
}

export const TextInput = forwardRef<HTMLInputElement, TextInputProps>(function TextInput(
  { className, icon: Icon, hasError, ...props },
  ref,
) {
  if (!Icon) {
    return (
      <input
        ref={ref}
        aria-invalid={hasError || undefined}
        className={cx(FIELD_BASE, hasError && 'border-danger focus:border-danger', className)}
        {...props}
      />
    );
  }
  return (
    <div className="relative">
      <Icon
        className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-theme-muted"
        aria-hidden
      />
      <input
        ref={ref}
        aria-invalid={hasError || undefined}
        className={cx(FIELD_BASE, 'pl-9', hasError && 'border-danger focus:border-danger', className)}
        {...props}
      />
    </div>
  );
});

export interface SelectInputProps extends SelectHTMLAttributes<HTMLSelectElement> {
  hasError?: boolean;
}

export const SelectInput = forwardRef<HTMLSelectElement, SelectInputProps>(function SelectInput(
  { className, hasError, children, ...props },
  ref,
) {
  return (
    <select
      ref={ref}
      aria-invalid={hasError || undefined}
      className={cx(FIELD_BASE, hasError && 'border-danger focus:border-danger', className)}
      {...props}
    >
      {children}
    </select>
  );
});

export interface TextAreaProps extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  hasError?: boolean;
}

export const TextArea = forwardRef<HTMLTextAreaElement, TextAreaProps>(function TextArea(
  { className, hasError, rows = 3, ...props },
  ref,
) {
  return (
    <textarea
      ref={ref}
      rows={rows}
      aria-invalid={hasError || undefined}
      className={cx(
        FIELD_BASE,
        'min-h-[4.5rem] font-mono text-xs leading-relaxed',
        hasError && 'border-danger focus:border-danger',
        className,
      )}
      {...props}
    />
  );
});

export function FormError({ message, className }: { message?: string; className?: string }) {
  if (!message) return null;
  return (
    <div
      role="alert"
      className={cx(
        'flex items-center gap-2 rounded-lg border border-danger/30 bg-danger-bg px-3 py-2 text-xs font-medium text-danger',
        className,
      )}
    >
      <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span>{message}</span>
    </div>
  );
}

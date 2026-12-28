// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { cx } from '../../ui';

export interface PublisherLogoProps {
  publisher: string;
  size?: number;
  className?: string;
}

function getMonogram(publisher: string): string {
  const parts = publisher
    .trim()
    .split(/[\s\-_/]+/)
    .filter(Boolean);
  if (parts.length === 0) return 'M';
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
}

export function PublisherLogo({ publisher, size = 32, className }: PublisherLogoProps) {
  const key = publisher.trim().toLowerCase();

  let mark: React.ReactNode = null;
  if (key.includes('qwen')) {
    mark = (
      <svg viewBox="0 0 24 24" className="h-[62%] w-[62%]" fill="none" aria-hidden="true">
        <path
          d="M12 3L19.5 7.3V16.7L12 21L4.5 16.7V7.3L12 3Z"
          stroke="currentColor"
          strokeWidth="1.9"
          strokeLinejoin="round"
        />
        <circle cx="12" cy="12" r="3" fill="currentColor" />
      </svg>
    );
  } else if (key.includes('deepseek')) {
    mark = (
      <svg viewBox="0 0 24 24" className="h-[62%] w-[62%]" fill="none" aria-hidden="true">
        <path
          d="M4 15.5C6.2 10.2 10.8 7 16.8 6.5C19 6.3 20.4 7.7 19.6 9.8C18.5 12.6 15.2 15.6 10.2 16.5L8 19L7.2 16.2L4 15.5Z"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinejoin="round"
        />
        <circle cx="15.2" cy="10.2" r="1.2" fill="currentColor" />
      </svg>
    );
  } else if (key.includes('meta')) {
    mark = (
      <svg viewBox="0 0 24 24" className="h-[64%] w-[64%]" fill="none" aria-hidden="true">
        <path
          d="M3.5 15.2C3.5 11.4 5.4 8 7.8 8C9.8 8 11 10.1 12 12C13 10.1 14.2 8 16.2 8C18.6 8 20.5 11.4 20.5 15.2C20.5 17 19.4 18 18 18C16.2 18 14.8 16.1 12 12C9.2 16.1 7.8 18 6 18C4.6 18 3.5 17 3.5 15.2Z"
          stroke="currentColor"
          strokeWidth="1.9"
          strokeLinejoin="round"
        />
      </svg>
    );
  } else if (key.includes('mistral')) {
    mark = (
      <svg viewBox="0 0 24 24" className="h-[62%] w-[62%]" fill="currentColor" aria-hidden="true">
        <rect x="3" y="5" width="4" height="4" />
        <rect x="17" y="5" width="4" height="4" />
        <rect x="3" y="10" width="8" height="4" />
        <rect x="13" y="10" width="8" height="4" />
        <rect x="3" y="15" width="4" height="4" />
        <rect x="10" y="15" width="4" height="4" />
        <rect x="17" y="15" width="4" height="4" />
      </svg>
    );
  } else if (key.includes('google') || key.includes('gemma')) {
    mark = (
      <svg viewBox="0 0 24 24" className="h-[62%] w-[62%]" fill="none" aria-hidden="true">
        <path
          d="M12 3.5L14.4 9.6L20.5 12L14.4 14.4L12 20.5L9.6 14.4L3.5 12L9.6 9.6L12 3.5Z"
          fill="currentColor"
        />
      </svg>
    );
  } else if (key.includes('nvidia')) {
    mark = (
      <svg viewBox="0 0 24 24" className="h-[64%] w-[64%]" fill="none" aria-hidden="true">
        <path
          d="M4 12C6.4 8.2 9.4 6.5 12.6 6.5C16.2 6.5 18.8 8.6 20 12C18.8 15.4 16.2 17.5 12.6 17.5C9.4 17.5 6.4 15.8 4 12Z"
          stroke="currentColor"
          strokeWidth="1.9"
          strokeLinejoin="round"
        />
        <circle cx="12.5" cy="12" r="2.6" fill="currentColor" />
      </svg>
    );
  } else if (key.includes('baai')) {
    mark = (
      <svg viewBox="0 0 24 24" className="h-[62%] w-[62%]" fill="none" aria-hidden="true">
        <rect x="4" y="4" width="7" height="7" rx="1.5" stroke="currentColor" strokeWidth="1.8" />
        <rect x="13" y="4" width="7" height="7" rx="1.5" fill="currentColor" />
        <rect x="4" y="13" width="7" height="7" rx="1.5" fill="currentColor" />
        <rect x="13" y="13" width="7" height="7" rx="1.5" stroke="currentColor" strokeWidth="1.8" />
      </svg>
    );
  }

  return (
    <span
      style={{ width: size, height: size }}
      className={cx(
        'inline-flex shrink-0 items-center justify-center rounded-lg border border-theme-border bg-accent-tint text-accent font-bold text-[11px] tracking-tight select-none',
        !mark && 'bg-theme-bg text-theme-text',
        className,
      )}
      aria-label={`${publisher} logo`}
      role="img"
    >
      {mark || getMonogram(publisher)}
    </span>
  );
}

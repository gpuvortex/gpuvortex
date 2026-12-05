// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { cx } from './cx';

interface VortexMarkProps {
  size?: number;
  className?: string;
}

export function VortexMark({ size = 24, className }: VortexMarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className={cx('shrink-0 text-[#1E8E8E] dark:text-[#56C2C7]', className)}
    >
      <circle cx="16" cy="16" r="13.5" stroke="currentColor" strokeOpacity="0.22" strokeWidth="1.5" />
      <path
        d="M16 4.5C21.8 4.5 26.5 9.2 26.5 15C26.5 19.3 23.6 22.9 19.6 24.1"
        stroke="currentColor"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
      <path
        d="M16 27.5C10.2 27.5 5.5 22.8 5.5 17C5.5 12.7 8.4 9.1 12.4 7.9"
        stroke="currentColor"
        strokeOpacity="0.82"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
      <path
        d="M16 9.2C19.6 9.2 22.5 12.1 22.5 15.7C22.5 18.7 20.1 21.1 17.1 21.1C14.7 21.1 12.8 19.2 12.8 16.8C12.8 14.9 14.3 13.4 16.2 13.4"
        stroke="currentColor"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
      <circle cx="16.2" cy="16.2" r="2" fill="currentColor" />
    </svg>
  );
}

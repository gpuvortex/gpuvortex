// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { cx } from './cx';

export interface DualRangeSliderProps {
  id: string;
  label: string;
  min: number;
  max: number;
  step?: number;
  value: [number, number];
  onChange: (next: [number, number]) => void;
  formatValue?: (val: number) => string;
  minAriaLabel?: string;
  maxAriaLabel?: string;
  className?: string;
}

export function DualRangeSlider({
  id,
  label,
  min,
  max,
  step = 1,
  value,
  onChange,
  formatValue = (v) => String(v),
  minAriaLabel,
  maxAriaLabel,
  className,
}: DualRangeSliderProps) {
  const safeMax = max > min ? max : min + step;
  const low = Math.max(min, Math.min(value[0], value[1], safeMax));
  const high = Math.min(safeMax, Math.max(value[1], low, min));
  const span = safeMax - min;
  const leftPct = ((low - min) / span) * 100;
  const rightPct = ((high - min) / span) * 100;
  const minOnTop = low > min + span * 0.5;

  return (
    <div className={cx('space-y-2', className)}>
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="font-semibold text-theme-text">{label}</span>
        <span
          data-testid={`${id}-range-label`}
          className="font-mono tabular-nums text-theme-muted"
        >
          {formatValue(low)} – {formatValue(high)}
        </span>
      </div>

      <div className="relative h-6 flex items-center">
        <div className="absolute inset-x-0 h-1.5 rounded-full bg-theme-border" />
        <div
          className="absolute h-1.5 rounded-full bg-accent"
          style={{
            left: `${leftPct}%`,
            width: `${Math.max(0, rightPct - leftPct)}%`,
          }}
        />
        <input
          id={`${id}-min`}
          type="range"
          min={min}
          max={safeMax}
          step={step}
          value={low}
          aria-label={minAriaLabel || `${label} minimum`}
          aria-valuemin={min}
          aria-valuemax={high}
          aria-valuenow={low}
          onChange={(e) => {
            const nextLow = Math.min(Number(e.target.value), high);
            onChange([nextLow, high]);
          }}
          className={cx(
            'gv-dual-range absolute inset-0 w-full h-6',
            minOnTop ? 'z-20' : 'z-10',
          )}
        />
        <input
          id={`${id}-max`}
          type="range"
          min={min}
          max={safeMax}
          step={step}
          value={high}
          aria-label={maxAriaLabel || `${label} maximum`}
          aria-valuemin={low}
          aria-valuemax={safeMax}
          aria-valuenow={high}
          onChange={(e) => {
            const nextHigh = Math.max(Number(e.target.value), low);
            onChange([low, nextHigh]);
          }}
          className={cx(
            'gv-dual-range absolute inset-0 w-full h-6',
            minOnTop ? 'z-10' : 'z-20',
          )}
        />
      </div>
    </div>
  );
}

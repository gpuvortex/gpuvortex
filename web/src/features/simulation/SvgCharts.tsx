// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type { LatencyBreakdown, MetricPoint } from '../../api/client';
import { Badge, cx } from '../../ui';
import { formatMs, formatNumber, formatTimestampShort } from './sloUtils';

export interface SparklineSeries {
  label: string;
  points: MetricPoint[];
  colorVar: string;
  scale?: number;
}

export interface SparklineChartProps {
  title: string;
  subtitle?: string;
  series: SparklineSeries[];
  unit?: string;
  decimals?: number;
  minY?: number;
  maxY?: number;
  testId?: string;
  className?: string;
}

const CHART_WIDTH = 360;
const CHART_HEIGHT = 128;
const PAD_LEFT = 46;
const PAD_RIGHT = 12;
const PAD_TOP = 14;
const PAD_BOTTOM = 24;
const PLOT_W = CHART_WIDTH - PAD_LEFT - PAD_RIGHT;
const PLOT_H = CHART_HEIGHT - PAD_TOP - PAD_BOTTOM;

export function SparklineChart({
  title,
  subtitle,
  series,
  unit = '',
  decimals = 1,
  minY,
  maxY,
  testId,
  className,
}: SparklineChartProps) {
  const normalizedSeries = series.map((s) => {
    const scale = s.scale ?? 1;
    const values = s.points
      .filter((p) => Number.isFinite(p.value))
      .map((p) => ({ timestamp: p.timestamp, value: p.value * scale }));
    return { ...s, points: values };
  });

  const allPoints = normalizedSeries.flatMap((s) => s.points);
  const hasPoints = allPoints.length > 0;

  let domainMin = minY !== undefined ? minY : 0;
  let domainMax = maxY !== undefined ? maxY : 1;

  if (hasPoints) {
    const vals = allPoints.map((p) => p.value);
    const dataMin = Math.min(...vals);
    const dataMax = Math.max(...vals);
    domainMin = minY !== undefined ? minY : Math.min(0, dataMin);
    domainMax = maxY !== undefined ? maxY : dataMax;
    if (domainMax <= domainMin) {
      const pad = Math.max(1, Math.abs(domainMin) * 0.1);
      domainMin = minY !== undefined ? minY : Math.max(0, domainMin - pad);
      domainMax = domainMax + pad;
    } else if (maxY === undefined) {
      domainMax = domainMax * 1.08;
    }
  }

  const spanY = Math.max(1e-6, domainMax - domainMin);
  const toY = (v: number) => {
    const clamped = Math.max(domainMin, Math.min(domainMax, v));
    return PAD_TOP + PLOT_H - ((clamped - domainMin) / spanY) * PLOT_H;
  };
  const toX = (idx: number, total: number) => {
    if (total <= 1) return PAD_LEFT + PLOT_W / 2;
    return PAD_LEFT + (idx / (total - 1)) * PLOT_W;
  };

  const primarySeries = normalizedSeries[0];
  const latestPrimary =
    primarySeries && primarySeries.points.length > 0
      ? primarySeries.points[primarySeries.points.length - 1].value
      : null;

  const firstTs = primarySeries?.points[0]?.timestamp;
  const lastTs = primarySeries?.points[primarySeries.points.length - 1]?.timestamp;
  const midY = (domainMin + domainMax) / 2;
  const singleSeries = normalizedSeries.length === 1;

  const buildPolyline = (pts: MetricPoint[]) => {
    if (pts.length === 1) {
      const y = toY(pts[0].value);
      return `${PAD_LEFT.toFixed(1)},${y.toFixed(1)} ${(PAD_LEFT + PLOT_W).toFixed(1)},${y.toFixed(1)}`;
    }
    return pts.map((p, idx) => `${toX(idx, pts.length).toFixed(1)},${toY(p.value).toFixed(1)}`).join(' ');
  };

  const buildAreaPath = (pts: MetricPoint[]) => {
    const baselineY = PAD_TOP + PLOT_H;
    if (pts.length === 1) {
      const y = toY(pts[0].value);
      return `M ${PAD_LEFT},${baselineY} L ${PAD_LEFT},${y.toFixed(1)} L ${PAD_LEFT + PLOT_W},${y.toFixed(1)} L ${PAD_LEFT + PLOT_W},${baselineY} Z`;
    }
    const lineCoords = pts.map((p, idx) => `${toX(idx, pts.length).toFixed(1)},${toY(p.value).toFixed(1)}`);
    return `M ${PAD_LEFT},${baselineY} L ${lineCoords.join(' L ')} L ${PAD_LEFT + PLOT_W},${baselineY} Z`;
  };

  const fmtTick = (v: number) => {
    if (Math.abs(v) >= 10000) return `${(v / 1000).toFixed(0)}k`;
    if (Math.abs(v) >= 100) return v.toFixed(0);
    return v.toFixed(decimals > 1 ? 1 : decimals);
  };

  return (
    <div
      data-testid={testId}
      className={cx(
        'rounded-lg border border-theme-border bg-theme-bg p-3.5 flex flex-col gap-2 min-w-0',
        className,
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="truncate text-xs font-semibold text-theme-text">{title}</div>
          {subtitle && <div className="truncate text-[11px] text-theme-muted">{subtitle}</div>}
        </div>
        <div className="shrink-0 text-right font-mono text-xs font-semibold tabular-nums text-theme-text">
          {latestPrimary !== null ? `${formatNumber(latestPrimary, decimals)}${unit ? ` ${unit}` : ''}` : '—'}
        </div>
      </div>

      {hasPoints ? (
        <svg
          viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
          className="w-full h-32 block"
          role="img"
          aria-label={`${title} time series chart`}
        >
          {[domainMax, midY, domainMin].map((tickVal, idx) => {
            const y = toY(tickVal);
            return (
              <g key={idx}>
                <line
                  x1={PAD_LEFT}
                  y1={y}
                  x2={PAD_LEFT + PLOT_W}
                  y2={y}
                  stroke="var(--chart-grid)"
                  strokeWidth="1"
                  strokeDasharray={idx === 2 ? undefined : '3 3'}
                />
                <text
                  x={PAD_LEFT - 6}
                  y={y + 3}
                  textAnchor="end"
                  fontSize="10"
                  fill="var(--chart-label)"
                  style={{ fontVariantNumeric: 'tabular-nums' }}
                >
                  {fmtTick(tickVal)}
                </text>
              </g>
            );
          })}

          {singleSeries && primarySeries.points.length > 0 && (
            <path d={buildAreaPath(primarySeries.points)} fill="var(--chart-fill)" fillOpacity="0.22" />
          )}

          {normalizedSeries.map((s) => {
            if (s.points.length === 0) return null;
            const lastPt = s.points[s.points.length - 1];
            const lastX = s.points.length === 1 ? PAD_LEFT + PLOT_W : toX(s.points.length - 1, s.points.length);
            const lastY = toY(lastPt.value);
            return (
              <g key={s.label}>
                <polyline
                  points={buildPolyline(s.points)}
                  fill="none"
                  stroke={s.colorVar}
                  strokeWidth="2"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
                <circle cx={lastX} cy={lastY} r="3" fill={s.colorVar} />
              </g>
            );
          })}

          {firstTs && (
            <text x={PAD_LEFT} y={CHART_HEIGHT - 6} textAnchor="start" fontSize="10" fill="var(--chart-label)">
              {formatTimestampShort(firstTs)}
            </text>
          )}
          {lastTs && (
            <text
              x={PAD_LEFT + PLOT_W}
              y={CHART_HEIGHT - 6}
              textAnchor="end"
              fontSize="10"
              fill="var(--chart-label)"
            >
              {formatTimestampShort(lastTs)}
            </text>
          )}
        </svg>
      ) : (
        <div className="h-32 flex items-center justify-center rounded border border-dashed border-theme-border text-xs text-theme-muted">
          No telemetry samples in window
        </div>
      )}

      {normalizedSeries.length > 1 && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-theme-muted">
          {normalizedSeries.map((s) => {
            const latest = s.points.length > 0 ? s.points[s.points.length - 1].value : null;
            return (
              <span key={s.label} className="inline-flex items-center gap-1.5 tabular-nums">
                <span
                  className="inline-block h-2 w-2 rounded-sm shrink-0"
                  style={{ backgroundColor: s.colorVar }}
                  aria-hidden="true"
                />
                <span>{s.label}</span>
                {latest !== null && (
                  <span className="font-mono text-theme-text">
                    {formatNumber(latest, decimals)}
                    {unit ? ` ${unit}` : ''}
                  </span>
                )}
              </span>
            );
          })}
        </div>
      )}
    </div>
  );
}

interface BreakdownSegmentDef {
  key: string;
  label: string;
  ms: number | null;
  share: number;
  colorVar: string;
}

const BAR_WIDTH = 640;
const BAR_HEIGHT = 44;
const BAR_Y = 8;
const BAR_H = 26;

export function LatencyBreakdownChart({
  breakdown,
  testId = 'latency-breakdown-chart',
}: {
  breakdown: LatencyBreakdown;
  testId?: string;
}) {
  const segments: BreakdownSegmentDef[] = [
    { key: 'queue', label: 'Queue', ms: breakdown.queueMs, share: breakdown.queueShare, colorVar: 'var(--chart-series-3)' },
    { key: 'prefill', label: 'Prefill', ms: breakdown.prefillMs, share: breakdown.prefillShare, colorVar: 'var(--chart-series-1)' },
    {
      key: 'kvTransfer',
      label: 'KV Transfer',
      ms: breakdown.kvTransferMs,
      share: breakdown.kvTransferShare,
      colorVar: 'var(--chart-series-5)',
    },
    { key: 'decode', label: 'Decode', ms: breakdown.decodeMs, share: breakdown.decodeShare, colorVar: 'var(--chart-series-2)' },
  ];

  const hasData = breakdown.totalMs !== null && Number.isFinite(breakdown.totalMs) && breakdown.totalMs > 0;
  const shareSum = segments.reduce((acc, seg) => acc + Math.max(0, seg.share), 0);
  const norm = shareSum > 0 ? shareSum : 1;

  let curX = 0;
  const rects = segments.map((seg, idx) => {
    const rawW = (Math.max(0, seg.share) / norm) * BAR_WIDTH;
    const width = idx === segments.length - 1 ? Math.max(0, BAR_WIDTH - curX) : rawW;
    const x = curX;
    curX += width;
    return { ...seg, x, width };
  });

  return (
    <div data-testid={testId} className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold text-theme-text">Whole-Graph Latency Phase Breakdown</span>
          {breakdown.estimated && (
            <Badge tone="info" size="xs">
              Estimated
            </Badge>
          )}
        </div>
        <div className="font-mono text-xs font-semibold tabular-nums text-theme-text">
          Total: {formatMs(breakdown.totalMs, 1)}
        </div>
      </div>

      {hasData ? (
        <svg
          viewBox={`0 0 ${BAR_WIDTH} ${BAR_HEIGHT}`}
          className="w-full h-11 block"
          role="img"
          aria-label="Whole-graph latency phase breakdown stacked bar"
        >
          <rect x={0} y={BAR_Y} width={BAR_WIDTH} height={BAR_H} rx={6} fill="var(--bg-primary)" />
          <clipPath id="latency-bar-clip">
            <rect x={0} y={BAR_Y} width={BAR_WIDTH} height={BAR_H} rx={6} />
          </clipPath>
          <g clipPath="url(#latency-bar-clip)">
            {rects.map((seg) =>
              seg.width > 0.5 ? (
                <rect key={seg.key} x={seg.x} y={BAR_Y} width={seg.width} height={BAR_H} fill={seg.colorVar}>
                  <title>{`${seg.label}: ${formatMs(seg.ms, 1)} (${(seg.share * 100).toFixed(1)}%)`}</title>
                </rect>
              ) : null,
            )}
          </g>
        </svg>
      ) : (
        <div className="rounded-lg border border-dashed border-theme-border bg-theme-bg px-4 py-4 text-xs text-theme-muted">
          Latency breakdown unavailable — client end-to-end metrics have not been recorded for this run.
        </div>
      )}

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
        {segments.map((seg) => (
          <div
            key={seg.key}
            className="rounded-lg border border-theme-border bg-theme-bg px-3 py-2 flex flex-col gap-1"
          >
            <div className="flex items-center gap-1.5 text-xs font-semibold text-theme-text">
              <span
                className="inline-block h-2.5 w-2.5 rounded-sm shrink-0"
                style={{ backgroundColor: seg.colorVar }}
                aria-hidden="true"
              />
              <span>{seg.label}</span>
            </div>
            <div className="flex items-baseline justify-between gap-2 font-mono text-xs tabular-nums">
              <span className="font-semibold text-theme-text">{formatMs(seg.ms, 1)}</span>
              <span className="text-theme-muted">{(seg.share * 100).toFixed(1)}%</span>
            </div>
          </div>
        ))}
      </div>

      {breakdown.note && <p className="text-xs text-theme-muted leading-relaxed">{breakdown.note}</p>}
    </div>
  );
}

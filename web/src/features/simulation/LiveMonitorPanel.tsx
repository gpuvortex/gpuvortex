// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RefreshCw, Square, TriangleAlert } from 'lucide-react';
import { api, type SimulationRun, type SimulationTelemetryResponse } from '../../api/client';
import { Badge, Button, FieldLabel, FormError, Panel, SelectInput, StatusBadge } from '../../ui';
import { SparklineChart } from './SvgCharts';
import {
  canonicalSortRoles,
  formatNumber,
  formatRatioPct,
  formatWindowDuration,
  isActiveSimulationStatus,
  pickPreferredLiveRole,
  roleDisplayName,
} from './sloUtils';

interface LiveMonitorPanelProps {
  run: SimulationRun;
  onStopRun: (runId: string) => Promise<void>;
}

const LIVE_POLL_INTERVAL_MS = 2500;

export function LiveMonitorPanel({ run, onStopRun }: LiveMonitorPanelProps) {
  const [telemetry, setTelemetry] = useState<SimulationTelemetryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selectedRole, setSelectedRole] = useState('');
  const [stopping, setStopping] = useState(false);

  const requestSeqRef = useRef(0);
  const isActive = isActiveSimulationStatus(run.status);

  const fetchLive = useCallback(
    async (silent = false) => {
      const seq = ++requestSeqRef.current;
      if (!silent) setLoading(true);
      try {
        const res = await api.getSimulationTelemetryLive(run.id, { windowSeconds: 300, stepSeconds: 15 });
        if (requestSeqRef.current !== seq) return;
        setTelemetry(res);
        setError('');
      } catch (err) {
        if (requestSeqRef.current !== seq) return;
        setError(err instanceof Error ? err.message : 'Failed to load live simulation telemetry');
      } finally {
        if (requestSeqRef.current === seq) setLoading(false);
      }
    },
    [run.id],
  );

  useEffect(() => {
    setTelemetry(null);
    setError('');
    void fetchLive(false);

    if (!isActive) return;
    const timer = window.setInterval(() => {
      void fetchLive(true);
    }, LIVE_POLL_INTERVAL_MS);
    return () => {
      window.clearInterval(timer);
    };
  }, [fetchLive, isActive]);

  const availableRoles = useMemo(() => {
    if (!telemetry) return [];
    return canonicalSortRoles(Object.keys(telemetry.roles));
  }, [telemetry]);

  useEffect(() => {
    if (availableRoles.length === 0) return;
    if (!selectedRole || !availableRoles.includes(selectedRole)) {
      setSelectedRole(pickPreferredLiveRole(availableRoles));
    }
  }, [availableRoles, selectedRole]);

  const roleTelemetry = selectedRole && telemetry ? telemetry.roles[selectedRole] : undefined;
  const activeStatus = telemetry?.status || run.status;

  async function handleStop() {
    setStopping(true);
    try {
      await onStopRun(run.id);
      await fetchLive(true);
    } finally {
      setStopping(false);
    }
  }

  return (
    <Panel
      title="Live Telemetry Monitor"
      subtitle={`Streaming serving and NVIDIA DCGM snapshots for ${run.id} (${run.config.traceId})`}
      actions={
        <>
          <StatusBadge status={activeStatus} />
          {isActive && (
            <Badge tone="info" size="sm">
              Polling {LIVE_POLL_INTERVAL_MS / 1000}s
            </Badge>
          )}
          <Button variant="secondary" size="xs" onClick={() => void fetchLive(false)} isLoading={loading}>
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Refresh</span>
          </Button>
          {isActive && (
            <Button variant="dangerOutline" size="xs" onClick={() => void handleStop()} isLoading={stopping}>
              <Square className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Stop Simulation</span>
            </Button>
          )}
        </>
      }
    >
      <div className="space-y-4">
        {telemetry?.clockSkewWarning && (
          <div
            role="alert"
            data-testid="live-clock-skew-warning"
            className="flex items-start gap-2 rounded-lg border border-warning/40 bg-warning-bg px-4 py-3 text-xs text-warning"
          >
            <TriangleAlert className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
            <div className="space-y-0.5">
              <div className="font-semibold">
                Clock Skew Detected ({telemetry.clockSkewSeconds >= 0 ? '+' : ''}
                {telemetry.clockSkewSeconds.toFixed(2)}s)
              </div>
              <div>{telemetry.clockSkewWarning}</div>
            </div>
          </div>
        )}

        {error && <FormError message={error} />}

        {telemetry && (
          <>
            <div className="flex flex-wrap items-end justify-between gap-3 rounded-lg border border-theme-border bg-theme-bg px-4 py-3">
              <div className="w-full sm:w-64">
                <FieldLabel htmlFor="live-role-select">Inspect Role</FieldLabel>
                <SelectInput
                  id="live-role-select"
                  value={selectedRole}
                  onChange={(e) => setSelectedRole(e.target.value)}
                  disabled={availableRoles.length === 0}
                >
                  {availableRoles.map((role) => (
                    <option key={role} value={role}>
                      {roleDisplayName(role)}
                    </option>
                  ))}
                </SelectInput>
              </div>
              <div className="text-xs text-theme-muted tabular-nums font-mono">
                Window: {formatWindowDuration(telemetry.windowStart, telemetry.windowEnd)} · Total GPUs:{' '}
                <span className="font-semibold text-theme-text">{telemetry.graphScope.totalGpus}</span>
              </div>
            </div>

            {roleTelemetry && (
              <>
                <div className="grid gap-3 grid-cols-2 sm:grid-cols-3 lg:grid-cols-5">
                  <MetricTile label="Throughput" value={`${formatNumber(roleTelemetry.serving.throughputTokSec, 1)} tok/s`} />
                  <MetricTile label="Running Requests" value={formatNumber(roleTelemetry.serving.runningRequests, 1)} />
                  <MetricTile label="Queue Depth" value={formatNumber(roleTelemetry.serving.queueDepth, 1)} />
                  <MetricTile label="KV Cache Usage" value={formatRatioPct(roleTelemetry.serving.kvCacheUsageRatio)} />
                  <MetricTile label="Prefix Cache Hit" value={formatRatioPct(roleTelemetry.serving.prefixCacheHitRatio)} />
                </div>

                <div className="grid gap-3 grid-cols-2 sm:grid-cols-4">
                  <MetricTile label="DCGM GPU Util" value={`${formatNumber(roleTelemetry.hardware.gpuUtilizationPct, 1)}%`} />
                  <MetricTile
                    label="DCGM GPU Memory"
                    value={`${formatNumber(roleTelemetry.hardware.gpuMemoryUsedMiB, 0)} / ${formatNumber(roleTelemetry.hardware.gpuMemoryTotalMiB, 0)} MiB`}
                  />
                  <MetricTile label="DCGM Power" value={`${formatNumber(roleTelemetry.hardware.gpuPowerWatts, 1)} W`} />
                  <MetricTile label="DCGM Temperature" value={`${formatNumber(roleTelemetry.hardware.gpuTemperatureC, 1)} °C`} />
                </div>

                <div className="grid gap-4 md:grid-cols-2">
                  <SparklineChart
                    title="Serving Throughput"
                    subtitle={`Role: ${roleDisplayName(roleTelemetry.role)}`}
                    unit="tok/s"
                    series={[
                      {
                        label: 'Throughput',
                        points: roleTelemetry.series.throughputTokSec || [],
                        colorVar: 'var(--chart-series-1)',
                      },
                    ]}
                  />
                  <SparklineChart
                    title="Requests (Running vs Waiting)"
                    subtitle={`Role: ${roleDisplayName(roleTelemetry.role)}`}
                    series={[
                      {
                        label: 'Running',
                        points: roleTelemetry.series.runningRequests || [],
                        colorVar: 'var(--chart-series-2)',
                      },
                      {
                        label: 'Waiting',
                        points: roleTelemetry.series.waitingRequests || [],
                        colorVar: 'var(--chart-series-3)',
                      },
                    ]}
                  />
                  <SparklineChart
                    title="NVIDIA DCGM GPU Utilization"
                    subtitle={`Role: ${roleDisplayName(roleTelemetry.role)}`}
                    unit="%"
                    minY={0}
                    maxY={100}
                    series={[
                      {
                        label: 'GPU Util',
                        points: roleTelemetry.series.gpuUtilizationPct || [],
                        colorVar: 'var(--chart-series-1)',
                      },
                    ]}
                  />
                  <SparklineChart
                    title="NVIDIA DCGM Power Draw"
                    subtitle={`Role: ${roleDisplayName(roleTelemetry.role)}`}
                    unit="W"
                    series={[
                      {
                        label: 'Power',
                        points: roleTelemetry.series.gpuPowerWatts || [],
                        colorVar: 'var(--chart-series-5)',
                      },
                    ]}
                  />
                </div>
              </>
            )}

            {telemetry.warnings && telemetry.warnings.length > 0 && (
              <div className="rounded-lg border border-warning/30 bg-warning-bg px-4 py-3 text-xs text-warning space-y-1">
                {telemetry.warnings.map((w) => (
                  <div key={w} className="flex items-start gap-2">
                    <TriangleAlert className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </Panel>
  );
}

function MetricTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-theme-border bg-theme-bg px-3.5 py-2.5 min-w-0">
      <div className="text-[11px] font-medium text-theme-muted truncate">{label}</div>
      <div className="mt-1 font-mono text-sm font-bold tabular-nums text-theme-text truncate">{value}</div>
    </div>
  );
}

// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';
import { Activity, Cpu, Database, HardDrive, Rocket, Server, TriangleAlert } from 'lucide-react';
import { api, type TelemetryOverview } from '../../api/client';
import { FormError, Panel, StatCard, StatusBadge, type StatTone } from '../../ui';

export function TelemetryView() {
  const [data, setData] = useState<TelemetryOverview | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .telemetryOverview()
      .then(setData)
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : 'Failed to load telemetry');
      });
  }, []);

  if (error) return <FormError message={error} />;
  if (!data) {
    return (
      <Panel padding="md">
        <p className="text-sm text-theme-muted">Loading telemetry overview...</p>
      </Panel>
    );
  }

  const cards: Array<{
    label: string;
    value: number;
    tone: StatTone;
    icon: typeof Server;
    hint: string;
  }> = [
    { label: 'Clusters', value: data.clusters, tone: 'brand', icon: Server, hint: 'Registered K8s control planes' },
    { label: 'Total GPUs', value: data.totalGpus, tone: 'success', icon: Cpu, hint: 'Discovered across nodes' },
    { label: 'Dynamo Deployments', value: data.deployments, tone: 'info', icon: Rocket, hint: 'Active graph workloads' },
    { label: 'Storage Volumes', value: data.storageVolumes, tone: 'neutral', icon: HardDrive, hint: 'gpuvortex-storage PVCs' },
    { label: 'Cached Models', value: data.cachedModels, tone: 'brand', icon: Database, hint: 'Pre-warmed weights' },
  ];

  const prom = data.prometheus;
  const nodeMetrics = prom?.nodeMetrics ?? [];

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        {cards.map((card) => {
          const Icon = card.icon;
          return (
            <StatCard
              key={card.label}
              title={card.label}
              value={card.value}
              tone={card.tone}
              hint={card.hint}
              icon={<Icon className="h-5 w-5" aria-hidden="true" />}
            />
          );
        })}
      </div>

      {data.warnings && data.warnings.length > 0 && (
        <div
          role="alert"
          className="rounded-lg border border-warning/30 bg-warning-bg px-4 py-3 text-xs text-warning space-y-1.5"
        >
          {data.warnings.map((w) => (
            <div key={w} className="flex items-start gap-2">
              <TriangleAlert className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}

      <Panel
        title="Monitoring Stack Components"
        subtitle="Live Service and Deployment discovery across registered Kubernetes clusters."
      >
        <div className="grid gap-3 md:grid-cols-3">
          {data.stackComponents.map((comp) => (
            <div
              key={comp.name}
              className="rounded-lg border border-theme-border bg-theme-bg px-4 py-3 flex flex-col justify-between gap-2.5 min-h-[76px]"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="truncate text-sm font-semibold text-theme-text">{comp.name}</div>
                  <div className="text-xs font-mono text-theme-muted">source: {comp.source}</div>
                </div>
                <StatusBadge status={comp.status} />
              </div>
              {(comp.namespace || comp.serviceName) && (
                <div className="text-xs font-mono text-accent truncate">
                  {comp.namespace ? `${comp.namespace}/` : ''}
                  {comp.serviceName || comp.name}
                </div>
              )}
              {comp.detail && <div className="text-xs text-theme-muted break-words">{comp.detail}</div>}
            </div>
          ))}
        </div>
      </Panel>

      {prom && (
        <Panel
          title="Prometheus Metrics Probe"
          subtitle="Instant PromQL reachability and matched DCGM accelerator telemetry per cluster node."
          actions={<StatusBadge status={prom.status} />}
        >
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2 text-theme-muted">
                <Activity className="h-4 w-4 text-accent shrink-0" aria-hidden="true" />
                <span>{prom.detail || (prom.reachable ? 'Prometheus reachable' : 'Prometheus not configured')}</span>
              </div>
              {prom.endpoint && <span className="font-mono text-theme-text break-all">{prom.endpoint}</span>}
            </div>

            {nodeMetrics.length > 0 && (
              <div className="overflow-x-auto rounded-lg border border-theme-border">
                <table className="w-full text-left text-xs border-collapse">
                  <thead className="bg-theme-bg text-theme-muted border-b border-theme-border">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Cluster</th>
                      <th className="px-3 py-2 font-semibold">Node</th>
                      <th className="px-3 py-2 font-semibold">Matched Label</th>
                      <th className="px-3 py-2 font-semibold text-right">GPU Util %</th>
                      <th className="px-3 py-2 font-semibold text-right">VRAM Used (MiB)</th>
                      <th className="px-3 py-2 font-semibold text-right">VRAM Free (MiB)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-theme-border">
                    {nodeMetrics.map((m) => (
                      <tr key={`${m.clusterId}:${m.nodeName}`} className="bg-theme-card">
                        <td className="px-3 py-2 text-theme-text">{m.clusterName}</td>
                        <td className="px-3 py-2 font-mono text-theme-text">{m.nodeName}</td>
                        <td className="px-3 py-2 font-mono text-theme-muted">{m.matchedLabel || '—'}</td>
                        <td className="px-3 py-2 font-mono tabular-nums text-right text-theme-text">
                          {m.gpuUtilizationPct !== undefined ? `${m.gpuUtilizationPct.toFixed(1)}%` : '—'}
                        </td>
                        <td className="px-3 py-2 font-mono tabular-nums text-right text-theme-text">
                          {m.memoryUsedMiB !== undefined ? m.memoryUsedMiB.toFixed(1) : '—'}
                        </td>
                        <td className="px-3 py-2 font-mono tabular-nums text-right text-theme-text">
                          {m.memoryFreeMiB !== undefined ? m.memoryFreeMiB.toFixed(1) : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </Panel>
      )}
    </div>
  );
}

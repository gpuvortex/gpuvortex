// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';
import { Cpu, Database, HardDrive, Rocket, Server } from 'lucide-react';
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

      <Panel
        title="Monitoring Stack Components"
        subtitle="Health and telemetry collection sources discovered across managed clusters."
      >
        <div className="grid gap-3 sm:grid-cols-3">
          {data.stackComponents.map((comp) => (
            <div
              key={comp.name}
              className="rounded-lg border border-theme-border bg-theme-bg px-4 py-3 flex items-center justify-between gap-3 min-h-[52px]"
            >
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold text-theme-text">{comp.name}</div>
                <div className="text-xs font-mono text-theme-muted">source: {comp.source}</div>
              </div>
              <StatusBadge status={comp.status} />
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}

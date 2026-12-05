// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Database, HardDrive, Trash2 } from 'lucide-react';
import { api, type ClusterRecord, type ModelCacheRecord, type VolumeRecord } from '../../api/client';
import {
  Badge,
  Button,
  EmptyState,
  FieldLabel,
  FormError,
  Panel,
  SelectInput,
  StatusBadge,
  TextInput,
} from '../../ui';

export function StorageView() {
  const [clusters, setClusters] = useState<ClusterRecord[]>([]);
  const [volumes, setVolumes] = useState<VolumeRecord[]>([]);
  const [models, setModels] = useState<ModelCacheRecord[]>([]);
  const [clusterId, setClusterId] = useState('');
  const [name, setName] = useState('shared-models');
  const [kind, setKind] = useState<'local-disk' | 'nfs' | 'pvc'>('local-disk');
  const [path, setPath] = useState('/mnt/models');
  const [repoId, setRepoId] = useState('Qwen/Qwen3-8B');
  const [error, setError] = useState('');
  const [creatingVolume, setCreatingVolume] = useState(false);
  const [cachingModel, setCachingModel] = useState(false);

  const refresh = useCallback(async () => {
    const [clsRes, volRes, mdlRes] = await Promise.all([
      api.listClusters(),
      api.listVolumes(),
      api.listModels(),
    ]);
    setClusters(clsRes.items);
    setVolumes(volRes.items);
    setModels(mdlRes.items);
    if (!clusterId && clsRes.items.length > 0) setClusterId(clsRes.items[0].id);
  }, [clusterId]);

  useEffect(() => {
    refresh().catch((err: unknown) => setError(err instanceof Error ? err.message : 'Load failed'));
  }, [refresh]);

  async function handleCreateVolume(event: FormEvent) {
    event.preventDefault();
    setError('');
    setCreatingVolume(true);
    try {
      await api.createVolume({
        clusterId,
        name,
        kind,
        namespace: 'gpuvortex-storage',
        capacity: '200Gi',
        path,
      });
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Create volume failed');
    } finally {
      setCreatingVolume(false);
    }
  }

  async function handleCacheModel(event: FormEvent) {
    event.preventDefault();
    setError('');
    setCachingModel(true);
    try {
      await api.createModel({
        clusterId,
        volumeId: volumes[0]?.id || '',
        repoId,
        revision: 'main',
      });
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cache model failed');
    } finally {
      setCachingModel(false);
    }
  }

  return (
    <div className="space-y-6">
      <FormError message={error} />

      <div className="grid gap-6 lg:grid-cols-2">
        <Panel
          title="Register Storage Volume"
          subtitle="Provision backing storage in the gpuvortex-storage namespace."
        >
          <form onSubmit={handleCreateVolume} className="space-y-4">
            <div>
              <FieldLabel htmlFor="vol-cluster">Cluster</FieldLabel>
              <SelectInput
                id="vol-cluster"
                value={clusterId}
                onChange={(e) => setClusterId(e.target.value)}
                required
              >
                <option value="">Select cluster...</option>
                {clusters.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </SelectInput>
            </div>

            <div>
              <FieldLabel htmlFor="vol-name">Volume Name</FieldLabel>
              <TextInput
                id="vol-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="shared-models"
                required
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <FieldLabel htmlFor="vol-kind">Storage Kind</FieldLabel>
                <SelectInput
                  id="vol-kind"
                  value={kind}
                  onChange={(e) => setKind(e.target.value as typeof kind)}
                >
                  <option value="local-disk">local-disk</option>
                  <option value="nfs">nfs</option>
                  <option value="pvc">pvc</option>
                </SelectInput>
              </div>
              <div>
                <FieldLabel htmlFor="vol-path">Mount Path</FieldLabel>
                <TextInput
                  id="vol-path"
                  value={path}
                  onChange={(e) => setPath(e.target.value)}
                  placeholder="/mnt/models"
                />
              </div>
            </div>

            <div className="flex justify-end">
              <Button
                type="submit"
                variant="primary"
                size="md"
                disabled={!clusterId}
                isLoading={creatingVolume}
              >
                Create Volume
              </Button>
            </div>
          </form>
        </Panel>

        <Panel
          title="Cache HuggingFace Model"
          subtitle="Pre-warm model weights onto a registered storage volume."
        >
          <form onSubmit={handleCacheModel} className="space-y-4">
            <div>
              <FieldLabel htmlFor="cache-repo">HuggingFace Repository</FieldLabel>
              <TextInput
                id="cache-repo"
                value={repoId}
                onChange={(e) => setRepoId(e.target.value)}
                placeholder="org/model"
                required
              />
            </div>

            <div className="rounded-lg border border-theme-border bg-theme-bg px-3 py-2.5 text-xs text-theme-muted">
              Target volume:{' '}
              <span className="font-mono text-theme-text">
                {volumes[0]?.name || 'Default cluster volume'}
              </span>
            </div>

            <div className="flex justify-end">
              <Button
                type="submit"
                variant="primary"
                size="md"
                disabled={!clusterId}
                isLoading={cachingModel}
              >
                Download to Cache
              </Button>
            </div>
          </form>
        </Panel>
      </div>

      <Panel
        title="Storage Volumes"
        subtitle={`${volumes.length} volume${volumes.length === 1 ? '' : 's'} registered`}
        padding="none"
      >
        {volumes.length === 0 ? (
          <EmptyState
            icon={<HardDrive className="h-5 w-5" />}
            title="No storage volumes yet"
            description="Register a local-disk, NFS, or PVC volume above to store cached model weights."
          />
        ) : (
          <div className="divide-y divide-theme-border">
            {volumes.map((v) => (
              <div
                key={v.id}
                className="px-5 py-3.5 min-h-[52px] flex items-center justify-between gap-4 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
              >
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-theme-text">{v.name}</span>
                    <span className="text-xs font-mono text-theme-muted">{v.namespace}</span>
                    <Badge tone="neutral" size="xs">
                      {v.kind}
                    </Badge>
                  </div>
                  <div className="text-xs text-theme-muted font-mono">
                    {v.capacity} · {v.path || 'dynamic'}
                  </div>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => api.deleteVolume(v.id).then(refresh)}
                  title="Delete volume"
                  aria-label={`Delete volume ${v.name}`}
                  className="hover:text-danger hover:bg-danger-bg shrink-0"
                >
                  <Trash2 className="h-4 w-4" />
                </Button>
              </div>
            ))}
          </div>
        )}
      </Panel>

      <Panel
        title="Cached Models"
        subtitle={`${models.length} cached model artifact${models.length === 1 ? '' : 's'}`}
        padding="none"
      >
        {models.length === 0 ? (
          <EmptyState
            icon={<Database className="h-5 w-5" />}
            title="No cached models yet"
            description="Pre-warm a HuggingFace model repository above to speed up Dynamo worker startup."
          />
        ) : (
          <div className="divide-y divide-theme-border">
            {models.map((m) => (
              <div
                key={m.id}
                className="px-5 py-3.5 min-h-[52px] flex items-center justify-between gap-4 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
              >
                <span className="text-sm font-mono font-medium text-theme-text truncate">
                  {m.repoId}@{m.revision}
                </span>
                <StatusBadge status={m.status} />
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}

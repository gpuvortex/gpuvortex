// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react';
import { Database, HardDrive, RefreshCw, Trash2 } from 'lucide-react';
import {
  api,
  type CatalogModelPrefill,
  type ClusterRecord,
  type ModelCacheRecord,
  type VolumeRecord,
} from '../../api/client';
import { ModelPickerModal } from '../catalog/ModelPickerModal';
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

function formatBytes(bytes?: number): string {
  if (!bytes || bytes <= 0) return '';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let val = bytes;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val >= 10 || idx === 0 ? val.toFixed(0) : val.toFixed(1)} ${units[idx]}`;
}

function formatScanTime(raw?: string): string {
  if (!raw) return 'Not scanned yet';
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return raw;
  return d.toISOString().replace('T', ' ').slice(0, 19) + 'Z';
}

export interface StorageViewProps {
  prefill?: CatalogModelPrefill | null;
  onPrefillConsumed?: () => void;
}

export function StorageView({ prefill, onPrefillConsumed }: StorageViewProps = {}) {
  const [clusters, setClusters] = useState<ClusterRecord[]>([]);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [volumes, setVolumes] = useState<VolumeRecord[]>([]);
  const [models, setModels] = useState<ModelCacheRecord[]>([]);
  const [clusterId, setClusterId] = useState('');
  const [volumeId, setVolumeId] = useState('');
  const [name, setName] = useState('shared-models');
  const [kind, setKind] = useState<'local-disk' | 'nfs' | 'pvc'>('local-disk');
  const [path, setPath] = useState('/mnt/models');
  const [repoId, setRepoId] = useState('Qwen/Qwen3-8B');
  const [error, setError] = useState('');
  const [scanNotice, setScanNotice] = useState('');
  const [creatingVolume, setCreatingVolume] = useState(false);
  const [cachingModel, setCachingModel] = useState(false);
  const [scanningVolumeId, setScanningVolumeId] = useState('');
  const [deletingVolumeId, setDeletingVolumeId] = useState('');
  const [deletingModelId, setDeletingModelId] = useState('');

  const clusterVolumes = useMemo(
    () => (clusterId ? volumes.filter((v) => v.clusterId === clusterId) : volumes),
    [volumes, clusterId],
  );

  const volumeNameById = useMemo(() => {
    const map = new Map<string, string>();
    for (const v of volumes) map.set(v.id, v.name);
    return map;
  }, [volumes]);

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

  useEffect(() => {
    if (volumeId && clusterVolumes.some((v) => v.id === volumeId)) return;
    setVolumeId(clusterVolumes[0]?.id || '');
  }, [clusterVolumes, volumeId]);

  useEffect(() => {
    if (!prefill) return;
    setRepoId(prefill.repoId);
    onPrefillConsumed?.();
  }, [prefill, onPrefillConsumed]);

  const hasActiveJobs = useMemo(
    () => models.some((m) => m.status === 'pending' || m.status === 'downloading'),
    [models],
  );

  useEffect(() => {
    if (!hasActiveJobs) return;
    const timer = window.setInterval(() => {
      refresh().catch(() => {
        // Keep current view during transient poll errors.
      });
    }, 3000);
    return () => window.clearInterval(timer);
  }, [hasActiveJobs, refresh]);

  async function handleCreateVolume(event: FormEvent) {
    event.preventDefault();
    setError('');
    setScanNotice('');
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
    setScanNotice('');
    const targetVolumeId = volumeId || clusterVolumes[0]?.id || volumes[0]?.id || '';
    if (!targetVolumeId) {
      setError('Create or select a storage volume before caching a model.');
      return;
    }
    setCachingModel(true);
    try {
      await api.createModel({
        clusterId,
        volumeId: targetVolumeId,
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

  async function handleScanVolume(vol: VolumeRecord) {
    setError('');
    setScanNotice('');
    setScanningVolumeId(vol.id);
    try {
      const res = await api.scanStorageVolume(vol.id);
      setScanNotice(
        `Scanned ${vol.name}: ${res.scannedNodes.length} node(s), ${res.updatedEntries} updated, ${res.healedCount} healed, ${res.staleCount} stale.`,
      );
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Volume scan failed');
    } finally {
      setScanningVolumeId('');
    }
  }

  async function handleDeleteVolume(vol: VolumeRecord) {
    setError('');
    setScanNotice('');
    setDeletingVolumeId(vol.id);
    try {
      await api.deleteVolume(vol.id);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete volume failed');
    } finally {
      setDeletingVolumeId('');
    }
  }

  async function handleDeleteModel(model: ModelCacheRecord) {
    setError('');
    setScanNotice('');
    setDeletingModelId(model.id);
    try {
      await api.deleteModelCache(model.id);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete cached model failed');
    } finally {
      setDeletingModelId('');
    }
  }

  const effectiveVolumeId = volumeId || clusterVolumes[0]?.id || '';

  return (
    <div className="space-y-6">
      <FormError message={error} />

      {scanNotice && (
        <div
          role="status"
          className="rounded-lg border border-ready/30 bg-ready-bg px-4 py-2.5 text-xs font-medium text-ready tabular-nums"
        >
          {scanNotice}
        </div>
      )}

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
          subtitle="Pre-warm model weights onto a registered storage volume via a Kubernetes Job."
        >
          <form onSubmit={handleCacheModel} className="space-y-4">
            <div>
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <FieldLabel htmlFor="cache-repo" className="mb-0">HuggingFace Repository</FieldLabel>
                <button
                  type="button"
                  onClick={() => setPickerOpen(true)}
                  className="text-xs font-semibold text-accent hover:underline"
                >
                  Browse Catalog
                </button>
              </div>
              <TextInput
                id="cache-repo"
                value={repoId}
                onChange={(e) => setRepoId(e.target.value)}
                placeholder="org/model"
                required
              />
            </div>

            <div>
              <FieldLabel htmlFor="cache-volume">Target Volume</FieldLabel>
              <SelectInput
                id="cache-volume"
                value={effectiveVolumeId}
                onChange={(e) => setVolumeId(e.target.value)}
                disabled={clusterVolumes.length === 0}
              >
                {clusterVolumes.length === 0 ? (
                  <option value="">No volumes registered for cluster</option>
                ) : (
                  clusterVolumes.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name} ({v.capacity} · {v.kind})
                    </option>
                  ))
                )}
              </SelectInput>
            </div>

            <div className="flex justify-end">
              <Button
                type="submit"
                variant="primary"
                size="md"
                disabled={!clusterId || !effectiveVolumeId}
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
                    <StatusBadge status={v.status || 'ready'} size="xs" />
                  </div>
                  <div className="text-xs text-theme-muted font-mono tabular-nums">
                    {v.capacity} · {v.path || 'dynamic'} · Last scan: {formatScanTime(v.lastScanAt)}
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <Button
                    variant="secondary"
                    size="xs"
                    onClick={() => handleScanVolume(v)}
                    isLoading={scanningVolumeId === v.id}
                    disabled={v.status === 'deleting' || deletingVolumeId === v.id}
                    aria-label={`Scan volume ${v.name}`}
                  >
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Scan Volume</span>
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={() => handleDeleteVolume(v)}
                    isLoading={deletingVolumeId === v.id}
                    disabled={scanningVolumeId === v.id}
                    title="Delete volume"
                    aria-label={`Delete volume ${v.name}`}
                    className="hover:text-danger hover:bg-danger-bg shrink-0"
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                </div>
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
            {models.map((m) => {
              const sizeText = formatBytes(m.sizeBytes);
              const volLabel = volumeNameById.get(m.volumeId) || m.volumeId;
              const nodeCount = m.scannedNodes?.length || 0;
              return (
                <div
                  key={m.id}
                  className="px-5 py-3.5 min-h-[52px] space-y-2 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
                >
                  <div className="flex items-center justify-between gap-4">
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-mono font-medium text-theme-text truncate">
                          {m.repoId}@{m.revision}
                        </span>
                        <StatusBadge status={m.status} />
                      </div>
                      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs font-mono text-theme-muted tabular-nums">
                        {volLabel && <span>{volLabel}</span>}
                        {m.jobName && <span>· job: {m.jobName}</span>}
                        {sizeText && <span>· {sizeText}</span>}
                        {nodeCount > 0 && <span>· nodes: {m.scannedNodes?.join(', ')}</span>}
                      </div>
                    </div>
                    <Button
                      variant="ghost"
                      size="xs"
                      onClick={() => handleDeleteModel(m)}
                      isLoading={deletingModelId === m.id}
                      disabled={m.status === 'deleting'}
                      aria-label={`Delete cached model ${m.repoId}@${m.revision}`}
                      className="hover:text-danger hover:bg-danger-bg shrink-0"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Delete</span>
                    </Button>
                  </div>
                  {m.failureDetail && (
                    <pre className="rounded-lg border border-danger/30 bg-danger-bg px-3 py-2 text-xs font-mono text-danger whitespace-pre-wrap break-words">
                      {m.failureDetail}
                    </pre>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </Panel>

      <ModelPickerModal
        open={pickerOpen}
        onClose={() => setPickerOpen(false)}
        onSelect={(picked) => setRepoId(picked.repoId)}
      />
    </div>
  );
}

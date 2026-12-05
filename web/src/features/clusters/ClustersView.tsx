// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Server, Trash2 } from 'lucide-react';
import { api, type ClusterRecord, type DynamoPlatformStatus } from '../../api/client';
import {
  Badge,
  Button,
  EmptyState,
  FieldLabel,
  FormError,
  Panel,
  StatusBadge,
  TextArea,
  TextInput,
} from '../../ui';

export function ClustersView() {
  const [clusters, setClusters] = useState<ClusterRecord[]>([]);
  const [dynamoMap, setDynamoMap] = useState<Record<string, DynamoPlatformStatus>>({});
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [kubeconfig, setKubeconfig] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const refresh = useCallback(async () => {
    const res = await api.listClusters();
    setClusters(res.items);
    const statuses = await Promise.all(
      res.items.map(async (c) => [c.id, await api.clusterDynamo(c.id)] as const),
    );
    setDynamoMap(Object.fromEntries(statuses));
  }, []);

  useEffect(() => {
    refresh().catch((err: unknown) => setError(err instanceof Error ? err.message : 'Load failed'));
  }, [refresh]);

  async function handleCreate(event: FormEvent) {
    event.preventDefault();
    setError('');
    setSubmitting(true);
    try {
      await api.createCluster({ name, description, kubeconfig });
      setName('');
      setDescription('');
      setKubeconfig('');
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Create failed');
    } finally {
      setSubmitting(false);
    }
  }

  async function handleDelete(id: string) {
    await api.deleteCluster(id);
    await refresh();
  }

  return (
    <div className="space-y-6">
      <Panel
        title="Register Kubernetes Cluster"
        subtitle="Connect a cluster via kubeconfig or in-cluster context and probe NVIDIA Dynamo platform readiness."
      >
        <form onSubmit={handleCreate} className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <FieldLabel htmlFor="cluster-name">Cluster Name</FieldLabel>
              <TextInput
                id="cluster-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="prod-h100"
                required
              />
            </div>
            <div>
              <FieldLabel htmlFor="cluster-desc">Description</FieldLabel>
              <TextInput
                id="cluster-desc"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="Optional region or rack note"
              />
            </div>
          </div>

          <div>
            <FieldLabel htmlFor="cluster-kubeconfig">Kubeconfig YAML (Optional)</FieldLabel>
            <TextArea
              id="cluster-kubeconfig"
              rows={2}
              value={kubeconfig}
              onChange={(e) => setKubeconfig(e.target.value)}
              placeholder="Leave blank for local stub or in-cluster registration"
            />
          </div>

          <FormError message={error} />

          <div className="flex justify-end">
            <Button type="submit" variant="primary" size="md" isLoading={submitting}>
              Register Cluster
            </Button>
          </div>
        </form>
      </Panel>

      <Panel
        title="Registered Clusters"
        subtitle={`${clusters.length} cluster${clusters.length === 1 ? '' : 's'} in fleet inventory`}
        padding="none"
      >
        {clusters.length === 0 ? (
          <EmptyState
            icon={<Server className="h-5 w-5" />}
            title="No clusters registered yet"
            description="Register your first Kubernetes cluster above to discover GPU nodes and inspect NVIDIA Dynamo readiness."
          />
        ) : (
          <div className="divide-y divide-theme-border">
            {clusters.map((cluster) => {
              const dynamo = dynamoMap[cluster.id];
              return (
                <div
                  key={cluster.id}
                  className="px-5 py-4 min-h-[52px] flex items-start justify-between gap-4 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
                >
                  <div className="min-w-0 space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-theme-text">{cluster.name}</span>
                      <span className="text-xs font-mono text-theme-muted">{cluster.id}</span>
                      <StatusBadge status={cluster.ready ? 'ready' : 'offline'} />
                    </div>
                    {cluster.description && <p className="text-xs text-theme-muted">{cluster.description}</p>}
                    <div className="flex flex-wrap items-center gap-2 pt-0.5">
                      {cluster.gpus.length > 0 ? (
                        cluster.gpus.map((g, idx) => (
                          <Badge key={`${g.vendor}-${idx}`} tone="neutral" size="xs">
                            {g.totalGpus}x {g.vendor} ({g.nodeCount} nodes)
                          </Badge>
                        ))
                      ) : (
                        <Badge tone="neutral" size="xs">
                          No GPU inventory reported
                        </Badge>
                      )}
                      {dynamo && (
                        <Badge tone={dynamo.installed ? 'info' : 'warning'} size="xs">
                          Dynamo {dynamo.version} · {dynamo.namespace} — {dynamo.message}
                        </Badge>
                      )}
                    </div>
                  </div>
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={() => handleDelete(cluster.id)}
                    title="Delete cluster"
                    aria-label={`Delete cluster ${cluster.name}`}
                    className="hover:text-danger hover:bg-danger-bg shrink-0"
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                </div>
              );
            })}
          </div>
        )}
      </Panel>
    </div>
  );
}

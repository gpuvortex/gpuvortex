// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { ChevronDown, ChevronRight, RefreshCw, Server, Trash2, TriangleAlert } from 'lucide-react';
import {
  api,
  type ClusterNodesResponse,
  type ClusterRecord,
  type DynamoPlatformStatus,
  type NodeInfo,
  type NodeTaint,
} from '../../api/client';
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

function formatTaint(t: NodeTaint): string {
  return t.value ? `${t.key}=${t.value}:${t.effect}` : `${t.key}:${t.effect}`;
}

function nodeStatusKey(node: NodeInfo): string {
  if (!node.ready) return 'not-ready';
  if (node.pressureConditions.length > 0) return 'pressured';
  if (!node.schedulable) return 'unschedulable';
  return 'healthy';
}

export function ClustersView() {
  const [clusters, setClusters] = useState<ClusterRecord[]>([]);
  const [dynamoMap, setDynamoMap] = useState<Record<string, DynamoPlatformStatus>>({});
  const [nodesMap, setNodesMap] = useState<Record<string, ClusterNodesResponse>>({});
  const [nodeErrors, setNodeErrors] = useState<Record<string, string>>({});
  const [collapsedNodes, setCollapsedNodes] = useState<Record<string, boolean>>({});
  const [refreshingNodes, setRefreshingNodes] = useState<Record<string, boolean>>({});
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [kubeconfig, setKubeconfig] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const refresh = useCallback(async () => {
    const res = await api.listClusters();
    setClusters(res.items);

    const dynamoEntries = await Promise.all(
      res.items.map(async (c) => {
        try {
          return [c.id, await api.clusterDynamo(c.id)] as const;
        } catch {
          return null;
        }
      }),
    );
    const nextDynamo: Record<string, DynamoPlatformStatus> = {};
    for (const entry of dynamoEntries) {
      if (entry) nextDynamo[entry[0]] = entry[1];
    }
    setDynamoMap(nextDynamo);

    const nextNodes: Record<string, ClusterNodesResponse> = {};
    const nextNodeErrors: Record<string, string> = {};
    await Promise.all(
      res.items.map(async (c) => {
        try {
          nextNodes[c.id] = await api.getClusterNodes(c.id);
        } catch (err) {
          nextNodeErrors[c.id] = err instanceof Error ? err.message : 'Node diagnostics unavailable';
        }
      }),
    );
    setNodesMap(nextNodes);
    setNodeErrors(nextNodeErrors);
  }, []);

  useEffect(() => {
    refresh().catch((err: unknown) => setError(err instanceof Error ? err.message : 'Load failed'));
  }, [refresh]);

  async function refreshClusterNodes(id: string) {
    setRefreshingNodes((prev) => ({ ...prev, [id]: true }));
    setNodeErrors((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
    try {
      const res = await api.getClusterNodes(id);
      setNodesMap((prev) => ({ ...prev, [id]: res }));
    } catch (err) {
      setNodeErrors((prev) => ({
        ...prev,
        [id]: err instanceof Error ? err.message : 'Node diagnostics unavailable',
      }));
    } finally {
      setRefreshingNodes((prev) => ({ ...prev, [id]: false }));
    }
  }

  function toggleNodesPanel(id: string) {
    setCollapsedNodes((prev) => ({ ...prev, [id]: !prev[id] }));
  }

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
              const nodeResp = nodesMap[cluster.id];
              const nodeErr = nodeErrors[cluster.id];
              const inventoryLevel = nodeResp?.inventoryLevel || cluster.inventoryLevel || 'verified';
              const summary = nodeResp?.summary || cluster.nodeSummary;
              const warnings = Array.from(
                new Set([...(cluster.warnings || []), ...(nodeResp?.warnings || [])]),
              );
              const isExpanded = !collapsedNodes[cluster.id];
              const nodes = nodeResp?.nodes || [];

              return (
                <div
                  key={cluster.id}
                  className="px-5 py-4 min-h-[52px] space-y-3 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
                >
                  <div className="flex items-start justify-between gap-4">
                    <div className="min-w-0 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-semibold text-theme-text">{cluster.name}</span>
                        <span className="text-xs font-mono text-theme-muted">{cluster.id}</span>
                        <StatusBadge status={cluster.ready ? 'ready' : 'offline'} />
                        <StatusBadge status={inventoryLevel} />
                      </div>
                      {cluster.description && <p className="text-xs text-theme-muted">{cluster.description}</p>}
                      <div className="flex flex-wrap items-center gap-2 pt-0.5">
                        {cluster.gpus.length > 0 ? (
                          cluster.gpus.map((g, idx) => (
                            <Badge key={`${g.vendor}-${idx}`} tone="neutral" size="xs" className="tabular-nums">
                              {g.allocatableGpus}/{g.totalGpus} allocatable · {g.totalGpus}x {g.vendor} ({g.nodeCount} nodes)
                            </Badge>
                          ))
                        ) : (
                          <Badge tone="neutral" size="xs">
                            No GPU inventory reported
                          </Badge>
                        )}
                        {summary && inventoryLevel === 'verified' && (
                          <>
                            <Badge tone="success" size="xs" className="tabular-nums">
                              {summary.schedulableNodes}/{summary.totalNodes} schedulable
                            </Badge>
                            <Badge
                              tone={summary.pressuredNodes > 0 ? 'warning' : 'neutral'}
                              size="xs"
                              className="tabular-nums"
                            >
                              Pressured: {summary.pressuredNodes}
                            </Badge>
                            <Badge
                              tone={summary.taintedNodes > 0 ? 'info' : 'neutral'}
                              size="xs"
                              className="tabular-nums"
                            >
                              Tainted: {summary.taintedNodes}
                            </Badge>
                          </>
                        )}
                        {summary && summary.runtimeClasses.length > 0 && (
                          <Badge tone="brand" size="xs">
                            RuntimeClass: {summary.runtimeClasses.join(', ')}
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

                  {warnings.length > 0 && (
                    <div
                      role="status"
                      className="rounded-lg border border-warning/30 bg-warning-bg px-3 py-2 text-xs text-warning flex items-start gap-2"
                    >
                      <TriangleAlert className="h-3.5 w-3.5 mt-0.5 shrink-0" aria-hidden="true" />
                      <div className="space-y-0.5">
                        {warnings.map((w, idx) => (
                          <p key={idx}>{w}</p>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="rounded-lg border border-theme-border bg-theme-bg">
                    <div className="flex items-center justify-between gap-2 px-3 py-2 border-b border-theme-border">
                      <button
                        type="button"
                        onClick={() => toggleNodesPanel(cluster.id)}
                        className="inline-flex items-center gap-1.5 text-xs font-semibold text-theme-text hover:text-accent transition-colors duration-[120ms]"
                        aria-expanded={isExpanded}
                      >
                        {isExpanded ? (
                          <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                        )}
                        <span>Node Diagnostics</span>
                        <span className="font-mono text-theme-muted tabular-nums">({nodes.length})</span>
                      </button>
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => refreshClusterNodes(cluster.id)}
                        isLoading={Boolean(refreshingNodes[cluster.id])}
                        aria-label={`Refresh nodes for ${cluster.name}`}
                        className="h-7 px-2 text-xs"
                      >
                        <RefreshCw className="h-3 w-3 mr-1" aria-hidden="true" />
                        Refresh Nodes
                      </Button>
                    </div>

                    {isExpanded && (
                      <div className="p-3">
                        {nodeErr ? (
                          <p className="text-xs text-danger">{nodeErr}</p>
                        ) : inventoryLevel === 'unverified' && nodes.length === 0 ? (
                          <p className="text-xs text-warning">
                            Node inventory is unverified due to Kubernetes RBAC restrictions (403 Forbidden).
                            Deployment preflight gating is skipped with warnings for this cluster.
                          </p>
                        ) : nodes.length === 0 ? (
                          <p className="text-xs text-theme-muted">No nodes reported for this cluster.</p>
                        ) : (
                          <div className="divide-y divide-theme-border rounded-lg border border-theme-border bg-theme-card">
                            {nodes.map((node) => (
                              <div
                                key={node.name}
                                className="px-3 py-2.5 flex flex-wrap items-start justify-between gap-3"
                              >
                                <div className="min-w-0 space-y-1">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span className="text-xs font-mono font-semibold text-theme-text">
                                      {node.name}
                                    </span>
                                    <StatusBadge status={nodeStatusKey(node)} size="xs" />
                                    {node.gpuSku && (
                                      <Badge tone="neutral" size="xs">
                                        {node.gpuSku}
                                      </Badge>
                                    )}
                                  </div>
                                  <div className="flex flex-wrap items-center gap-1.5">
                                    {node.pressureConditions.length > 0 ? (
                                      node.pressureConditions.map((cond) => (
                                        <Badge key={cond} tone="warning" size="xs">
                                          <TriangleAlert className="h-3 w-3 shrink-0" aria-hidden="true" />
                                          {cond}
                                        </Badge>
                                      ))
                                    ) : (
                                      <Badge tone="neutral" size="xs">
                                        No pressure
                                      </Badge>
                                    )}
                                    {node.staticTaints.map((t) => (
                                      <Badge
                                        key={`static-${formatTaint(t)}`}
                                        tone="info"
                                        size="xs"
                                        className="font-mono"
                                      >
                                        Static: {formatTaint(t)}
                                      </Badge>
                                    ))}
                                    {node.conditionTaints.map((t) => (
                                      <Badge
                                        key={`cond-${formatTaint(t)}`}
                                        tone="danger"
                                        size="xs"
                                        className="font-mono"
                                      >
                                        Condition: {formatTaint(t)}
                                      </Badge>
                                    ))}
                                    {node.blockingTaints
                                      .filter(
                                        (bt) =>
                                          !node.conditionTaints.some(
                                            (ct) => formatTaint(ct) === formatTaint(bt),
                                          ),
                                      )
                                      .map((t) => (
                                        <Badge
                                          key={`block-${formatTaint(t)}`}
                                          tone="danger"
                                          size="xs"
                                          className="font-mono"
                                        >
                                          Blocking: {formatTaint(t)}
                                        </Badge>
                                      ))}
                                  </div>
                                </div>
                                <div className="text-xs font-mono text-theme-muted tabular-nums shrink-0">
                                  {node.allocatableGpus}/{node.gpuCount} GPUs
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Panel>
    </div>
  );
}

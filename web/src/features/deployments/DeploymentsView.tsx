// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Rocket, Trash2 } from 'lucide-react';
import { api, type ClusterRecord, type DeploymentRecord } from '../../api/client';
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

export function DeploymentsView() {
  const [clusters, setClusters] = useState<ClusterRecord[]>([]);
  const [deployments, setDeployments] = useState<DeploymentRecord[]>([]);
  const [clusterId, setClusterId] = useState('');
  const [name, setName] = useState('qwen3-8b');
  const [model, setModel] = useState('Qwen/Qwen3-8B');
  const [preset, setPreset] = useState<'dynamo-agg' | 'dynamo-kv-router' | 'dynamo-disagg'>('dynamo-agg');
  const [engine, setEngine] = useState<'vllm' | 'sglang' | 'trtllm'>('vllm');
  const [replicas, setReplicas] = useState(1);
  const [tp, setTp] = useState(1);
  const [preview, setPreview] = useState('');
  const [error, setError] = useState('');
  const [deploying, setDeploying] = useState(false);

  const refresh = useCallback(async () => {
    const [clsRes, depRes] = await Promise.all([api.listClusters(), api.listDeployments()]);
    setClusters(clsRes.items);
    setDeployments(depRes.items);
    if (!clusterId && clsRes.items.length > 0) setClusterId(clsRes.items[0].id);
  }, [clusterId]);

  useEffect(() => {
    refresh().catch((err: unknown) => setError(err instanceof Error ? err.message : 'Load failed'));
  }, [refresh]);

  async function handlePreview() {
    setError('');
    try {
      const res = await api.previewDeployment({
        name,
        clusterId: clusterId || undefined,
        model,
        preset,
        engine,
        replicas,
        tensorParallelSize: tp,
      });
      setPreview(res.manifest);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Preview failed');
    }
  }

  async function handleCreate(event: FormEvent) {
    event.preventDefault();
    setError('');
    setDeploying(true);
    try {
      await api.createDeployment({
        name,
        clusterId,
        model,
        preset,
        engine,
        replicas,
        tensorParallelSize: tp,
      });
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Deploy failed');
    } finally {
      setDeploying(false);
    }
  }

  async function handleDelete(id: string) {
    await api.deleteDeployment(id);
    await refresh();
  }

  return (
    <div className="space-y-6">
      <Panel
        title="Deploy Dynamo Graph"
        subtitle="Render and launch DynamoGraphDeployment workloads into isolated gpuvortex-run-* namespaces."
      >
        <form onSubmit={handleCreate} className="space-y-4">
          <div className="grid gap-4 md:grid-cols-3">
            <div>
              <FieldLabel htmlFor="dep-cluster">Target Cluster</FieldLabel>
              <SelectInput
                id="dep-cluster"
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
              <FieldLabel htmlFor="dep-name">Deployment Name</FieldLabel>
              <TextInput
                id="dep-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="qwen3-8b"
                required
              />
            </div>

            <div>
              <FieldLabel htmlFor="dep-model">HuggingFace Model ID</FieldLabel>
              <TextInput
                id="dep-model"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="Qwen/Qwen3-8B"
                required
              />
            </div>

            <div>
              <FieldLabel htmlFor="dep-preset">Topology Preset</FieldLabel>
              <SelectInput
                id="dep-preset"
                value={preset}
                onChange={(e) => setPreset(e.target.value as typeof preset)}
              >
                <option value="dynamo-agg">dynamo-agg (Aggregated)</option>
                <option value="dynamo-kv-router">dynamo-kv-router (KV-aware Routing)</option>
                <option value="dynamo-disagg">dynamo-disagg (Prefill / Decode Disaggregated)</option>
              </SelectInput>
            </div>

            <div>
              <FieldLabel htmlFor="dep-engine">Inference Engine</FieldLabel>
              <SelectInput
                id="dep-engine"
                value={engine}
                onChange={(e) => setEngine(e.target.value as typeof engine)}
              >
                <option value="vllm">vLLM</option>
                <option value="sglang">SGLang</option>
                <option value="trtllm">TensorRT-LLM</option>
              </SelectInput>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <FieldLabel htmlFor="dep-replicas">Replicas</FieldLabel>
                <TextInput
                  id="dep-replicas"
                  type="number"
                  min={1}
                  value={replicas}
                  onChange={(e) => setReplicas(Number(e.target.value))}
                />
              </div>
              <div>
                <FieldLabel htmlFor="dep-tp">Tensor Parallel</FieldLabel>
                <TextInput
                  id="dep-tp"
                  type="number"
                  min={1}
                  value={tp}
                  onChange={(e) => setTp(Number(e.target.value))}
                />
              </div>
            </div>
          </div>

          <FormError message={error} />

          <div className="flex flex-wrap items-center gap-3">
            <Button type="submit" variant="primary" size="md" disabled={!clusterId} isLoading={deploying}>
              Deploy Dynamo Graph
            </Button>
            <Button type="button" variant="secondary" size="md" onClick={handlePreview}>
              Preview Manifest
            </Button>
          </div>

          {preview && (
            <pre className="rounded-lg border border-theme-border bg-theme-bg p-4 text-xs font-mono text-theme-text overflow-x-auto leading-relaxed">
              {preview}
            </pre>
          )}
        </form>
      </Panel>

      <Panel
        title="Active Deployments"
        subtitle={`${deployments.length} Dynamo workload${deployments.length === 1 ? '' : 's'} registered`}
        padding="none"
      >
        {deployments.length === 0 ? (
          <EmptyState
            icon={<Rocket className="h-5 w-5" />}
            title="No deployments running yet"
            description="Choose a target cluster and launch a DynamoGraphDeployment above."
          />
        ) : (
          <div className="divide-y divide-theme-border">
            {deployments.map((dep) => (
              <div
                key={dep.id}
                className="px-5 py-4 min-h-[52px] flex items-center justify-between gap-4 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
              >
                <div className="min-w-0 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-theme-text">{dep.name}</span>
                    <span className="text-xs font-mono text-theme-muted">{dep.namespace}</span>
                    <StatusBadge status={dep.status} />
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-theme-muted">
                    <span className="font-mono text-theme-text">{dep.model}</span>
                    <Badge tone="brand" size="xs">
                      {dep.preset}
                    </Badge>
                    <Badge tone="neutral" size="xs">
                      {dep.engine}
                    </Badge>
                    <span className="tabular-nums">
                      replicas={dep.replicas}, TP={dep.tensorParallelSize}
                    </span>
                  </div>
                  <div className="text-xs font-mono text-accent truncate">{dep.endpointUrl}</div>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => handleDelete(dep.id)}
                  title="Delete deployment"
                  aria-label={`Delete deployment ${dep.name}`}
                  className="hover:text-danger hover:bg-danger-bg shrink-0"
                >
                  <Trash2 className="h-4 w-4" />
                </Button>
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}

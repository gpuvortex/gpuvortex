// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { CornerDownRight } from 'lucide-react';
import type { DeploymentRoles, EstimateOffloadConfig } from '../../api/client';
import { Badge, StatusBadge, cx } from '../../ui';

export type OptimizationState = 'enabled' | 'pending' | 'off';

export interface OptimizationItem {
  id: string;
  label: string;
  detail?: string;
  state: OptimizationState;
  children?: OptimizationItem[];
}

export interface OptimizationTreeInput {
  preset?: string;
  engine?: string;
  quantization?: string;
  roles?: DeploymentRoles;
  offload?: EstimateOffloadConfig | null;
  establishedOptimizations?: string[];
  requestedOptimizations?: string[];
  isValidated?: boolean;
  includeOff?: boolean;
  omitParentIds?: string[];
}

function resolveState(
  established: Set<string>,
  requested: Set<string>,
  id: string,
  inferredActive: boolean,
  isValidated: boolean,
): OptimizationState {
  if (isValidated && (established.has(id) || inferredActive)) return 'enabled';
  if (requested.has(id) || (!isValidated && (established.has(id) || inferredActive))) return 'pending';
  return 'off';
}

export function buildOptimizationTree({
  preset,
  engine,
  quantization,
  roles,
  offload,
  establishedOptimizations = [],
  requestedOptimizations = [],
  isValidated = true,
  includeOff = true,
  omitParentIds = [],
}: OptimizationTreeInput): OptimizationItem[] {
  const established = new Set(establishedOptimizations.map((opt) => opt.trim().toLowerCase()).filter(Boolean));
  const requested = new Set(requestedOptimizations.map((opt) => opt.trim().toLowerCase()).filter(Boolean));
  const omitted = new Set(omitParentIds.map((id) => id.trim().toLowerCase()).filter(Boolean));

  const isDisagg = preset === 'dynamo-disagg';
  const isKVRouter = preset === 'dynamo-kv-router';
  const offloadEligible =
    Boolean(offload?.enabled) &&
    engine === 'vllm' &&
    Boolean(offload?.prefixCachingEnabled) &&
    Boolean(offload?.cpuKvCacheGiB && offload.cpuKvCacheGiB > 0);
  const prefixActive = Boolean(offload?.prefixCachingEnabled) || offloadEligible;

  const disaggState = resolveState(
    established,
    requested,
    'disaggregated_prefill_decode',
    isDisagg,
    isValidated,
  );
  const nixlChildState = resolveState(
    established,
    requested,
    'nixl_kv_transport',
    isDisagg || established.has('disaggregated_prefill_decode'),
    isValidated,
  );

  const offloadState = resolveState(established, requested, 'cpu_kv_offload', offloadEligible, isValidated);
  const offloadConnectorState = resolveState(
    established,
    requested,
    'cpu_kv_offload_connector',
    offloadEligible || established.has('cpu_kv_offload'),
    isValidated,
  );

  const kvRouterState = resolveState(established, requested, 'kv_aware_routing', isKVRouter, isValidated);
  const prefixState = resolveState(established, requested, 'prefix_caching', prefixActive, isValidated);

  const items: OptimizationItem[] = [];

  if (!omitted.has('disaggregated_prefill_decode')) {
    items.push({
      id: 'disaggregated_prefill_decode',
      label: 'P/D Disaggregation (dynamo-disagg)',
      detail: 'Separate prefill and decode pools',
      state: disaggState,
      children: [
        {
          id: 'nixl_kv_transport',
          label: 'NIXL KV Transport',
          detail: 'Inter-role KV transfer transport',
          state: nixlChildState,
        },
      ],
    });
  } else if (includeOff || nixlChildState !== 'off') {
    items.push({
      id: 'nixl_kv_transport',
      label: 'NIXL KV Transport',
      detail: 'Inter-role KV transfer transport',
      state: nixlChildState,
    });
  }

  if (!omitted.has('cpu_kv_offload')) {
    const gibLabel =
      offload?.cpuKvCacheGiB && offload.cpuKvCacheGiB > 0
        ? `${offload.cpuKvCacheGiB.toFixed(1)} GiB host KV pool`
        : 'Host RAM KV tiering (vLLM)';
    items.push({
      id: 'cpu_kv_offload',
      label: 'CPU KV Cache Offload',
      detail: gibLabel,
      state: offloadState,
      children: [
        {
          id: 'cpu_kv_offload_connector',
          label: 'CPU KV Offload Connector',
          detail: 'Engine connector binding host KV tier',
          state: offloadConnectorState,
        },
      ],
    });
  } else if (includeOff || offloadConnectorState !== 'off') {
    items.push({
      id: 'cpu_kv_offload_connector',
      label: 'CPU KV Offload Connector',
      detail: 'Engine connector binding host KV tier',
      state: offloadConnectorState,
    });
  }

  items.push({
    id: 'kv_aware_routing',
    label: 'KV-Aware Routing',
    detail: 'Prefix-affinity routing across Dynamo workers',
    state: kvRouterState,
  });

  items.push({
    id: 'prefix_caching',
    label: 'Prefix Caching',
    detail: 'Shared prompt KV block reuse',
    state: prefixState,
  });

  const quant = (quantization || '').trim().toLowerCase();
  const quantId = quant === 'fp8' || quant === 'int8' || quant === 'int4' ? `quantization_${quant}` : '';
  if (quantId) {
    items.push({
      id: quantId,
      label: `Quantization (${quant.toUpperCase()})`,
      detail: 'Reduced-precision weight and activation profile',
      state: resolveState(established, requested, quantId, true, isValidated),
    });
  }

  const allRoles = [roles?.worker, roles?.prefill, roles?.decode].filter(Boolean);
  const hasEP = allRoles.some((role) => Boolean(role?.expertParallelSize && role.expertParallelSize > 1));
  const hasDP = allRoles.some((role) => Boolean(role?.dataParallelSize && role.dataParallelSize > 1));

  if (hasEP || established.has('expert_parallelism') || requested.has('expert_parallelism')) {
    items.push({
      id: 'expert_parallelism',
      label: 'Expert Parallelism (EP)',
      detail: 'Shards MoE experts across worker ranks',
      state: resolveState(established, requested, 'expert_parallelism', hasEP, isValidated),
    });
  }

  if (hasDP || established.has('data_parallelism') || requested.has('data_parallelism')) {
    items.push({
      id: 'data_parallelism',
      label: 'Data Parallelism (DP)',
      detail: 'Replicates attention ranks across devices',
      state: resolveState(established, requested, 'data_parallelism', hasDP, isValidated),
    });
  }

  if (includeOff) return items;
  return items.filter((item) => item.state !== 'off');
}

export function countActiveParentOptimizations(items: OptimizationItem[]): {
  enabledCount: number;
  pendingCount: number;
  totalActiveParents: number;
} {
  let enabledCount = 0;
  let pendingCount = 0;
  for (const item of items) {
    if (item.state === 'enabled') enabledCount += 1;
    else if (item.state === 'pending') pendingCount += 1;
  }
  return {
    enabledCount,
    pendingCount,
    totalActiveParents: enabledCount + pendingCount,
  };
}

export interface OptimizationBreakdownProps extends OptimizationTreeInput {
  title?: string;
  compact?: boolean;
  showOffItems?: boolean;
  testIdPrefix?: string;
  className?: string;
}

export function OptimizationBreakdown({
  title = 'Optimizations',
  compact = false,
  showOffItems = true,
  testIdPrefix = 'optimization-breakdown',
  className,
  includeOff,
  ...treeInput
}: OptimizationBreakdownProps) {
  const items = buildOptimizationTree({
    ...treeInput,
    includeOff: includeOff ?? showOffItems,
  });
  const counts = countActiveParentOptimizations(items);

  return (
    <div
      data-testid={testIdPrefix}
      className={cx('rounded-lg border border-theme-border bg-theme-bg overflow-hidden', className)}
    >
      <div className="px-3 py-2 border-b border-theme-border flex flex-wrap items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wide text-theme-text">{title}</span>
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge
            tone={counts.pendingCount > 0 ? 'warning' : counts.enabledCount > 0 ? 'success' : 'neutral'}
            size="xs"
            data-testid={`${testIdPrefix}-count-badge`}
            data-enabled-parent-count={counts.enabledCount}
            data-pending-parent-count={counts.pendingCount}
            data-total-active-parents={counts.totalActiveParents}
          >
            {counts.pendingCount > 0
              ? `${counts.enabledCount} enabled · ${counts.pendingCount} pending`
              : `${counts.enabledCount} enabled`}
          </Badge>
        </div>
      </div>

      {items.length === 0 ? (
        <div className="px-3 py-2 text-[11px] text-theme-muted">No active optimizations (baseline).</div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[11px] border-collapse">
            <tbody className="divide-y divide-theme-border bg-theme-card">
              {items.map((item) => (
                <OptimizationGroupRows key={item.id} item={item} compact={compact} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function OptimizationGroupRows({ item, compact }: { item: OptimizationItem; compact: boolean }) {
  return (
    <>
      <tr
        data-optimization-id={item.id}
        data-optimization-level="parent"
        data-optimization-state={item.state}
      >
        <td className={cx('px-3 text-theme-text', compact ? 'py-1.5' : 'py-2')}>
          <div className="font-semibold">{item.label}</div>
          {!compact && item.detail && <div className="text-theme-muted">{item.detail}</div>}
        </td>
        <td className={cx('px-3 text-right whitespace-nowrap', compact ? 'py-1.5' : 'py-2')}>
          <StatusBadge
            status={item.state}
            label={item.state === 'enabled' ? 'Enabled' : item.state === 'pending' ? 'Pending' : 'Off'}
            size="xs"
          />
        </td>
      </tr>
      {item.children?.map((child) => (
        <tr
          key={child.id}
          data-optimization-id={child.id}
          data-parent-id={item.id}
          data-optimization-level="child"
          data-optimization-state={child.state}
          className="bg-theme-bg/60"
        >
          <td className={cx('pl-6 pr-3 text-theme-muted', compact ? 'py-1' : 'py-1.5')}>
            <div className="flex items-center gap-1.5">
              <CornerDownRight className="h-3 w-3 shrink-0 text-theme-muted" aria-hidden="true" />
              <span className="font-medium text-theme-text">{child.label}</span>
            </div>
            {!compact && child.detail && <div className="pl-4 text-[11px] text-theme-muted">{child.detail}</div>}
          </td>
          <td className={cx('px-3 text-right whitespace-nowrap', compact ? 'py-1' : 'py-1.5')}>
            <StatusBadge
              status={child.state}
              label={child.state === 'enabled' ? 'Enabled' : child.state === 'pending' ? 'Pending' : 'Off'}
              size="xs"
            />
          </td>
        </tr>
      ))}
    </>
  );
}

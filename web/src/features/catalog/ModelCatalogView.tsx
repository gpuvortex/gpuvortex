// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Boxes,
  Gauge,
  HardDrive,
  LayoutGrid,
  List,
  Pencil,
  Plus,
  Rocket,
  Search,
  SlidersHorizontal,
  Trash2,
  X,
} from 'lucide-react';
import { api, type CatalogModelPrefill, type CustomModelCatalogEntry } from '../../api/client';
import { Badge, Button, EmptyState, FormError, Panel, StatCard, TextInput, cx } from '../../ui';
import { AllFiltersDrawer } from './AllFiltersDrawer';
import { CustomModelModal } from './CustomModelModal';
import { PublisherLogo } from './PublisherLogo';
import {
  EMPTY_CATALOG_FILTERS,
  computeCatalogBounds,
  countActiveFilters,
  filterCatalogModels,
  formatParamsB,
  formatTokenCount,
  formatWeightGiB,
  mergeCatalogModels,
  type CatalogFilterState,
  type CatalogModelItem,
} from './builtInCatalog';

export interface ModelCatalogViewProps {
  onEstimateModel: (prefill: CatalogModelPrefill) => void;
  onDeployModel: (prefill: CatalogModelPrefill) => void;
  onPrewarmModel: (prefill: CatalogModelPrefill) => void;
}

function toPrefill(item: CatalogModelItem): CatalogModelPrefill {
  return {
    id: `${item.id}-${Date.now()}`,
    name: item.name,
    repoId: item.repoId,
    dtype: item.dtype !== 'unspecified' ? item.dtype : undefined,
    parametersB: item.parametersB,
    defaultEngine: item.defaultEngine,
    defaultPreset: item.defaultPreset,
  };
}

export function ModelCatalogView({
  onEstimateModel,
  onDeployModel,
  onPrewarmModel,
}: ModelCatalogViewProps) {
  const [customEntries, setCustomEntries] = useState<CustomModelCatalogEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [filters, setFilters] = useState<CatalogFilterState>(EMPTY_CATALOG_FILTERS);
  const [layout, setLayout] = useState<'cards' | 'table'>('cards');
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [modalOpen, setModalOpen] = useState(false);
  const [editingEntry, setEditingEntry] = useState<CustomModelCatalogEntry | null>(null);
  const [deletingId, setDeletingId] = useState('');

  const loadCustom = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.listCatalogModels();
      setCustomEntries(res.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load custom model catalog');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCustom();
  }, [loadCustom]);

  const allModels = useMemo(() => mergeCatalogModels(customEntries), [customEntries]);
  const bounds = useMemo(() => computeCatalogBounds(allModels), [allModels]);
  const filteredModels = useMemo(() => filterCatalogModels(allModels, filters), [allModels, filters]);
  const activeFilterCount = useMemo(() => countActiveFilters(filters), [filters]);
  const builtInCount = allModels.length - customEntries.length;
  const publisherCount = useMemo(() => new Set(allModels.map((m) => m.publisher)).size, [allModels]);

  const customById = useMemo(() => {
    const map = new Map<string, CustomModelCatalogEntry>();
    for (const entry of customEntries) map.set(entry.id, entry);
    return map;
  }, [customEntries]);

  function openCreateModal() {
    setEditingEntry(null);
    setModalOpen(true);
  }

  function openEditModal(id: string) {
    const found = customById.get(id);
    if (!found) return;
    setEditingEntry(found);
    setModalOpen(true);
  }

  async function handleDelete(item: CatalogModelItem) {
    setError('');
    setNotice('');
    setDeletingId(item.id);
    try {
      await api.deleteCatalogModel(item.id);
      setCustomEntries((prev) => prev.filter((e) => e.id !== item.id));
      setNotice(`Deleted custom model "${item.name}".`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete custom model');
    } finally {
      setDeletingId('');
    }
  }

  function handleModalSaved(saved: CustomModelCatalogEntry) {
    setCustomEntries((prev) => {
      const exists = prev.some((e) => e.id === saved.id);
      if (exists) return prev.map((e) => (e.id === saved.id ? saved : e));
      return [saved, ...prev];
    });
    setModalOpen(false);
    setEditingEntry(null);
    setNotice(`${editingEntry ? 'Updated' : 'Created'} custom model "${saved.name}".`);
  }

  function handleModalDeleted(id: string) {
    setCustomEntries((prev) => prev.filter((e) => e.id !== id));
    setModalOpen(false);
    setEditingEntry(null);
    setNotice('Deleted custom model entry.');
  }

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard title="Total Models" value={String(allModels.length)} tone="brand" />
        <StatCard title="Built-in Curated" value={String(builtInCount)} tone="info" />
        <StatCard title="Custom Entries" value={String(customEntries.length)} tone="success" />
        <StatCard title="Publishers" value={String(publisherCount)} tone="neutral" />
      </div>

      <FormError message={error} />

      {notice && (
        <div
          role="status"
          className="rounded-lg border border-ready/30 bg-ready-bg px-4 py-2.5 text-xs font-medium text-ready flex items-center justify-between gap-2"
        >
          <span>{notice}</span>
          <button
            type="button"
            onClick={() => setNotice('')}
            aria-label="Dismiss notification"
            className="text-ready hover:opacity-75"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      <Panel padding="sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-1 flex-wrap items-center gap-2 min-w-[240px]">
            <div className="flex-1 min-w-[200px] max-w-sm">
              <TextInput
                id="catalog-search"
                icon={Search}
                value={filters.search}
                onChange={(e) => setFilters((prev) => ({ ...prev, search: e.target.value }))}
                placeholder="Search models, repoId, publisher..."
                aria-label="Search model catalog"
              />
            </div>

            <div className="inline-flex rounded-lg border border-theme-border bg-theme-bg p-0.5">
              {(['all', 'built-in', 'custom'] as const).map((src) => (
                <button
                  key={src}
                  type="button"
                  aria-pressed={filters.source === src}
                  onClick={() => setFilters((prev) => ({ ...prev, source: src }))}
                  className={cx(
                    'min-h-8 px-3 rounded-md text-xs font-semibold capitalize transition-colors duration-[120ms]',
                    filters.source === src
                      ? 'bg-theme-card text-accent shadow-sm'
                      : 'text-theme-muted hover:text-theme-text',
                  )}
                >
                  {src === 'all' ? 'All' : src === 'built-in' ? 'Built-in' : 'Custom'}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg border border-theme-border bg-theme-bg p-0.5">
              <button
                type="button"
                aria-label="Card layout"
                aria-pressed={layout === 'cards'}
                onClick={() => setLayout('cards')}
                className={cx(
                  'h-8 w-8 inline-flex items-center justify-center rounded-md transition-colors duration-[120ms]',
                  layout === 'cards' ? 'bg-theme-card text-accent shadow-sm' : 'text-theme-muted hover:text-theme-text',
                )}
              >
                <LayoutGrid className="h-4 w-4" />
              </button>
              <button
                type="button"
                aria-label="Table layout"
                aria-pressed={layout === 'table'}
                onClick={() => setLayout('table')}
                className={cx(
                  'h-8 w-8 inline-flex items-center justify-center rounded-md transition-colors duration-[120ms]',
                  layout === 'table' ? 'bg-theme-card text-accent shadow-sm' : 'text-theme-muted hover:text-theme-text',
                )}
              >
                <List className="h-4 w-4" />
              </button>
            </div>

            <Button
              type="button"
              variant="secondary"
              size="sm"
              data-testid="catalog-all-filters-btn"
              onClick={() => setDrawerOpen(true)}
            >
              <SlidersHorizontal className="h-4 w-4" aria-hidden="true" />
              <span>All Filters{activeFilterCount > 0 ? ` (${activeFilterCount})` : ''}</span>
            </Button>

            <Button
              type="button"
              variant="primary"
              size="sm"
              data-testid="catalog-add-custom-btn"
              onClick={openCreateModal}
            >
              <Plus className="h-4 w-4" aria-hidden="true" />
              <span>Add Custom Model</span>
            </Button>
          </div>
        </div>

        {activeFilterCount > 0 && (
          <div className="mt-3 pt-3 border-t border-theme-border flex flex-wrap items-center gap-2 text-xs">
            <span className="text-theme-muted font-medium">Active filters:</span>
            {filters.publishers.map((p) => (
              <Badge key={`pub-${p}`} tone="brand" size="xs">
                {p}
              </Badge>
            ))}
            {filters.tasks.map((t) => (
              <Badge key={`task-${t}`} tone="info" size="xs">
                {t}
              </Badge>
            ))}
            {filters.inputTypes.map((m) => (
              <Badge key={`in-${m}`} tone="neutral" size="xs">
                in:{m}
              </Badge>
            ))}
            {filters.outputTypes.map((m) => (
              <Badge key={`out-${m}`} tone="neutral" size="xs">
                out:{m}
              </Badge>
            ))}
            {filters.dtype && (
              <Badge tone="neutral" size="xs" className="font-mono">
                dtype:{filters.dtype}
              </Badge>
            )}
            {filters.contextRange && (
              <Badge tone="neutral" size="xs" className="font-mono">
                ctx:{formatTokenCount(filters.contextRange[0])}-{formatTokenCount(filters.contextRange[1])}
              </Badge>
            )}
            {filters.maxOutputRange && (
              <Badge tone="neutral" size="xs" className="font-mono">
                outTok:{formatTokenCount(filters.maxOutputRange[0])}-{formatTokenCount(filters.maxOutputRange[1])}
              </Badge>
            )}
            {filters.paramsRange && (
              <Badge tone="neutral" size="xs" className="font-mono">
                params:{formatParamsB(filters.paramsRange[0])}-{formatParamsB(filters.paramsRange[1])}
              </Badge>
            )}
            <Button
              type="button"
              variant="ghost"
              size="xs"
              onClick={() => setFilters(EMPTY_CATALOG_FILTERS)}
            >
              Clear all
            </Button>
          </div>
        )}
      </Panel>

      {loading && customEntries.length === 0 ? (
        <div className="text-xs text-theme-muted">Loading model catalog...</div>
      ) : filteredModels.length === 0 ? (
        <Panel>
          <EmptyState
            icon={<Boxes className="h-5 w-5" />}
            title="No models match the active filters"
            description="Adjust search terms, widen range sliders, or add a custom model entry."
            action={
              <Button variant="secondary" size="sm" onClick={() => setFilters(EMPTY_CATALOG_FILTERS)}>
                Reset Filters
              </Button>
            }
          />
        </Panel>
      ) : layout === 'cards' ? (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {filteredModels.map((item) => (
            <div
              key={item.id}
              data-testid={`catalog-card-${item.id}`}
              data-repo-id={item.repoId}
              className="rounded-lg border border-theme-border bg-theme-card p-5 flex flex-col gap-4 hover:border-accent/60 transition-colors duration-[120ms]"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-start gap-3 min-w-0">
                  <PublisherLogo publisher={item.publisher} size={36} />
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-sm font-semibold text-theme-text truncate">{item.name}</h3>
                      <Badge tone={item.source === 'custom' ? 'success' : 'brand'} size="xs">
                        {item.source === 'custom' ? 'Custom' : 'Built-in'}
                      </Badge>
                    </div>
                    <div className="mt-0.5 text-xs font-mono text-theme-muted truncate">{item.repoId}</div>
                    <div className="mt-1 text-[11px] text-theme-muted">
                      {item.publisher} · {item.task}
                    </div>
                  </div>
                </div>
                {item.source === 'custom' && (
                  <div className="flex items-center gap-1 shrink-0">
                    <Button
                      variant="ghost"
                      size="icon"
                      onClick={() => openEditModal(item.id)}
                      aria-label={`Edit custom model ${item.name}`}
                      title="Edit custom model"
                    >
                      <Pencil className="h-3.5 w-3.5" />
                    </Button>
                    <Button
                      variant="ghost"
                      size="icon"
                      onClick={() => void handleDelete(item)}
                      isLoading={deletingId === item.id}
                      aria-label={`Delete custom model ${item.name}`}
                      title="Delete custom model"
                      className="hover:text-danger hover:bg-danger-bg"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                )}
              </div>

              <div className="grid grid-cols-3 gap-2 rounded-lg border border-theme-border bg-theme-bg p-2.5 text-xs">
                <div>
                  <div className="text-[11px] text-theme-muted">Params</div>
                  <div className="font-mono font-semibold tabular-nums text-theme-text">
                    {formatParamsB(item.parametersB)}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-theme-muted">Context</div>
                  <div className="font-mono font-semibold tabular-nums text-theme-text">
                    {formatTokenCount(item.contextLength)}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-theme-muted">Max Out</div>
                  <div className="font-mono font-semibold tabular-nums text-theme-text">
                    {formatTokenCount(item.maxOutputTokens)}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                <Badge tone="neutral" size="xs" className="font-mono">
                  {item.dtype}
                </Badge>
                <Badge tone="neutral" size="xs" className="font-mono tabular-nums">
                  {formatWeightGiB(item.weightGiB)}
                </Badge>
                {item.inputTypes.map((m) => (
                  <Badge key={`in-${m}`} tone="info" size="xs" className="capitalize">
                    in: {m}
                  </Badge>
                ))}
                {item.outputTypes.map((m) => (
                  <Badge key={`out-${m}`} tone="neutral" size="xs" className="capitalize">
                    out: {m}
                  </Badge>
                ))}
                {item.defaultEngine && (
                  <Badge tone="brand" size="xs" className="font-mono">
                    {item.defaultEngine}
                  </Badge>
                )}
                {item.defaultPreset && (
                  <Badge tone="brand" size="xs" className="font-mono">
                    {item.defaultPreset}
                  </Badge>
                )}
              </div>

              <div className="mt-auto pt-3 border-t border-theme-border flex flex-wrap items-center gap-2">
                <Button
                  type="button"
                  variant="secondary"
                  size="xs"
                  onClick={() => onEstimateModel(toPrefill(item))}
                >
                  <Gauge className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Estimate</span>
                </Button>
                <Button
                  type="button"
                  variant="primary"
                  size="xs"
                  onClick={() => onDeployModel(toPrefill(item))}
                >
                  <Rocket className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Deploy</span>
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  onClick={() => onPrewarmModel(toPrefill(item))}
                >
                  <HardDrive className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Pre-warm Cache</span>
                </Button>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <Panel padding="none">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="bg-theme-bg border-b border-theme-border text-theme-muted uppercase tracking-wide">
                <tr>
                  <th className="px-4 py-3 font-semibold">Model</th>
                  <th className="px-3 py-3 font-semibold">Source</th>
                  <th className="px-3 py-3 font-semibold">Task</th>
                  <th className="px-3 py-3 font-semibold text-right">Params</th>
                  <th className="px-3 py-3 font-semibold text-right">Context / Out</th>
                  <th className="px-3 py-3 font-semibold">Modalities</th>
                  <th className="px-4 py-3 font-semibold text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-theme-border bg-theme-card">
                {filteredModels.map((item) => (
                  <tr key={item.id} className="hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]">
                    <td className="px-4 py-3">
                      <div className="flex items-center gap-2.5">
                        <PublisherLogo publisher={item.publisher} size={28} />
                        <div className="min-w-0">
                          <div className="font-semibold text-theme-text">{item.name}</div>
                          <div className="font-mono text-theme-muted">{item.repoId}</div>
                        </div>
                      </div>
                    </td>
                    <td className="px-3 py-3">
                      <Badge tone={item.source === 'custom' ? 'success' : 'brand'} size="xs">
                        {item.source === 'custom' ? 'Custom' : 'Built-in'}
                      </Badge>
                    </td>
                    <td className="px-3 py-3 text-theme-text">{item.task}</td>
                    <td className="px-3 py-3 text-right font-mono tabular-nums text-theme-text">
                      {formatParamsB(item.parametersB)}
                    </td>
                    <td className="px-3 py-3 text-right font-mono tabular-nums text-theme-text whitespace-nowrap">
                      {formatTokenCount(item.contextLength)} / {formatTokenCount(item.maxOutputTokens)}
                    </td>
                    <td className="px-3 py-3">
                      <div className="flex flex-wrap gap-1">
                        {item.inputTypes.map((m) => (
                          <Badge key={`tin-${m}`} tone="info" size="xs">
                            {m}
                          </Badge>
                        ))}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex items-center justify-end gap-1.5">
                        <Button variant="secondary" size="xs" onClick={() => onEstimateModel(toPrefill(item))}>
                          Estimate
                        </Button>
                        <Button variant="primary" size="xs" onClick={() => onDeployModel(toPrefill(item))}>
                          Deploy
                        </Button>
                        <Button variant="ghost" size="xs" onClick={() => onPrewarmModel(toPrefill(item))}>
                          Pre-warm Cache
                        </Button>
                        {item.source === 'custom' && (
                          <>
                            <Button
                              variant="ghost"
                              size="icon"
                              onClick={() => openEditModal(item.id)}
                              aria-label={`Edit custom model ${item.name}`}
                            >
                              <Pencil className="h-3.5 w-3.5" />
                            </Button>
                            <Button
                              variant="ghost"
                              size="icon"
                              onClick={() => void handleDelete(item)}
                              aria-label={`Delete custom model ${item.name}`}
                              className="hover:text-danger hover:bg-danger-bg"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </Button>
                          </>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      <AllFiltersDrawer
        open={drawerOpen}
        allModels={allModels}
        filteredCount={filteredModels.length}
        bounds={bounds}
        filters={filters}
        onChange={setFilters}
        onReset={() => setFilters(EMPTY_CATALOG_FILTERS)}
        onClose={() => setDrawerOpen(false)}
      />

      {modalOpen && (
        <CustomModelModal
          key={editingEntry?.id || 'new'}
          open={modalOpen}
          initial={editingEntry}
          onClose={() => {
            setModalOpen(false);
            setEditingEntry(null);
          }}
          onSaved={handleModalSaved}
          onDeleted={handleModalDeleted}
        />
      )}
    </div>
  );
}

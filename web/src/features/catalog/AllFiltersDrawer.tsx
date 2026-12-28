// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { Search, X } from 'lucide-react';
import type { CatalogModalityInput, CatalogModalityOutput } from '../../api/client';
import { Badge, Button, DualRangeSlider, FieldLabel, TextInput, cx } from '../../ui';
import {
  CATALOG_DTYPES,
  CATALOG_INPUT_MODALITIES,
  CATALOG_OUTPUT_MODALITIES,
  formatParamsB,
  formatTokenCount,
  type CatalogFilterBounds,
  type CatalogFilterState,
  type CatalogModelItem,
} from './builtInCatalog';

export interface AllFiltersDrawerProps {
  open: boolean;
  allModels: CatalogModelItem[];
  filteredCount: number;
  bounds: CatalogFilterBounds;
  filters: CatalogFilterState;
  onChange: (next: CatalogFilterState) => void;
  onReset: () => void;
  onClose: () => void;
}

function toggleItem<T>(list: T[], value: T): T[] {
  return list.includes(value) ? list.filter((v) => v !== value) : [...list, value];
}

function buildCounts(models: CatalogModelItem[], pick: (m: CatalogModelItem) => string): Array<[string, number]> {
  const counts = new Map<string, number>();
  for (const m of models) {
    const key = pick(m);
    if (!key) continue;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  return Array.from(counts.entries()).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

export function AllFiltersDrawer({
  open,
  allModels,
  filteredCount,
  bounds,
  filters,
  onChange,
  onReset,
  onClose,
}: AllFiltersDrawerProps) {
  if (!open) return null;

  const publisherCounts = buildCounts(allModels, (m) => m.publisher);
  const taskCounts = buildCounts(allModels, (m) => m.task);
  const dtypeSet = new Set<string>(CATALOG_DTYPES);
  for (const m of allModels) {
    if (m.dtype && m.dtype !== 'unspecified') dtypeSet.add(m.dtype.toLowerCase());
  }
  const availableDtypes = Array.from(dtypeSet);

  const contextVal: [number, number] = filters.contextRange || [bounds.contextMin, bounds.contextMax];
  const maxOutputVal: [number, number] = filters.maxOutputRange || [bounds.maxOutputMin, bounds.maxOutputMax];
  const paramsVal: [number, number] = filters.paramsRange || [bounds.paramsMin, bounds.paramsMax];

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="All Catalog Filters"
        className="w-full max-w-md h-full bg-theme-card border-l border-theme-border flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 border-b border-theme-border flex items-center justify-between gap-3 shrink-0">
          <div>
            <h2 className="text-base font-semibold text-theme-text">All Filters</h2>
            <p className="text-xs text-theme-muted tabular-nums">
              Showing {filteredCount} of {allModels.length} models
            </p>
          </div>
          <Button
            variant="ghost"
            size="icon"
            onClick={onClose}
            aria-label="Close filters drawer"
          >
            <X className="h-4 w-4" />
          </Button>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-6">
          <div>
            <FieldLabel htmlFor="catalog-drawer-search">Search Models</FieldLabel>
            <TextInput
              id="catalog-drawer-search"
              icon={Search}
              value={filters.search}
              onChange={(e) => onChange({ ...filters, search: e.target.value })}
              placeholder="Name, repoId, publisher, task..."
            />
          </div>

          <section className="space-y-2.5">
            <div className="text-xs font-semibold text-theme-text">Publisher</div>
            <div className="flex flex-wrap gap-2">
              {publisherCounts.map(([publisher, count]) => {
                const selected = filters.publishers.includes(publisher);
                return (
                  <button
                    key={publisher}
                    type="button"
                    aria-pressed={selected}
                    onClick={() =>
                      onChange({ ...filters, publishers: toggleItem(filters.publishers, publisher) })
                    }
                    className={cx(
                      'inline-flex items-center gap-1.5 min-h-8 px-2.5 rounded-lg border text-xs font-medium transition-colors duration-[120ms]',
                      selected
                        ? 'border-accent bg-accent-tint text-accent font-semibold'
                        : 'border-theme-border bg-theme-bg text-theme-text hover:border-accent',
                    )}
                  >
                    <span>{publisher}</span>
                    <Badge tone={selected ? 'brand' : 'neutral'} size="xs" className="tabular-nums">
                      {count}
                    </Badge>
                  </button>
                );
              })}
            </div>
          </section>

          <section className="space-y-2.5">
            <div className="text-xs font-semibold text-theme-text">Task</div>
            <div className="flex flex-wrap gap-2">
              {taskCounts.map(([task, count]) => {
                const selected = filters.tasks.includes(task);
                return (
                  <button
                    key={task}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => onChange({ ...filters, tasks: toggleItem(filters.tasks, task) })}
                    className={cx(
                      'inline-flex items-center gap-1.5 min-h-8 px-2.5 rounded-lg border text-xs font-medium transition-colors duration-[120ms]',
                      selected
                        ? 'border-accent bg-accent-tint text-accent font-semibold'
                        : 'border-theme-border bg-theme-bg text-theme-text hover:border-accent',
                    )}
                  >
                    <span>{task}</span>
                    <Badge tone={selected ? 'brand' : 'neutral'} size="xs" className="tabular-nums">
                      {count}
                    </Badge>
                  </button>
                );
              })}
            </div>
          </section>

          <section className="space-y-2.5">
            <div className="text-xs font-semibold text-theme-text">Input Modalities</div>
            <div className="flex flex-wrap gap-2">
              {CATALOG_INPUT_MODALITIES.map((mod: CatalogModalityInput) => {
                const selected = filters.inputTypes.includes(mod);
                return (
                  <button
                    key={mod}
                    type="button"
                    aria-pressed={selected}
                    data-testid={`filter-input-${mod}`}
                    onClick={() =>
                      onChange({ ...filters, inputTypes: toggleItem(filters.inputTypes, mod) })
                    }
                    className={cx(
                      'min-h-8 px-3 rounded-lg border text-xs font-semibold capitalize transition-colors duration-[120ms]',
                      selected
                        ? 'border-accent bg-accent-tint text-accent'
                        : 'border-theme-border bg-theme-bg text-theme-muted hover:text-theme-text hover:border-accent',
                    )}
                  >
                    {mod}
                  </button>
                );
              })}
            </div>
          </section>

          <section className="space-y-2.5">
            <div className="text-xs font-semibold text-theme-text">Output Modalities</div>
            <div className="flex flex-wrap gap-2">
              {CATALOG_OUTPUT_MODALITIES.map((mod: CatalogModalityOutput) => {
                const selected = filters.outputTypes.includes(mod);
                return (
                  <button
                    key={mod}
                    type="button"
                    aria-pressed={selected}
                    data-testid={`filter-output-${mod}`}
                    onClick={() =>
                      onChange({ ...filters, outputTypes: toggleItem(filters.outputTypes, mod) })
                    }
                    className={cx(
                      'min-h-8 px-3 rounded-lg border text-xs font-semibold capitalize transition-colors duration-[120ms]',
                      selected
                        ? 'border-accent bg-accent-tint text-accent'
                        : 'border-theme-border bg-theme-bg text-theme-muted hover:text-theme-text hover:border-accent',
                    )}
                  >
                    {mod}
                  </button>
                );
              })}
            </div>
          </section>

          <section className="space-y-2.5">
            <div className="text-xs font-semibold text-theme-text">Data Type (dtype)</div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                aria-pressed={filters.dtype === ''}
                onClick={() => onChange({ ...filters, dtype: '' })}
                className={cx(
                  'min-h-8 px-3 rounded-lg border text-xs font-semibold transition-colors duration-[120ms]',
                  filters.dtype === ''
                    ? 'border-accent bg-accent-tint text-accent'
                    : 'border-theme-border bg-theme-bg text-theme-muted hover:text-theme-text hover:border-accent',
                )}
              >
                All
              </button>
              {availableDtypes.map((dt) => {
                const selected = filters.dtype.toLowerCase() === dt.toLowerCase();
                return (
                  <button
                    key={dt}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => onChange({ ...filters, dtype: selected ? '' : dt })}
                    className={cx(
                      'min-h-8 px-3 rounded-lg border font-mono text-xs font-semibold transition-colors duration-[120ms]',
                      selected
                        ? 'border-accent bg-accent-tint text-accent'
                        : 'border-theme-border bg-theme-bg text-theme-muted hover:text-theme-text hover:border-accent',
                    )}
                  >
                    {dt}
                  </button>
                );
              })}
            </div>
          </section>

          <section className="space-y-5 pt-2 border-t border-theme-border">
            <DualRangeSlider
              id="catalog-filter-context"
              label="Context Length"
              min={bounds.contextMin}
              max={bounds.contextMax}
              step={1024}
              value={contextVal}
              formatValue={formatTokenCount}
              onChange={(next) =>
                onChange({
                  ...filters,
                  contextRange:
                    next[0] <= bounds.contextMin && next[1] >= bounds.contextMax ? null : next,
                })
              }
            />
            <DualRangeSlider
              id="catalog-filter-max-output"
              label="Max Output Tokens"
              min={bounds.maxOutputMin}
              max={bounds.maxOutputMax}
              step={512}
              value={maxOutputVal}
              formatValue={formatTokenCount}
              onChange={(next) =>
                onChange({
                  ...filters,
                  maxOutputRange:
                    next[0] <= bounds.maxOutputMin && next[1] >= bounds.maxOutputMax ? null : next,
                })
              }
            />
            <DualRangeSlider
              id="catalog-filter-params"
              label="Parameters (B)"
              min={bounds.paramsMin}
              max={bounds.paramsMax}
              step={1}
              value={paramsVal}
              formatValue={formatParamsB}
              onChange={(next) =>
                onChange({
                  ...filters,
                  paramsRange:
                    next[0] <= bounds.paramsMin && next[1] >= bounds.paramsMax ? null : next,
                })
              }
            />
          </section>
        </div>

        <div className="px-6 py-4 border-t border-theme-border flex items-center justify-between gap-3 shrink-0 bg-theme-bg">
          <Button type="button" variant="secondary" size="sm" onClick={onReset}>
            Reset All Filters
          </Button>
          <Button type="button" variant="primary" size="sm" onClick={onClose}>
            Done ({filteredCount})
          </Button>
        </div>
      </div>
    </div>
  );
}

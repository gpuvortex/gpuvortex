// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useState } from 'react';
import { Search, X } from 'lucide-react';
import { api, type CatalogModelPrefill, type CustomModelCatalogEntry } from '../../api/client';
import { Badge, Button, EmptyState, SelectInput, TextInput, cx } from '../../ui';
import { PublisherLogo } from './PublisherLogo';
import {
  formatParamsB,
  formatTokenCount,
  mergeCatalogModels,
  type CatalogModelItem,
} from './builtInCatalog';

export interface ModelPickerModalProps {
  open: boolean;
  onClose: () => void;
  onSelect: (model: CatalogModelPrefill) => void;
}

export function ModelPickerModal({ open, onClose, onSelect }: ModelPickerModalProps) {
  const [customEntries, setCustomEntries] = useState<CustomModelCatalogEntry[]>([]);
  const [search, setSearch] = useState('');
  const [source, setSource] = useState<'all' | 'built-in' | 'custom'>('all');
  const [publisher, setPublisher] = useState('');

  useEffect(() => {
    if (!open) return;
    let active = true;
    api
      .listCatalogModels()
      .then((res) => {
        if (active) setCustomEntries(res.items);
      })
      .catch(() => {
        // Keep built-in models browsable even if custom list fails transiently.
      });
    return () => {
      active = false;
    };
  }, [open]);

  const allModels = useMemo(() => mergeCatalogModels(customEntries), [customEntries]);
  const publishers = useMemo(
    () => Array.from(new Set(allModels.map((m) => m.publisher))).sort((a, b) => a.localeCompare(b)),
    [allModels],
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allModels.filter((m) => {
      if (source !== 'all' && m.source !== source) return false;
      if (publisher && m.publisher !== publisher) return false;
      if (!q) return true;
      return `${m.name} ${m.repoId} ${m.publisher} ${m.task}`.toLowerCase().includes(q);
    });
  }, [allModels, search, source, publisher]);

  if (!open) return null;

  function choose(item: CatalogModelItem) {
    onSelect({
      id: `${item.id}-${Date.now()}`,
      name: item.name,
      repoId: item.repoId,
      dtype: item.dtype !== 'unspecified' ? item.dtype : undefined,
      parametersB: item.parametersB,
      defaultEngine: item.defaultEngine,
      defaultPreset: item.defaultPreset,
    });
    onClose();
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Browse Model Catalog"
        className="w-full max-w-2xl max-h-[82vh] rounded-lg border border-theme-border bg-theme-card flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-4 border-b border-theme-border flex items-center justify-between gap-3 shrink-0">
          <div>
            <h2 className="text-base font-semibold text-theme-text">Browse Model Catalog</h2>
            <p className="text-xs text-theme-muted">Select a built-in or custom model to prefill this form.</p>
          </div>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close model picker">
            <X className="h-4 w-4" />
          </Button>
        </div>

        <div className="px-5 py-3 border-b border-theme-border bg-theme-bg flex flex-wrap items-center gap-2 shrink-0">
          <div className="flex-1 min-w-[180px]">
            <TextInput
              id="catalog-picker-search"
              icon={Search}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter by name or repoId..."
              aria-label="Search catalog picker"
            />
          </div>
          <SelectInput
            aria-label="Filter picker by publisher"
            value={publisher}
            onChange={(e) => setPublisher(e.target.value)}
            className="w-auto min-h-11"
          >
            <option value="">All publishers</option>
            {publishers.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </SelectInput>
          <div className="inline-flex rounded-lg border border-theme-border bg-theme-card p-0.5">
            {(['all', 'built-in', 'custom'] as const).map((src) => (
              <button
                key={src}
                type="button"
                aria-pressed={source === src}
                onClick={() => setSource(src)}
                className={cx(
                  'min-h-8 px-2.5 rounded-md text-xs font-semibold capitalize',
                  source === src ? 'bg-accent-tint text-accent' : 'text-theme-muted hover:text-theme-text',
                )}
              >
                {src === 'all' ? 'All' : src === 'built-in' ? 'Built-in' : 'Custom'}
              </button>
            ))}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto divide-y divide-theme-border">
          {filtered.length === 0 ? (
            <EmptyState
              icon={<Search className="h-5 w-5" />}
              title="No matching models"
              description="Try clearing the search query or publisher filter."
            />
          ) : (
            filtered.map((item) => (
              <div
                key={item.id}
                className="px-5 py-3 flex items-center justify-between gap-3 hover:bg-[var(--bg-hover)] transition-colors duration-[120ms]"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <PublisherLogo publisher={item.publisher} size={32} />
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-theme-text truncate">{item.name}</span>
                      <Badge tone={item.source === 'custom' ? 'success' : 'brand'} size="xs">
                        {item.source === 'custom' ? 'Custom' : 'Built-in'}
                      </Badge>
                    </div>
                    <div className="text-xs font-mono text-theme-muted truncate">{item.repoId}</div>
                    <div className="text-[11px] font-mono tabular-nums text-theme-muted">
                      {formatParamsB(item.parametersB)} · {formatTokenCount(item.contextLength)} ctx · {item.dtype}
                    </div>
                  </div>
                </div>
                <Button
                  type="button"
                  variant="secondary"
                  size="xs"
                  data-testid={`picker-select-${item.repoId}`}
                  onClick={() => choose(item)}
                >
                  Select
                </Button>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

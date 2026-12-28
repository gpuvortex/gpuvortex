// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import { useState, type FormEvent } from 'react';
import { Trash2, X } from 'lucide-react';
import {
  ApiError,
  api,
  type CatalogModalityInput,
  type CatalogModalityOutput,
  type CustomModelCatalogEntry,
  type EstimateEngine,
  type EstimatePreset,
  type UpsertModelCatalogPayload,
} from '../../api/client';
import { Button, FieldLabel, FormError, SelectInput, TextInput, cx } from '../../ui';
import {
  CATALOG_DTYPES,
  CATALOG_ENGINES,
  CATALOG_INPUT_MODALITIES,
  CATALOG_OUTPUT_MODALITIES,
  CATALOG_PRESETS,
} from './builtInCatalog';

export interface CustomModelModalProps {
  open: boolean;
  initial?: CustomModelCatalogEntry | null;
  onClose: () => void;
  onSaved: (entry: CustomModelCatalogEntry) => void;
  onDeleted?: (id: string) => void;
}

export function CustomModelModal({
  open,
  initial,
  onClose,
  onSaved,
  onDeleted,
}: CustomModelModalProps) {
  const [name, setName] = useState(initial?.name || '');
  const [repoId, setRepoId] = useState(initial?.repoId || '');
  const [publisher, setPublisher] = useState(initial?.publisher || '');
  const [task, setTask] = useState(initial?.task || '');
  const [dtype, setDtype] = useState(initial?.dtype || 'bf16');
  const [weightGiB, setWeightGiB] = useState(initial ? String(initial.weightGiB) : '16');
  const [parametersB, setParametersB] = useState(initial ? String(initial.parametersB) : '8');
  const [contextLength, setContextLength] = useState(initial ? String(initial.contextLength) : '32768');
  const [maxOutputTokens, setMaxOutputTokens] = useState(initial ? String(initial.maxOutputTokens) : '4096');
  const [inputTypes, setInputTypes] = useState<CatalogModalityInput[]>(initial?.inputTypes || ['text']);
  const [outputTypes, setOutputTypes] = useState<CatalogModalityOutput[]>(initial?.outputTypes || ['text']);
  const [defaultEngine, setDefaultEngine] = useState<EstimateEngine | ''>(initial?.defaultEngine || '');
  const [defaultPreset, setDefaultPreset] = useState<EstimatePreset | ''>(initial?.defaultPreset || '');
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const [deleting, setDeleting] = useState(false);

  if (!open) return null;

  function toggleInputMod(mod: CatalogModalityInput) {
    setInputTypes((prev) => (prev.includes(mod) ? prev.filter((m) => m !== mod) : [...prev, mod]));
  }

  function toggleOutputMod(mod: CatalogModalityOutput) {
    setOutputTypes((prev) => (prev.includes(mod) ? prev.filter((m) => m !== mod) : [...prev, mod]));
  }

  function validate(): UpsertModelCatalogPayload | string {
    const trimmedName = name.trim();
    if (!trimmedName) return 'Model name is required.';
    const trimmedRepo = repoId.trim();
    if (!trimmedRepo || /\s/.test(trimmedRepo)) {
      return 'Repository ID is required and must not contain whitespace.';
    }
    if (inputTypes.length === 0) return 'Select at least one input modality.';
    if (outputTypes.length === 0) return 'Select at least one output modality.';

    const ctxLen = Number(contextLength);
    if (!Number.isInteger(ctxLen) || ctxLen <= 0) {
      return 'Context length must be a positive integer.';
    }
    const maxOut = Number(maxOutputTokens);
    if (!Number.isInteger(maxOut) || maxOut <= 0) {
      return 'Max output tokens must be a positive integer.';
    }
    if (maxOut > ctxLen) {
      return 'Max output tokens cannot exceed context length.';
    }
    const params = Number(parametersB);
    if (!Number.isFinite(params) || params <= 0) {
      return 'Parameters (B) must be greater than 0.';
    }
    const weight = Number(weightGiB || '0');
    if (!Number.isFinite(weight) || weight < 0) {
      return 'Weight (GiB) must be >= 0.';
    }

    return {
      name: trimmedName,
      repoId: trimmedRepo,
      publisher: publisher.trim(),
      task: task.trim(),
      dtype: dtype.trim(),
      weightGiB: weight,
      contextLength: ctxLen,
      maxOutputTokens: maxOut,
      parametersB: params,
      inputTypes,
      outputTypes,
      defaultEngine,
      defaultPreset,
    };
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError('');
    const result = validate();
    if (typeof result === 'string') {
      setError(result);
      return;
    }
    setSaving(true);
    try {
      const saved = initial
        ? await api.updateCatalogModel(initial.id, result)
        : await api.createCatalogModel(result);
      onSaved(saved);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError(err instanceof Error ? err.message : 'Failed to save custom model');
      }
    } finally {
      setSaving(false);
    }
  }

  async function handleDelete() {
    if (!initial) return;
    setError('');
    setDeleting(true);
    try {
      await api.deleteCatalogModel(initial.id);
      onDeleted?.(initial.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete custom model');
    } finally {
      setDeleting(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label={initial ? 'Edit Custom Model' : 'Add Custom Model'}
        className="w-full max-w-2xl max-h-[90vh] rounded-lg border border-theme-border bg-theme-card flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 border-b border-theme-border flex items-center justify-between gap-3 shrink-0">
          <div>
            <h2 className="text-base font-semibold text-theme-text">
              {initial ? 'Edit Custom Model' : 'Add Custom Model'}
            </h2>
            <p className="text-xs text-theme-muted">
              Custom entries are stored in SQLite and never inherit built-in model metadata.
            </p>
          </div>
          <Button
            variant="ghost"
            size="icon"
            onClick={onClose}
            aria-label="Close custom model modal"
          >
            <X className="h-4 w-4" />
          </Button>
        </div>

        <form onSubmit={handleSubmit} noValidate className="flex-1 overflow-y-auto px-6 py-5 space-y-4">
          <FormError message={error} />

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <FieldLabel htmlFor="custom-model-name">Display Name *</FieldLabel>
              <TextInput
                id="custom-model-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Acme Custom 24B"
              />
            </div>
            <div>
              <FieldLabel htmlFor="custom-model-repo-id">Repository ID *</FieldLabel>
              <TextInput
                id="custom-model-repo-id"
                value={repoId}
                onChange={(e) => setRepoId(e.target.value)}
                placeholder="org/model-name"
                className="font-mono"
              />
            </div>
            <div>
              <FieldLabel htmlFor="custom-model-publisher">Publisher</FieldLabel>
              <TextInput
                id="custom-model-publisher"
                value={publisher}
                onChange={(e) => setPublisher(e.target.value)}
                placeholder="Acme AI"
              />
            </div>
            <div>
              <FieldLabel htmlFor="custom-model-task">Task</FieldLabel>
              <TextInput
                id="custom-model-task"
                value={task}
                onChange={(e) => setTask(e.target.value)}
                placeholder="Text Generation"
              />
            </div>
            <div>
              <FieldLabel htmlFor="custom-model-dtype">Data Type (dtype)</FieldLabel>
              <SelectInput
                id="custom-model-dtype"
                value={dtype}
                onChange={(e) => setDtype(e.target.value)}
              >
                <option value="">Unspecified</option>
                {CATALOG_DTYPES.map((dt) => (
                  <option key={dt} value={dt}>
                    {dt}
                  </option>
                ))}
              </SelectInput>
            </div>
            <div>
              <FieldLabel htmlFor="custom-model-parameters-b">Parameters (B) *</FieldLabel>
              <TextInput
                id="custom-model-parameters-b"
                type="number"
                step="0.1"
                min="0"
                value={parametersB}
                onChange={(e) => setParametersB(e.target.value)}
              />
            </div>
            <div>
              <FieldLabel htmlFor="custom-model-weight-gib">Weight Size (GiB)</FieldLabel>
              <TextInput
                id="custom-model-weight-gib"
                type="number"
                step="0.1"
                min="0"
                value={weightGiB}
                onChange={(e) => setWeightGiB(e.target.value)}
              />
            </div>
            <div>
              <FieldLabel htmlFor="custom-model-context-length">Context Length *</FieldLabel>
              <TextInput
                id="custom-model-context-length"
                type="number"
                min="1"
                step="1"
                value={contextLength}
                onChange={(e) => setContextLength(e.target.value)}
              />
            </div>
            <div>
              <FieldLabel htmlFor="custom-model-max-output-tokens">Max Output Tokens *</FieldLabel>
              <TextInput
                id="custom-model-max-output-tokens"
                type="number"
                min="1"
                step="1"
                value={maxOutputTokens}
                onChange={(e) => setMaxOutputTokens(e.target.value)}
              />
            </div>
            <div>
              <FieldLabel htmlFor="custom-model-default-engine">Default Engine</FieldLabel>
              <SelectInput
                id="custom-model-default-engine"
                value={defaultEngine}
                onChange={(e) => setDefaultEngine(e.target.value as EstimateEngine | '')}
              >
                <option value="">None</option>
                {CATALOG_ENGINES.map((eng) => (
                  <option key={eng} value={eng}>
                    {eng}
                  </option>
                ))}
              </SelectInput>
            </div>
            <div className="sm:col-span-2">
              <FieldLabel htmlFor="custom-model-default-preset">Default Dynamo Preset</FieldLabel>
              <SelectInput
                id="custom-model-default-preset"
                value={defaultPreset}
                onChange={(e) => setDefaultPreset(e.target.value as EstimatePreset | '')}
              >
                <option value="">None</option>
                {CATALOG_PRESETS.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </SelectInput>
            </div>
          </div>

          <div className="space-y-2">
            <div className="text-xs font-semibold text-theme-text">Input Modalities *</div>
            <div className="flex flex-wrap gap-2">
              {CATALOG_INPUT_MODALITIES.map((mod) => {
                const checked = inputTypes.includes(mod);
                return (
                  <label
                    key={mod}
                    htmlFor={`custom-model-input-${mod}`}
                    className={cx(
                      'inline-flex items-center gap-2 min-h-9 px-3 rounded-lg border text-xs font-semibold capitalize cursor-pointer transition-colors duration-[120ms]',
                      checked
                        ? 'border-accent bg-accent-tint text-accent'
                        : 'border-theme-border bg-theme-bg text-theme-muted hover:text-theme-text',
                    )}
                  >
                    <input
                      id={`custom-model-input-${mod}`}
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleInputMod(mod)}
                      className="h-3.5 w-3.5 accent-[var(--brand-accent)]"
                    />
                    <span>{mod}</span>
                  </label>
                );
              })}
            </div>
          </div>

          <div className="space-y-2">
            <div className="text-xs font-semibold text-theme-text">Output Modalities *</div>
            <div className="flex flex-wrap gap-2">
              {CATALOG_OUTPUT_MODALITIES.map((mod) => {
                const checked = outputTypes.includes(mod);
                return (
                  <label
                    key={mod}
                    htmlFor={`custom-model-output-${mod}`}
                    className={cx(
                      'inline-flex items-center gap-2 min-h-9 px-3 rounded-lg border text-xs font-semibold capitalize cursor-pointer transition-colors duration-[120ms]',
                      checked
                        ? 'border-accent bg-accent-tint text-accent'
                        : 'border-theme-border bg-theme-bg text-theme-muted hover:text-theme-text',
                    )}
                  >
                    <input
                      id={`custom-model-output-${mod}`}
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleOutputMod(mod)}
                      className="h-3.5 w-3.5 accent-[var(--brand-accent)]"
                    />
                    <span>{mod}</span>
                  </label>
                );
              })}
            </div>
          </div>

          <div className="pt-4 border-t border-theme-border flex flex-wrap items-center justify-between gap-3">
            <div>
              {initial && (
                <Button
                  type="button"
                  variant="dangerOutline"
                  size="sm"
                  onClick={handleDelete}
                  isLoading={deleting}
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Delete Model</span>
                </Button>
              )}
            </div>
            <div className="flex items-center gap-2">
              <Button type="button" variant="secondary" size="sm" onClick={onClose}>
                Cancel
              </Button>
              <Button type="submit" variant="primary" size="sm" isLoading={saving}>
                {initial ? 'Save Changes' : 'Create Model'}
              </Button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}

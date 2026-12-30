// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type {
  CatalogModalityInput,
  CatalogModalityOutput,
  CustomModelCatalogEntry,
  EstimateEngine,
  EstimatePreset,
} from '../../api/client';

export type CatalogModelSource = 'built-in' | 'custom';

export interface CatalogModelItem {
  id: string;
  source: CatalogModelSource;
  name: string;
  repoId: string;
  publisher: string;
  task: string;
  dtype: string;
  weightGiB: number;
  contextLength: number;
  maxOutputTokens: number;
  parametersB: number;
  inputTypes: CatalogModalityInput[];
  outputTypes: CatalogModalityOutput[];
  defaultEngine?: EstimateEngine | '';
  defaultPreset?: EstimatePreset | '';
  createdAt?: string;
  updatedAt?: string;
}

export interface CatalogFilterState {
  search: string;
  source: 'all' | CatalogModelSource;
  publishers: string[];
  tasks: string[];
  inputTypes: CatalogModalityInput[];
  outputTypes: CatalogModalityOutput[];
  dtype: string;
  contextRange: [number, number] | null;
  maxOutputRange: [number, number] | null;
  paramsRange: [number, number] | null;
}

export interface CatalogFilterBounds {
  contextMin: number;
  contextMax: number;
  maxOutputMin: number;
  maxOutputMax: number;
  paramsMin: number;
  paramsMax: number;
}

export const CATALOG_INPUT_MODALITIES: CatalogModalityInput[] = ['text', 'image', 'audio', 'video'];
export const CATALOG_OUTPUT_MODALITIES: CatalogModalityOutput[] = [
  'text',
  'image',
  'audio',
  'video',
  'embedding',
  'score',
];
export const CATALOG_DTYPES = ['bf16', 'fp16', 'fp8', 'int8', 'int4', 'fp32'] as const;
export const CATALOG_ENGINES: EstimateEngine[] = ['vllm', 'sglang', 'trtllm'];
export const CATALOG_PRESETS: EstimatePreset[] = [
  'dynamo-agg',
  'dynamo-kv-router',
  'dynamo-disagg',
  'dynamo-wide-ep',
];

export const EMPTY_CATALOG_FILTERS: CatalogFilterState = {
  search: '',
  source: 'all',
  publishers: [],
  tasks: [],
  inputTypes: [],
  outputTypes: [],
  dtype: '',
  contextRange: null,
  maxOutputRange: null,
  paramsRange: null,
};

// Curated open-source catalog lives strictly in frontend TypeScript (never embedded in the Go binary).
export const BUILT_IN_CATALOG_MODELS: CatalogModelItem[] = [
  {
    id: 'builtin-qwen3-8b',
    source: 'built-in',
    name: 'Qwen3 8B',
    repoId: 'Qwen/Qwen3-8B',
    publisher: 'Qwen',
    task: 'Text Generation',
    dtype: 'bf16',
    weightGiB: 16,
    contextLength: 40960,
    maxOutputTokens: 32768,
    parametersB: 8.2,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-agg',
  },
  {
    id: 'builtin-qwen3-14b',
    source: 'built-in',
    name: 'Qwen3 14B',
    repoId: 'Qwen/Qwen3-14B',
    publisher: 'Qwen',
    task: 'Text Generation',
    dtype: 'bf16',
    weightGiB: 28,
    contextLength: 40960,
    maxOutputTokens: 32768,
    parametersB: 14.8,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-kv-router',
  },
  {
    id: 'builtin-qwen3-32b',
    source: 'built-in',
    name: 'Qwen3 32B',
    repoId: 'Qwen/Qwen3-32B',
    publisher: 'Qwen',
    task: 'Reasoning',
    dtype: 'bf16',
    weightGiB: 62,
    contextLength: 40960,
    maxOutputTokens: 32768,
    parametersB: 32.8,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-disagg',
  },
  {
    id: 'builtin-qwen3-235b-a22b',
    source: 'built-in',
    name: 'Qwen3 235B-A22B (MoE)',
    repoId: 'Qwen/Qwen3-235B-A22B',
    publisher: 'Qwen',
    task: 'Reasoning',
    dtype: 'fp8',
    weightGiB: 235,
    contextLength: 40960,
    maxOutputTokens: 32768,
    parametersB: 235,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'sglang',
    defaultPreset: 'dynamo-wide-ep',
  },
  {
    id: 'builtin-qwen25-vl-7b',
    source: 'built-in',
    name: 'Qwen2.5-VL 7B Instruct',
    repoId: 'Qwen/Qwen2.5-VL-7B-Instruct',
    publisher: 'Qwen',
    task: 'Vision-Language',
    dtype: 'bf16',
    weightGiB: 16,
    contextLength: 32768,
    maxOutputTokens: 8192,
    parametersB: 8.3,
    inputTypes: ['text', 'image', 'video'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-agg',
  },
  {
    id: 'builtin-deepseek-r1',
    source: 'built-in',
    name: 'DeepSeek-R1',
    repoId: 'deepseek-ai/DeepSeek-R1',
    publisher: 'DeepSeek',
    task: 'Reasoning',
    dtype: 'fp8',
    weightGiB: 642,
    contextLength: 131072,
    maxOutputTokens: 32768,
    parametersB: 671,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'sglang',
    defaultPreset: 'dynamo-wide-ep',
  },
  {
    id: 'builtin-deepseek-v3',
    source: 'built-in',
    name: 'DeepSeek-V3',
    repoId: 'deepseek-ai/DeepSeek-V3',
    publisher: 'DeepSeek',
    task: 'Text Generation',
    dtype: 'fp8',
    weightGiB: 642,
    contextLength: 131072,
    maxOutputTokens: 16384,
    parametersB: 671,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'sglang',
    defaultPreset: 'dynamo-wide-ep',
  },
  {
    id: 'builtin-deepseek-v2-lite',
    source: 'built-in',
    name: 'DeepSeek-V2-Lite Chat',
    repoId: 'deepseek-ai/DeepSeek-V2-Lite-Chat',
    publisher: 'DeepSeek',
    task: 'Text Generation',
    dtype: 'bf16',
    weightGiB: 31,
    contextLength: 32768,
    maxOutputTokens: 4096,
    parametersB: 15.7,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-agg',
  },
  {
    id: 'builtin-deepseek-r1-distill-qwen-32b',
    source: 'built-in',
    name: 'DeepSeek-R1 Distill Qwen 32B',
    repoId: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B',
    publisher: 'DeepSeek',
    task: 'Reasoning',
    dtype: 'bf16',
    weightGiB: 62,
    contextLength: 131072,
    maxOutputTokens: 32768,
    parametersB: 32.8,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-disagg',
  },
  {
    id: 'builtin-llama-33-70b',
    source: 'built-in',
    name: 'Llama 3.3 70B Instruct',
    repoId: 'meta-llama/Llama-3.3-70B-Instruct',
    publisher: 'Meta',
    task: 'Text Generation',
    dtype: 'bf16',
    weightGiB: 132,
    contextLength: 131072,
    maxOutputTokens: 16384,
    parametersB: 70.6,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-disagg',
  },
  {
    id: 'builtin-llama-31-8b',
    source: 'built-in',
    name: 'Llama 3.1 8B Instruct',
    repoId: 'meta-llama/Llama-3.1-8B-Instruct',
    publisher: 'Meta',
    task: 'Text Generation',
    dtype: 'bf16',
    weightGiB: 15,
    contextLength: 131072,
    maxOutputTokens: 8192,
    parametersB: 8,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'trtllm',
    defaultPreset: 'dynamo-agg',
  },
  {
    id: 'builtin-mistral-small-31-24b',
    source: 'built-in',
    name: 'Mistral Small 3.1 24B',
    repoId: 'mistralai/Mistral-Small-3.1-24B-Instruct-2503',
    publisher: 'Mistral AI',
    task: 'Vision-Language',
    dtype: 'bf16',
    weightGiB: 45,
    contextLength: 131072,
    maxOutputTokens: 16384,
    parametersB: 24,
    inputTypes: ['text', 'image'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-kv-router',
  },
  {
    id: 'builtin-mixtral-8x7b',
    source: 'built-in',
    name: 'Mixtral 8x7B Instruct',
    repoId: 'mistralai/Mixtral-8x7B-Instruct-v0.1',
    publisher: 'Mistral AI',
    task: 'Text Generation',
    dtype: 'bf16',
    weightGiB: 88,
    contextLength: 32768,
    maxOutputTokens: 8192,
    parametersB: 46.7,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-wide-ep',
  },
  {
    id: 'builtin-gemma-3-27b',
    source: 'built-in',
    name: 'Gemma 3 27B IT',
    repoId: 'google/gemma-3-27b-it',
    publisher: 'Google',
    task: 'Vision-Language',
    dtype: 'bf16',
    weightGiB: 52,
    contextLength: 131072,
    maxOutputTokens: 8192,
    parametersB: 27,
    inputTypes: ['text', 'image'],
    outputTypes: ['text'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-agg',
  },
  {
    id: 'builtin-nemotron-super-49b',
    source: 'built-in',
    name: 'Llama 3.3 Nemotron Super 49B',
    repoId: 'nvidia/Llama-3.3-Nemotron-Super-49B-v1',
    publisher: 'NVIDIA',
    task: 'Reasoning',
    dtype: 'bf16',
    weightGiB: 92,
    contextLength: 131072,
    maxOutputTokens: 32768,
    parametersB: 49,
    inputTypes: ['text'],
    outputTypes: ['text'],
    defaultEngine: 'trtllm',
    defaultPreset: 'dynamo-disagg',
  },
  {
    id: 'builtin-bge-m3',
    source: 'built-in',
    name: 'BGE-M3 Embeddings',
    repoId: 'BAAI/bge-m3',
    publisher: 'BAAI',
    task: 'Embeddings',
    dtype: 'fp16',
    weightGiB: 1.1,
    contextLength: 8192,
    maxOutputTokens: 8192,
    parametersB: 0.6,
    inputTypes: ['text'],
    outputTypes: ['embedding'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-agg',
  },
  {
    id: 'builtin-bge-reranker-v2-m3',
    source: 'built-in',
    name: 'BGE Reranker v2-M3',
    repoId: 'BAAI/bge-reranker-v2-m3',
    publisher: 'BAAI',
    task: 'Reranking',
    dtype: 'fp16',
    weightGiB: 1.1,
    contextLength: 8192,
    maxOutputTokens: 512,
    parametersB: 0.6,
    inputTypes: ['text'],
    outputTypes: ['score'],
    defaultEngine: 'vllm',
    defaultPreset: 'dynamo-agg',
  },
];

// Convert a persisted custom entry strictly from backend fields (never inheriting built-in metadata).
export function toCatalogModelItem(entry: CustomModelCatalogEntry): CatalogModelItem {
  return {
    id: entry.id,
    source: 'custom',
    name: entry.name,
    repoId: entry.repoId,
    publisher: entry.publisher || 'Custom',
    task: entry.task || 'Custom',
    dtype: entry.dtype || 'unspecified',
    weightGiB: entry.weightGiB,
    contextLength: entry.contextLength,
    maxOutputTokens: entry.maxOutputTokens,
    parametersB: entry.parametersB,
    inputTypes: entry.inputTypes,
    outputTypes: entry.outputTypes,
    defaultEngine: entry.defaultEngine,
    defaultPreset: entry.defaultPreset,
    createdAt: entry.createdAt,
    updatedAt: entry.updatedAt,
  };
}

export function mergeCatalogModels(customEntries: CustomModelCatalogEntry[]): CatalogModelItem[] {
  const custom = customEntries.map(toCatalogModelItem);
  return [...custom, ...BUILT_IN_CATALOG_MODELS];
}

export function computeCatalogBounds(items: CatalogModelItem[]): CatalogFilterBounds {
  if (items.length === 0) {
    return {
      contextMin: 512,
      contextMax: 131072,
      maxOutputMin: 256,
      maxOutputMax: 32768,
      paramsMin: 0,
      paramsMax: 700,
    };
  }
  let contextMin = items[0].contextLength;
  let contextMax = items[0].contextLength;
  let maxOutputMin = items[0].maxOutputTokens;
  let maxOutputMax = items[0].maxOutputTokens;
  let paramsMin = items[0].parametersB;
  let paramsMax = items[0].parametersB;
  for (const item of items) {
    contextMin = Math.min(contextMin, item.contextLength);
    contextMax = Math.max(contextMax, item.contextLength);
    maxOutputMin = Math.min(maxOutputMin, item.maxOutputTokens);
    maxOutputMax = Math.max(maxOutputMax, item.maxOutputTokens);
    paramsMin = Math.min(paramsMin, item.parametersB);
    paramsMax = Math.max(paramsMax, item.parametersB);
  }
  return {
    contextMin: Math.max(0, Math.floor(contextMin)),
    contextMax: Math.max(Math.ceil(contextMax), Math.floor(contextMin) + 1024),
    maxOutputMin: Math.max(0, Math.floor(maxOutputMin)),
    maxOutputMax: Math.max(Math.ceil(maxOutputMax), Math.floor(maxOutputMin) + 512),
    paramsMin: Math.max(0, Math.floor(paramsMin)),
    paramsMax: Math.max(Math.ceil(paramsMax), Math.floor(paramsMin) + 1),
  };
}

export function filterCatalogModels(items: CatalogModelItem[], filters: CatalogFilterState): CatalogModelItem[] {
  const q = filters.search.trim().toLowerCase();
  return items.filter((item) => {
    if (filters.source !== 'all' && item.source !== filters.source) return false;
    if (q) {
      const hay = `${item.name} ${item.repoId} ${item.publisher} ${item.task} ${item.dtype}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    if (filters.publishers.length > 0 && !filters.publishers.includes(item.publisher)) return false;
    if (filters.tasks.length > 0 && !filters.tasks.includes(item.task)) return false;
    if (filters.dtype && item.dtype.toLowerCase() !== filters.dtype.toLowerCase()) return false;
    if (filters.inputTypes.length > 0 && !filters.inputTypes.every((m) => item.inputTypes.includes(m))) {
      return false;
    }
    if (filters.outputTypes.length > 0 && !filters.outputTypes.every((m) => item.outputTypes.includes(m))) {
      return false;
    }
    if (filters.contextRange) {
      if (item.contextLength < filters.contextRange[0] || item.contextLength > filters.contextRange[1]) {
        return false;
      }
    }
    if (filters.maxOutputRange) {
      if (item.maxOutputTokens < filters.maxOutputRange[0] || item.maxOutputTokens > filters.maxOutputRange[1]) {
        return false;
      }
    }
    if (filters.paramsRange) {
      if (item.parametersB < filters.paramsRange[0] || item.parametersB > filters.paramsRange[1]) {
        return false;
      }
    }
    return true;
  });
}

export function countActiveFilters(filters: CatalogFilterState): number {
  let count = 0;
  if (filters.search.trim()) count++;
  if (filters.publishers.length > 0) count += filters.publishers.length;
  if (filters.tasks.length > 0) count += filters.tasks.length;
  if (filters.inputTypes.length > 0) count += filters.inputTypes.length;
  if (filters.outputTypes.length > 0) count += filters.outputTypes.length;
  if (filters.dtype) count++;
  if (filters.contextRange) count++;
  if (filters.maxOutputRange) count++;
  if (filters.paramsRange) count++;
  return count;
}

export function formatTokenCount(tokens: number): string {
  if (tokens >= 1024) {
    const k = tokens / 1024;
    return `${Number.isInteger(k) ? k : k.toFixed(1)}K`;
  }
  return String(tokens);
}

export function formatParamsB(paramsB: number): string {
  if (paramsB < 1) return `${Math.round(paramsB * 1000)}M`;
  return `${Number.isInteger(paramsB) ? paramsB : paramsB.toFixed(1)}B`;
}

export function formatWeightGiB(weightGiB: number): string {
  if (!weightGiB || weightGiB <= 0) return '—';
  return `${weightGiB >= 10 ? Math.round(weightGiB) : weightGiB.toFixed(1)} GiB`;
}

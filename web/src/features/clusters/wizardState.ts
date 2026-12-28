// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

import type {
  AdoptVolumeSpec,
  ClusterProbeRequest,
  ClusterProbeResponse,
  CreateClusterRequest,
  ReusablePVCInfo,
} from '../../api/client';

export type WizardMode = 'basic' | 'advanced';
export type BasicWizardStep = 'setup' | 'review' | 'register';

export const DEFAULT_STORAGE_NAMESPACE = 'gpuvortex-storage';

export interface AdvancedSettingDiff {
  field: 'storageNamespace' | 'prometheusUrl';
  label: string;
  defaultValue: string;
  currentValue: string;
}

export interface ClusterWizardState {
  mode: WizardMode;
  step: BasicWizardStep;
  name: string;
  description: string;
  kubeconfig: string;
  storageNamespace: string;
  prometheusUrl: string;
  adoptVolumes: AdoptVolumeSpec[];
  scanAdoptedVolumes: boolean;
  scanTouched: boolean;
  pendingModeSwitchTo: WizardMode | null;
}

export type WizardAction =
  | { type: 'set_field'; field: 'name' | 'description' | 'kubeconfig' | 'storageNamespace' | 'prometheusUrl'; value: string }
  | { type: 'request_mode_switch'; mode: WizardMode }
  | { type: 'confirm_mode_switch' }
  | { type: 'cancel_mode_switch' }
  | { type: 'set_step'; step: BasicWizardStep }
  | { type: 'toggle_adopt_pvc'; pvc: ReusablePVCInfo; namespace: string }
  | { type: 'set_scan_adopted'; enabled: boolean }
  | { type: 'reconcile_probe'; probe: ClusterProbeResponse }
  | { type: 'reset_after_register' };

export function createInitialWizardState(): ClusterWizardState {
  return {
    mode: 'basic',
    step: 'setup',
    name: '',
    description: '',
    kubeconfig: '',
    storageNamespace: '',
    prometheusUrl: '',
    adoptVolumes: [],
    scanAdoptedVolumes: false,
    scanTouched: false,
    pendingModeSwitchTo: null,
  };
}

export function getAdvancedSettingsDiff(state: ClusterWizardState): AdvancedSettingDiff[] {
  const diffs: AdvancedSettingDiff[] = [];
  const ns = state.storageNamespace.trim();
  if (ns !== '' && ns !== DEFAULT_STORAGE_NAMESPACE) {
    diffs.push({
      field: 'storageNamespace',
      label: 'Storage Namespace',
      defaultValue: DEFAULT_STORAGE_NAMESPACE,
      currentValue: ns,
    });
  }
  const promUrl = state.prometheusUrl.trim();
  if (promUrl !== '') {
    diffs.push({
      field: 'prometheusUrl',
      label: 'Prometheus URL',
      defaultValue: 'Not set',
      currentValue: promUrl,
    });
  }
  return diffs;
}

export function hasNonDefaultAdvancedSettings(state: ClusterWizardState): boolean {
  return getAdvancedSettingsDiff(state).length > 0;
}

export function isKubeconfigSourceReady(kubeconfig: string): boolean {
  const trimmed = kubeconfig.trim();
  if (trimmed === '') {
    return true;
  }
  const hasClusters = /(?:^|\n)\s*clusters\s*:/m.test(trimmed) || /"clusters"\s*:/.test(trimmed);
  const hasStructure =
    /(?:^|\n)\s*(?:apiVersion|contexts|users|current-context)\s*:/m.test(trimmed) ||
    /"server"\s*:|\bserver\s*:/m.test(trimmed);
  return hasClusters && hasStructure;
}

export function shouldAutoProbe(state: ClusterWizardState): boolean {
  return state.mode === 'basic' && state.name.trim().length > 0 && isKubeconfigSourceReady(state.kubeconfig);
}

export function getProbeRequestKey(state: ClusterWizardState): string {
  return JSON.stringify({
    kubeconfig: state.kubeconfig.trim(),
    storageNamespace: state.storageNamespace.trim(),
    prometheusUrl: state.prometheusUrl.trim(),
  });
}

export function buildProbeRequest(state: ClusterWizardState): ClusterProbeRequest {
  const req: ClusterProbeRequest = {
    kubeconfig: state.kubeconfig,
  };
  const storageNamespace = state.storageNamespace.trim();
  if (storageNamespace !== '') {
    req.storageNamespace = storageNamespace;
  }
  const prometheusUrl = state.prometheusUrl.trim();
  if (prometheusUrl !== '') {
    req.prometheusUrl = prometheusUrl;
  }
  return req;
}

export function buildCreateClusterRequest(state: ClusterWizardState): CreateClusterRequest {
  const req: CreateClusterRequest = {
    name: state.name.trim(),
    description: state.description.trim(),
    kubeconfig: state.kubeconfig,
  };
  if (state.adoptVolumes.length > 0) {
    req.adoptVolumes = state.adoptVolumes.map((vol) => ({ ...vol }));
    req.scanAdoptedVolumes = state.scanAdoptedVolumes;
  }
  return req;
}

export function requestModeSwitch(state: ClusterWizardState, targetMode: WizardMode): ClusterWizardState {
  if (targetMode === state.mode) {
    return state.pendingModeSwitchTo === null ? state : { ...state, pendingModeSwitchTo: null };
  }
  if (state.mode === 'advanced' && targetMode === 'basic' && hasNonDefaultAdvancedSettings(state)) {
    return {
      ...state,
      pendingModeSwitchTo: 'basic',
    };
  }
  return {
    ...state,
    mode: targetMode,
    pendingModeSwitchTo: null,
  };
}

export function confirmModeSwitch(state: ClusterWizardState): ClusterWizardState {
  if (!state.pendingModeSwitchTo) {
    return state;
  }
  return {
    ...state,
    mode: state.pendingModeSwitchTo,
    pendingModeSwitchTo: null,
  };
}

export function cancelModeSwitch(state: ClusterWizardState): ClusterWizardState {
  if (state.pendingModeSwitchTo === null) {
    return state;
  }
  return {
    ...state,
    pendingModeSwitchTo: null,
  };
}

export function setBasicStep(state: ClusterWizardState, step: BasicWizardStep): ClusterWizardState {
  if (state.step === step) {
    return state;
  }
  return {
    ...state,
    step,
  };
}

export function toggleAdoptPvc(
  state: ClusterWizardState,
  pvc: ReusablePVCInfo,
  namespace: string,
): ClusterWizardState {
  const exists = state.adoptVolumes.some((v) => v.name === pvc.name);
  let nextVolumes: AdoptVolumeSpec[];
  if (exists) {
    nextVolumes = state.adoptVolumes.filter((v) => v.name !== pvc.name);
  } else {
    const resolvedNamespace = namespace.trim() || DEFAULT_STORAGE_NAMESPACE;
    const spec: AdoptVolumeSpec = {
      name: pvc.name,
      kind: 'pvc',
      capacity: pvc.capacity,
      namespace: resolvedNamespace,
    };
    if (pvc.storageClass) {
      spec.storageClass = pvc.storageClass;
    }
    nextVolumes = [...state.adoptVolumes, spec];
  }

  let nextScan = state.scanAdoptedVolumes;
  if (!state.scanTouched) {
    if (state.adoptVolumes.length === 0 && nextVolumes.length > 0) {
      nextScan = true;
    } else if (nextVolumes.length === 0) {
      nextScan = false;
    }
  }

  return {
    ...state,
    adoptVolumes: nextVolumes,
    scanAdoptedVolumes: nextScan,
  };
}

export function setScanAdoptedVolumes(state: ClusterWizardState, enabled: boolean): ClusterWizardState {
  return {
    ...state,
    scanAdoptedVolumes: enabled,
    scanTouched: true,
  };
}

export function reconcileAdoptVolumesWithProbe(
  state: ClusterWizardState,
  probe: ClusterProbeResponse,
): ClusterWizardState {
  if (probe.storageReuse.accessLevel !== 'verified' || state.adoptVolumes.length === 0) {
    return state;
  }
  const byName = new Map(probe.storageReuse.pvcs.map((pvc) => [pvc.name, pvc]));
  const resolvedNamespace = probe.storageReuse.namespace.trim() || DEFAULT_STORAGE_NAMESPACE;
  const nextVolumes: AdoptVolumeSpec[] = [];
  for (const selected of state.adoptVolumes) {
    const matched = byName.get(selected.name);
    if (!matched) {
      continue;
    }
    const updated: AdoptVolumeSpec = {
      name: matched.name,
      kind: 'pvc',
      capacity: matched.capacity,
      namespace: resolvedNamespace,
    };
    if (matched.storageClass) {
      updated.storageClass = matched.storageClass;
    }
    nextVolumes.push(updated);
  }
  const nextScan = nextVolumes.length === 0 && !state.scanTouched ? false : state.scanAdoptedVolumes;
  return {
    ...state,
    adoptVolumes: nextVolumes,
    scanAdoptedVolumes: nextScan,
  };
}

export function resetAfterRegister(state: ClusterWizardState): ClusterWizardState {
  return {
    ...createInitialWizardState(),
    mode: state.mode,
  };
}

export function wizardReducer(state: ClusterWizardState, action: WizardAction): ClusterWizardState {
  switch (action.type) {
    case 'set_field':
      return {
        ...state,
        [action.field]: action.value,
      };
    case 'request_mode_switch':
      return requestModeSwitch(state, action.mode);
    case 'confirm_mode_switch':
      return confirmModeSwitch(state);
    case 'cancel_mode_switch':
      return cancelModeSwitch(state);
    case 'set_step':
      return setBasicStep(state, action.step);
    case 'toggle_adopt_pvc':
      return toggleAdoptPvc(state, action.pvc, action.namespace);
    case 'set_scan_adopted':
      return setScanAdoptedVolumes(state, action.enabled);
    case 'reconcile_probe':
      return reconcileAdoptVolumesWithProbe(state, action.probe);
    case 'reset_after_register':
      return resetAfterRegister(state);
  }
}

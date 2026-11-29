import type { CustomSignTemplate } from '../types/sign';

const STORAGE_KEY = 'signbridge.custom_signs.v1';
const SETTINGS_KEY = 'signbridge.settings.v1';

export function loadCustomSigns(): CustomSignTemplate[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is CustomSignTemplate =>
        Boolean(item) && typeof item === 'object' && typeof (item as CustomSignTemplate).id === 'string'
    );
  } catch {
    return [];
  }
}

export function saveCustomSigns(signs: CustomSignTemplate[]): boolean {
  if (typeof window === 'undefined') return false;
  try {
    // Store float sequences rounded to 4 decimals so dozens of signs fit easily inside localStorage.
    const compact = signs.map((tpl) => ({
      ...tpl,
      samples: tpl.samples.map((s) => s.map((row) => row.map((v) => Math.round(v * 10000) / 10000))),
      meanSequence: tpl.meanSequence.map((row) => row.map((v) => Math.round(v * 10000) / 10000)),
    }));
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
    return true;
  } catch {
    return false;
  }
}

export function loadStoredSettings<T extends object>(defaults: T): T {
  if (typeof window === 'undefined') return defaults;
  try {
    const raw = window.localStorage.getItem(SETTINGS_KEY);
    if (!raw) return defaults;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return defaults;
    return { ...defaults, ...(parsed as Partial<T>) };
  } catch {
    return defaults;
  }
}

export function saveStoredSettings<T>(settings: T): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage quota exceptions cleanly.
  }
}

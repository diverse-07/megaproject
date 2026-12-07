import type { ConversationEntry, CustomSignTemplate } from '../types/sign';

export const DEFAULT_SESSION_ID = 'default-studio';

export interface CloudStatus {
  connected: boolean;
  turnsCount: number;
  packsCount: number;
}

export async function fetchCloudHealth(): Promise<CloudStatus> {
  try {
    const res = await fetch('/api/health');
    if (!res.ok) return { connected: false, turnsCount: 0, packsCount: 0 };
    const data = (await res.json()) as { ok?: boolean; turns?: number; packs?: number };
    return {
      connected: Boolean(data.ok),
      turnsCount: data.turns ?? 0,
      packsCount: data.packs ?? 0,
    };
  } catch {
    return { connected: false, turnsCount: 0, packsCount: 0 };
  }
}

export async function loadCloudTurns(sessionId = DEFAULT_SESSION_ID): Promise<ConversationEntry[] | null> {
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/turns`);
    if (!res.ok) return null;
    const data = (await res.json()) as { turns?: ConversationEntry[] };
    return Array.isArray(data.turns) ? data.turns : null;
  } catch {
    return null;
  }
}

export async function saveCloudTurn(
  entry: ConversationEntry,
  sessionId = DEFAULT_SESSION_ID
): Promise<boolean> {
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/turns`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(entry),
    });
    return res.ok;
  } catch {
    return false;
  }
}

export async function clearCloudTurns(sessionId = DEFAULT_SESSION_ID): Promise<boolean> {
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/turns`, {
      method: 'DELETE',
    });
    return res.ok;
  } catch {
    return false;
  }
}

export async function shareCustomSignToCloud(
  tpl: CustomSignTemplate
): Promise<{ shareCode: string } | null> {
  try {
    const res = await fetch('/api/signpacks', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(tpl),
    });
    if (!res.ok) return null;
    const data = (await res.json()) as { shareCode?: string };
    return data.shareCode ? { shareCode: data.shareCode } : null;
  } catch {
    return null;
  }
}

export async function fetchCustomSignByCode(code: string): Promise<CustomSignTemplate | null> {
  const clean = code.trim().toUpperCase();
  if (!clean) return null;
  try {
    const res = await fetch(`/api/signpacks/${encodeURIComponent(clean)}`);
    if (!res.ok) return null;
    const data = (await res.json()) as { sign?: CustomSignTemplate };
    return data.sign ?? null;
  } catch {
    return null;
  }
}

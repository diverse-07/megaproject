import { describe, expect, it } from 'vitest';
import app from '../index';

interface StoredTurn {
  id: string;
  session_id: string;
  role: string;
  raw_glosses: string | null;
  text: string;
  pack: string | null;
  created_at: number;
}

interface StoredPack {
  id: string;
  share_code: string;
  label: string;
  spoken_phrase: string;
  payload_json: string;
  sample_count: number;
  created_at: number;
  updated_at: number;
}

/**
 * Minimal parameterized in-memory D1 mock verifying SQL bindings and Worker Hono routes.
 */
function createMockEnv(shouldFail = false): Env {
  const turns: StoredTurn[] = [];
  const packs: StoredPack[] = [];

  const db = {
    prepare(sql: string) {
      let args: unknown[] = [];
      const stmt = {
        bind(...params: unknown[]) {
          args = params;
          return stmt;
        },
        async first<T = Record<string, unknown>>() {
          if (shouldFail) throw new Error('Simulated D1 failure');
          if (sql.includes('COUNT(*) FROM conversation_turns')) {
            return { turns: turns.length, packs: packs.length } as unknown as T;
          }
          if (sql.includes('FROM custom_sign_packs WHERE share_code = ?')) {
            const code = String(args[0] ?? '');
            const found = packs.find((p) => p.share_code === code);
            if (!found) return null;
            return { payloadJson: found.payload_json, shareCode: found.share_code } as unknown as T;
          }
          return null;
        },
        async all() {
          if (shouldFail) throw new Error('Simulated D1 failure');
          if (sql.includes('FROM conversation_turns')) {
            const sessionId = String(args[0] ?? '');
            return {
              results: turns
                .filter((t) => t.session_id === sessionId)
                .map((t) => ({
                  id: t.id,
                  role: t.role,
                  rawGlosses: t.raw_glosses,
                  text: t.text,
                  pack: t.pack,
                  timestamp: t.created_at,
                })),
            };
          }
          if (sql.includes('FROM custom_sign_packs')) {
            return {
              results: packs.map((p) => ({
                id: p.id,
                shareCode: p.share_code,
                label: p.label,
                spokenPhrase: p.spoken_phrase,
                sampleCount: p.sample_count,
                createdAt: p.created_at,
              })),
            };
          }
          return { results: [] };
        },
        async run() {
          if (shouldFail) throw new Error('Simulated D1 failure');
          if (sql.includes('INSERT OR REPLACE INTO conversation_turns')) {
            const [id, session_id, role, raw_glosses, text, pack, created_at] = args as [
              string,
              string,
              string,
              string | null,
              string,
              string | null,
              number,
            ];
            const idx = turns.findIndex((t) => t.id === id);
            const row: StoredTurn = { id, session_id, role, raw_glosses, text, pack, created_at };
            if (idx >= 0) turns[idx] = row;
            else turns.push(row);
          } else if (sql.includes('DELETE FROM conversation_turns WHERE session_id = ?')) {
            const sessionId = String(args[0] ?? '');
            for (let i = turns.length - 1; i >= 0; i -= 1) {
              if (turns[i]?.session_id === sessionId) turns.splice(i, 1);
            }
          } else if (sql.includes('INSERT INTO custom_sign_packs')) {
            const [id, share_code, label, spoken_phrase, payload_json, sample_count, created_at, updated_at] = args as [
              string,
              string,
              string,
              string,
              string,
              number,
              number,
              number,
            ];
            packs.push({ id, share_code, label, spoken_phrase, payload_json, sample_count, created_at, updated_at });
          }
          return { success: true };
        },
      };
      return stmt;
    },
  };

  return { DB: db as unknown as D1Database };
}

describe('SignBridge Hono Worker API', () => {
  it('reports health status and database counts', async () => {
    const env = createMockEnv();
    const res = await app.request('/api/health', {}, env);
    expect(res.status).toBe(200);
    const body = (await res.json()) as { ok: boolean; database: string; turns: number; packs: number };
    expect(body).toMatchObject({ ok: true, database: 'signbridge-db', turns: 0, packs: 0 });
  });

  it('returns 500 JSON when D1 is unavailable on health check', async () => {
    const env = createMockEnv(true);
    const res = await app.request('/api/health', {}, env);
    expect(res.status).toBe(500);
    const body = (await res.json()) as { ok: boolean; error: string };
    expect(body.ok).toBe(false);
  });

  it('validates, persists, reads, and clears conversation turns', async () => {
    const env = createMockEnv();

    const invalid = await app.request(
      '/api/sessions/default-studio/turns',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ role: 'admin', text: '' }),
      },
      env
    );
    expect(invalid.status).toBe(400);

    const saved = await app.request(
      '/api/sessions/default-studio/turns',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id: 'turn-1',
          role: 'signer',
          rawGlosses: 'HELP · WATER',
          text: 'Please help me get water.',
          pack: 'ISL',
        }),
      },
      env
    );
    expect(saved.status).toBe(201);

    const fetched = await app.request('/api/sessions/default-studio/turns', {}, env);
    expect(fetched.status).toBe(200);
    const data = (await fetched.json()) as { turns: Array<{ id: string; text: string }> };
    expect(data.turns).toHaveLength(1);
    expect(data.turns[0]?.text).toBe('Please help me get water.');

    const cleared = await app.request('/api/sessions/default-studio/turns', { method: 'DELETE' }, env);
    expect(cleared.status).toBe(200);

    const afterClear = await app.request('/api/sessions/default-studio/turns', {}, env);
    const emptyData = (await afterClear.json()) as { turns: unknown[] };
    expect(emptyData.turns).toHaveLength(0);
  });

  it('creates shareable 6-character custom sign codes and retrieves templates', async () => {
    const env = createMockEnv();
    const tpl = {
      id: 'custom_chai',
      label: 'Chai',
      spokenPhrase: 'Could I have tea please?',
      meanSequence: [[0.1, 0.2, 0.3]],
      samples: [[[0.1, 0.2, 0.3]]],
      threshold: 0.32,
      createdAt: Date.now(),
    };

    const created = await app.request(
      '/api/signpacks',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(tpl),
      },
      env
    );
    expect(created.status).toBe(201);
    const { shareCode } = (await created.json()) as { ok: boolean; shareCode: string };
    expect(shareCode).toMatch(/^[A-HJ-NP-Z2-9]{6}$/);

    const badFormat = await app.request('/api/signpacks/bad-code!', {}, env);
    expect(badFormat.status).toBe(400);

    const notFound = await app.request('/api/signpacks/ZZZZZZ', {}, env);
    expect(notFound.status).toBe(404);

    const fetched = await app.request(`/api/signpacks/${shareCode}`, {}, env);
    expect(fetched.status).toBe(200);
    const loaded = (await fetched.json()) as { shareCode: string; sign: { label: string } };
    expect(loaded.sign.label).toBe('Chai');
  });
});

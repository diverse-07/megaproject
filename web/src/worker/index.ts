import { Hono } from 'hono';

const app = new Hono<{ Bindings: Env }>();

const SHARE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';

function generateShareCode(len = 6): string {
  const bytes = new Uint8Array(len);
  crypto.getRandomValues(bytes);
  let out = '';
  for (let i = 0; i < len; i += 1) {
    out += SHARE_ALPHABET[(bytes[i] ?? 0) % SHARE_ALPHABET.length]!;
  }
  return out;
}

function logEvent(event: string, data: Record<string, unknown> = {}): void {
  console.log(JSON.stringify({ ts: new Date().toISOString(), event, ...data }));
}

app.get('/api/health', async (c) => {
  try {
    const counts = await c.env.DB.prepare(
      'SELECT (SELECT COUNT(*) FROM conversation_turns) AS turns, (SELECT COUNT(*) FROM custom_sign_packs) AS packs'
    ).first<{ turns: number; packs: number }>();

    return c.json({
      ok: true,
      service: 'signbridge-worker',
      database: 'signbridge-db',
      turns: counts?.turns ?? 0,
      packs: counts?.packs ?? 0,
    });
  } catch (err) {
    console.error(JSON.stringify({ ts: new Date().toISOString(), event: 'health_error', error: String(err) }));
    return c.json({ ok: false, error: 'Database unavailable' }, 500);
  }
});

app.get('/api/sessions/:sessionId/turns', async (c) => {
  const sessionId = c.req.param('sessionId').trim();
  if (!sessionId || sessionId.length > 64) {
    return c.json({ error: 'Invalid session ID' }, 400);
  }

  try {
    const rows = await c.env.DB.prepare(
      `SELECT id, role, raw_glosses AS rawGlosses, text, pack, created_at AS timestamp
       FROM conversation_turns
       WHERE session_id = ?
       ORDER BY created_at ASC
       LIMIT 200`
    )
      .bind(sessionId)
      .all();

    return c.json({ sessionId, turns: rows.results });
  } catch (err) {
    console.error(JSON.stringify({ ts: new Date().toISOString(), event: 'get_turns_error', error: String(err) }));
    return c.json({ error: 'Failed to load turns' }, 500);
  }
});

app.post('/api/sessions/:sessionId/turns', async (c) => {
  const sessionId = c.req.param('sessionId').trim();
  if (!sessionId || sessionId.length > 64) {
    return c.json({ error: 'Invalid session ID' }, 400);
  }

  let body: unknown;
  try {
    body = await c.req.json();
  } catch {
    return c.json({ error: 'Invalid JSON payload' }, 400);
  }

  if (!body || typeof body !== 'object') {
    return c.json({ error: 'Expected JSON object' }, 400);
  }

  const record = body as Record<string, unknown>;
  const role = record.role;
  const text = typeof record.text === 'string' ? record.text.trim() : '';
  const rawGlosses = typeof record.rawGlosses === 'string' ? record.rawGlosses.trim().slice(0, 500) : null;
  const pack = typeof record.pack === 'string' ? record.pack.trim().slice(0, 16) : null;

  if ((role !== 'signer' && role !== 'listener') || !text || text.length > 2000) {
    return c.json({ error: 'Provide role ("signer"|"listener") and non-empty text (<= 2000 chars)' }, 400);
  }

  const now = Date.now();
  const id = typeof record.id === 'string' && record.id.length <= 64 ? record.id : `t_${crypto.randomUUID()}`;

  try {
    await c.env.DB.prepare(
      `INSERT OR IGNORE INTO sessions (id, title, active_pack, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?)`
    )
      .bind(sessionId, 'Main Conversation Desk', pack ?? 'BOTH', now, now)
      .run();

    await c.env.DB.prepare(
      `INSERT OR REPLACE INTO conversation_turns (id, session_id, role, raw_glosses, text, pack, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?)`
    )
      .bind(id, sessionId, role, rawGlosses, text, pack, now)
      .run();

    await c.env.DB.prepare('UPDATE sessions SET updated_at = ? WHERE id = ?')
      .bind(now, sessionId)
      .run();

    logEvent('turn_saved', { sessionId, role, id });
    return c.json({ ok: true, id, timestamp: now }, 201);
  } catch (err) {
    console.error(JSON.stringify({ ts: new Date().toISOString(), event: 'save_turn_error', error: String(err) }));
    return c.json({ error: 'Failed to save turn' }, 500);
  }
});

app.delete('/api/sessions/:sessionId/turns', async (c) => {
  const sessionId = c.req.param('sessionId').trim();
  if (!sessionId || sessionId.length > 64) {
    return c.json({ error: 'Invalid session ID' }, 400);
  }

  try {
    await c.env.DB.prepare('DELETE FROM conversation_turns WHERE session_id = ?')
      .bind(sessionId)
      .run();
    logEvent('turns_cleared', { sessionId });
    return c.json({ ok: true });
  } catch (err) {
    console.error(JSON.stringify({ ts: new Date().toISOString(), event: 'clear_turns_error', error: String(err) }));
    return c.json({ error: 'Failed to clear turns' }, 500);
  }
});

app.get('/api/signpacks', async (c) => {
  try {
    const rows = await c.env.DB.prepare(
      `SELECT id, share_code AS shareCode, label, spoken_phrase AS spokenPhrase, sample_count AS sampleCount, created_at AS createdAt
       FROM custom_sign_packs
       ORDER BY updated_at DESC
       LIMIT 40`
    ).all();

    return c.json({ packs: rows.results });
  } catch (err) {
    console.error(JSON.stringify({ ts: new Date().toISOString(), event: 'list_packs_error', error: String(err) }));
    return c.json({ error: 'Failed to list cloud packs' }, 500);
  }
});

app.post('/api/signpacks', async (c) => {
  const rawBody = await c.req.text();
  if (rawBody.length > 350_000) {
    return c.json({ error: 'Custom sign payload too large (max 350 KB)' }, 413);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawBody);
  } catch {
    return c.json({ error: 'Invalid JSON payload' }, 400);
  }

  if (!parsed || typeof parsed !== 'object') {
    return c.json({ error: 'Expected JSON object' }, 400);
  }

  const tpl = parsed as Record<string, unknown>;
  const label = typeof tpl.label === 'string' ? tpl.label.trim() : '';
  const spokenPhrase = typeof tpl.spokenPhrase === 'string' ? tpl.spokenPhrase.trim() : label;
  const meanSequence = Array.isArray(tpl.meanSequence) ? tpl.meanSequence : null;
  const samples = Array.isArray(tpl.samples) ? tpl.samples : [];

  if (!label || label.length > 80 || !meanSequence || meanSequence.length === 0) {
    return c.json({ error: 'Invalid custom sign template fields' }, 400);
  }

  const now = Date.now();
  const shareCode = generateShareCode(6);
  const id = `sp_${crypto.randomUUID()}`;

  try {
    await c.env.DB.prepare(
      `INSERT INTO custom_sign_packs (id, share_code, label, spoken_phrase, payload_json, sample_count, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
    )
      .bind(id, shareCode, label, spokenPhrase || label, rawBody, Math.max(samples.length, 1), now, now)
      .run();

    logEvent('signpack_shared', { id, shareCode, label });
    return c.json({ ok: true, id, shareCode }, 201);
  } catch (err) {
    console.error(JSON.stringify({ ts: new Date().toISOString(), event: 'save_pack_error', error: String(err) }));
    return c.json({ error: 'Failed to save custom sign pack' }, 500);
  }
});

app.get('/api/signpacks/:code', async (c) => {
  const code = c.req.param('code').trim().toUpperCase();
  if (!/^[A-Z0-9]{4,12}$/.test(code)) {
    return c.json({ error: 'Invalid share code format' }, 400);
  }

  try {
    const row = await c.env.DB.prepare(
      'SELECT payload_json AS payloadJson, share_code AS shareCode FROM custom_sign_packs WHERE share_code = ?'
    )
      .bind(code)
      .first<{ payloadJson: string; shareCode: string }>();

    if (!row) {
      return c.json({ error: 'Share code not found' }, 404);
    }

    return c.json({
      shareCode: row.shareCode,
      sign: JSON.parse(row.payloadJson) as unknown,
    });
  } catch (err) {
    console.error(JSON.stringify({ ts: new Date().toISOString(), event: 'get_pack_error', error: String(err) }));
    return c.json({ error: 'Failed to fetch shared sign pack' }, 500);
  }
});

export default app;

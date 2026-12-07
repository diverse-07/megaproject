CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  active_pack TEXT NOT NULL DEFAULT 'BOTH',
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_turns (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('signer', 'listener')),
  raw_glosses TEXT,
  text TEXT NOT NULL,
  pack TEXT,
  created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turns_session ON conversation_turns(session_id, created_at);

CREATE TABLE IF NOT EXISTS custom_sign_packs (
  id TEXT PRIMARY KEY,
  share_code TEXT UNIQUE NOT NULL,
  label TEXT NOT NULL,
  spoken_phrase TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  sample_count INTEGER NOT NULL DEFAULT 1,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);

INSERT OR IGNORE INTO sessions (id, title, active_pack, created_at, updated_at)
VALUES ('default-studio', 'Main Conversation Desk', 'BOTH', 1733580000000, 1733580000000);

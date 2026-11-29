import { useMemo, useState } from 'react';
import { BookOpen, Search } from 'lucide-react';
import type { CustomSignTemplate } from '../types/sign';

interface SignGuideProps {
  islWords: string[];
  aslWords: string[];
  customSigns: CustomSignTemplate[];
}

export function SignGuide({ islWords, aslWords, customSigns }: SignGuideProps) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<'ALL' | 'ISL' | 'ASL' | 'CUSTOM'>('ALL');

  const entries = useMemo(() => {
    const items: Array<{ word: string; language: 'ISL' | 'ASL' | 'CUSTOM'; note?: string }> = [];
    for (const c of customSigns) {
      items.push({ word: c.label, language: 'CUSTOM', note: c.spokenPhrase });
    }
    for (const w of islWords) {
      items.push({ word: w, language: 'ISL' });
    }
    for (const w of aslWords) {
      items.push({ word: w, language: 'ASL' });
    }

    const q = query.trim().toLowerCase();
    return items.filter((item) => {
      if (filter !== 'ALL' && item.language !== filter) return false;
      if (!q) return true;
      return (
        item.word.toLowerCase().includes(q) ||
        (item.note?.toLowerCase().includes(q) ?? false)
      );
    });
  }, [islWords, aslWords, customSigns, query, filter]);

  return (
    <section className="sb-card" aria-label="Built-in Sign Vocabulary Guide">
      <div className="sb-card-header">
        <div className="sb-card-title">
          <BookOpen size={17} color="#38bdf8" />
          <span>Sign Guide ({entries.length} Supported Signs)</span>
        </div>

        <div className="sb-pack-switch" role="group" aria-label="Filter vocabulary">
          {(['ALL', 'ISL', 'ASL', 'CUSTOM'] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              className={`sb-pack-btn ${filter === tab ? 'is-active' : ''}`}
              onClick={() => setFilter(tab)}
            >
              {tab}
            </button>
          ))}
        </div>
      </div>

      <div className="sb-input-row" style={{ marginBottom: '14px', marginTop: 0 }}>
        <div style={{ position: 'relative', flex: 1, display: 'flex', alignItems: 'center' }}>
          <Search
            size={15}
            color="#94a3b8"
            style={{ position: 'absolute', left: '12px', pointerEvents: 'none' }}
          />
          <input
            type="search"
            className="sb-input"
            style={{ width: '100%', paddingLeft: '36px' }}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search any word or letter across ISL, ASL, and Custom Signs..."
            aria-label="Search supported signs"
          />
        </div>
      </div>

      {entries.length === 0 ? (
        <div style={{ color: 'var(--text-muted)', fontSize: '0.9rem', padding: '16px 0' }}>
          No matching signs found. Teach new ones anytime in the Custom Signs tab.
        </div>
      ) : (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(170px, 1fr))',
            gap: '8px',
            maxHeight: '62vh',
            overflowY: 'auto',
          }}
        >
          {entries.slice(0, 400).map((item, idx) => (
            <div
              key={`${item.language}_${item.word}_${idx}`}
              style={{
                padding: '9px 11px',
                borderRadius: '10px',
                background: 'var(--bg-canvas)',
                border: '1px solid var(--border-subtle)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '8px',
              }}
            >
              <span style={{ fontWeight: 600, fontSize: '0.88rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {item.word}
              </span>
              <span
                className={`sb-token-lang ${
                  item.language === 'ASL'
                    ? 'is-asl'
                    : item.language === 'CUSTOM'
                      ? 'is-custom'
                      : ''
                }`}
              >
                {item.language}
              </span>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

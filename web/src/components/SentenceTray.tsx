import { Delete, Eraser, Sparkles, Volume2, X } from 'lucide-react';
import type { SentenceToken } from '../types/sign';

export interface SampleClipMeta {
  id: string;
  label: string;
  language: 'ISL' | 'ASL';
  description: string;
}

interface SentenceTrayProps {
  tokens: SentenceToken[];
  onRemoveToken: (id: string) => void;
  onUndoLast: () => void;
  onClearAll: () => void;
  onSpeakAndCommit: () => void;
  onQuickPhrase: (phrase: string) => void;
  sampleClips: SampleClipMeta[];
  activeSampleId: string | null;
  onPlaySampleClip: (sampleId: string) => void;
}

const QUICK_PHRASES = [
  'Please help me.',
  'Thank you.',
  'I need water.',
  'Yes.',
  'No.',
  'Please speak slowly.',
];

export function SentenceTray({
  tokens,
  onRemoveToken,
  onUndoLast,
  onClearAll,
  onSpeakAndCommit,
  onQuickPhrase,
  sampleClips,
  activeSampleId,
  onPlaySampleClip,
}: SentenceTrayProps) {
  return (
    <section className="sb-card" aria-label="Sentence Builder">
      <div className="sb-card-header">
        <div className="sb-card-title">
          <Sparkles size={16} color="#38bdf8" />
          <span>Your Sentence</span>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <button
            type="button"
            className="sb-btn-secondary"
            onClick={onUndoLast}
            disabled={tokens.length === 0}
            title="Remove last word (Backspace)"
          >
            <Delete size={14} />
            Undo
          </button>
          <button
            type="button"
            className="sb-btn-secondary"
            onClick={onClearAll}
            disabled={tokens.length === 0}
            title="Clear tray (C)"
          >
            <Eraser size={14} />
            Clear
          </button>
          <button
            type="button"
            className="sb-btn-primary"
            onClick={onSpeakAndCommit}
            disabled={tokens.length === 0}
            title="Speak aloud and save turn (Space)"
          >
            <Volume2 size={15} />
            Speak Sentence
          </button>
        </div>
      </div>

      <div className="sb-tray-tokens" aria-live="polite">
        {tokens.length === 0 ? (
          <span style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
            Sign words naturally in front of your camera — or click a quick phrase below.
          </span>
        ) : (
          tokens.map((tok) => (
            <button
              key={tok.id}
              type="button"
              className="sb-token-chip"
              onClick={() => onRemoveToken(tok.id)}
              title={`Click to remove "${tok.displayWord}" (${Math.round(tok.confidence * 100)}% confidence)`}
            >
              <span
                className={`sb-token-lang ${
                  tok.language === 'ASL'
                    ? 'is-asl'
                    : tok.language === 'CUSTOM'
                      ? 'is-custom'
                      : ''
                }`}
              >
                {tok.language}
              </span>
              <span>{tok.displayWord}</span>
              <X size={13} color="#94a3b8" />
            </button>
          ))
        )}
      </div>

      <div className="sb-quick-row" aria-label="Quick Everyday Phrases">
        {QUICK_PHRASES.map((phrase) => (
          <button
            key={phrase}
            type="button"
            className="sb-quick-pill"
            onClick={() => onQuickPhrase(phrase)}
          >
            {phrase}
          </button>
        ))}
      </div>

      {sampleClips.length > 0 && (
        <div
          style={{
            marginTop: '12px',
            paddingTop: '10px',
            borderTop: '1px solid var(--border-subtle)',
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            flexWrap: 'wrap',
          }}
        >
          <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 600 }}>
            Test Real Dataset Clips (No Camera Needed):
          </span>
          {sampleClips.map((clip) => (
            <button
              key={clip.id}
              type="button"
              className="sb-quick-pill"
              style={
                activeSampleId === clip.id
                  ? { borderColor: 'var(--accent-isl)', color: '#6ee7b7' }
                  : undefined
              }
              onClick={() => onPlaySampleClip(clip.id)}
              title={clip.description}
            >
              ▶ {clip.label} ({clip.language})
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

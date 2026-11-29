import { useState } from 'react';
import { Copy, Maximize2, Mic, MicOff, Send, Trash2, Volume2 } from 'lucide-react';
import type { ConversationEntry, SentenceToken } from '../types/sign';

interface ListenerPanelProps {
  naturalSentence: string;
  tokens: SentenceToken[];
  onReplaySpeech: () => void;
  onOpenFlipScreen: () => void;
  isListening: boolean;
  micSupported: boolean;
  micError: string | null;
  interimCaption: string;
  onToggleListening: () => void;
  onSubmitListenerText: (text: string) => void;
  history: ConversationEntry[];
  onClearHistory: () => void;
}

export function ListenerPanel({
  naturalSentence,
  tokens,
  onReplaySpeech,
  onOpenFlipScreen,
  isListening,
  micSupported,
  micError,
  interimCaption,
  onToggleListening,
  onSubmitListenerText,
  history,
  onClearHistory,
}: ListenerPanelProps) {
  const [typedReply, setTypedReply] = useState('');
  const [copied, setCopied] = useState(false);

  const lastListenerTurn = [...history].reverse().find((h) => h.role === 'listener');

  const handleSendTyped = (e: React.FormEvent) => {
    e.preventDefault();
    const clean = typedReply.trim();
    if (!clean) return;
    onSubmitListenerText(clean);
    setTypedReply('');
  };

  const handleCopyTranscript = async () => {
    const formatted = history
      .map((item) => `[${item.role === 'signer' ? 'You (Signed)' : 'Listener'}] ${item.text}`)
      .join('\n');
    try {
      await navigator.clipboard.writeText(formatted);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failures
    }
  };

  return (
    <div className="sb-stack">
      {/* Spoken English Readout */}
      <section className="sb-card" aria-label="Spoken Output for Listener">
        <div className="sb-card-header">
          <div className="sb-card-title">
            <Volume2 size={16} color="#10b981" />
            <span>Spoken Output</span>
          </div>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="sb-btn-secondary"
              onClick={onReplaySpeech}
              disabled={!naturalSentence}
            >
              <Volume2 size={14} />
              Speak Again
            </button>
            <button
              type="button"
              className="sb-btn-secondary"
              onClick={onOpenFlipScreen}
              title="Large full-screen display for a person facing you (F)"
            >
              <Maximize2 size={14} />
              Flip Screen
            </button>
          </div>
        </div>

        <div className="sb-readout-box" aria-live="polite">
          {naturalSentence ? (
            <>
              <div className="sb-readout-text">{naturalSentence}</div>
              {tokens.length > 0 && (
                <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                  Signed glosses: {tokens.map((t) => t.displayWord.toUpperCase()).join(' · ')}
                </div>
              )}
            </>
          ) : (
            <div style={{ color: 'var(--text-muted)', fontSize: '0.95rem' }}>
              Your spoken English sentence will appear here in large text for everyone around you.
            </div>
          )}
        </div>
      </section>

      {/* Two-Way Live Captions (Other Person Speaking) */}
      <section className="sb-card" aria-label="Other Person Speech Captions">
        <div className="sb-card-header">
          <div className="sb-card-title">
            <Mic size={16} color="#38bdf8" />
            <span>Listener Captions (Two-Way)</span>
          </div>
          <button
            type="button"
            className={isListening ? 'sb-btn-danger' : 'sb-btn-secondary'}
            onClick={onToggleListening}
            disabled={!micSupported}
            title="Start or stop listening to the other person (M)"
          >
            {isListening ? <MicOff size={15} /> : <Mic size={15} />}
            <span>{isListening ? 'Stop Mic (M)' : 'Listen to Reply (M)'}</span>
          </button>
        </div>

        <div className="sb-caption-box" aria-live="polite">
          {interimCaption ? (
            <span style={{ color: '#7dd3fc', fontStyle: 'italic' }}>{interimCaption}</span>
          ) : lastListenerTurn ? (
            <span>{lastListenerTurn.text}</span>
          ) : (
            <span style={{ color: 'var(--text-muted)', fontSize: '0.92rem' }}>
              {micSupported
                ? 'Press "Listen to Reply" so the other person can talk into your laptop microphone — or they can type below.'
                : 'Live microphone speech-to-text requires Chrome or Edge. Type replies directly below.'}
            </span>
          )}
        </div>

        {micError && (
          <div style={{ marginTop: '8px', fontSize: '0.8rem', color: 'var(--accent-warn)' }}>
            {micError}
          </div>
        )}

        <form className="sb-input-row" onSubmit={handleSendTyped}>
          <input
            type="text"
            className="sb-input"
            value={typedReply}
            onChange={(e) => setTypedReply(e.target.value)}
            placeholder="Other person can also type a reply here..."
            aria-label="Typed listener reply"
          />
          <button type="submit" className="sb-btn-secondary" disabled={!typedReply.trim()}>
            <Send size={14} />
            Show
          </button>
        </form>
      </section>

      {/* Conversation History */}
      <section className="sb-card" aria-label="Conversation Log">
        <div className="sb-card-header">
          <div className="sb-card-title">
            <span>Conversation Transcript</span>
          </div>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button
              type="button"
              className="sb-btn-secondary"
              onClick={handleCopyTranscript}
              disabled={history.length === 0}
            >
              <Copy size={13} />
              {copied ? 'Copied' : 'Copy'}
            </button>
            <button
              type="button"
              className="sb-btn-secondary"
              onClick={onClearHistory}
              disabled={history.length === 0}
            >
              <Trash2 size={13} />
              Clear
            </button>
          </div>
        </div>

        <div className="sb-history-list">
          {history.length === 0 ? (
            <div style={{ color: 'var(--text-muted)', fontSize: '0.84rem', padding: '8px 0' }}>
              No messages yet. Start signing or listening to build your transcript.
            </div>
          ) : (
            history.map((item) => (
              <div
                key={item.id}
                className={`sb-history-item ${item.role === 'signer' ? 'is-signer' : 'is-listener'}`}
              >
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    fontSize: '0.73rem',
                    color: 'var(--text-muted)',
                    marginBottom: '4px',
                  }}
                >
                  <span style={{ fontWeight: 700, color: item.role === 'signer' ? '#6ee7b7' : '#7dd3fc' }}>
                    {item.role === 'signer' ? 'You (Signed)' : 'Listener (Spoken)'}
                  </span>
                  <span>{new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span>
                </div>
                <div style={{ fontSize: '0.94rem', color: 'var(--text-primary)' }}>{item.text}</div>
              </div>
            ))
          )}
        </div>
      </section>
    </div>
  );
}

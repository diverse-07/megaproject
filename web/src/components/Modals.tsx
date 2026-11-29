import { RotateCw, Volume2, X } from 'lucide-react';
import type { AppSettings } from '../types/sign';
import type { VoiceOption } from '../engine/speechEngine';

interface ListenerFlipModalProps {
  open: boolean;
  sentence: string;
  flipped: boolean;
  onToggleFlip: () => void;
  onSpeak: () => void;
  onClose: () => void;
}

export function ListenerFlipModal({
  open,
  sentence,
  flipped,
  onToggleFlip,
  onSpeak,
  onClose,
}: ListenerFlipModalProps) {
  if (!open) return null;
  return (
    <div className="sb-modal-backdrop" role="dialog" aria-modal="true" aria-label="Listener Display Screen">
      <div className={`sb-flip-stage ${flipped ? 'is-flipped' : ''}`}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '10px' }}>
          <button type="button" className="sb-btn-secondary" onClick={onToggleFlip}>
            <RotateCw size={15} />
            {flipped ? 'Unflip Screen' : 'Flip 180° for Person Opposite'}
          </button>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button type="button" className="sb-btn-primary" onClick={onSpeak} disabled={!sentence}>
              <Volume2 size={15} />
              Speak Aloud
            </button>
            <button type="button" className="sb-btn-secondary" onClick={onClose} aria-label="Close display">
              <X size={16} />
              Close
            </button>
          </div>
        </div>

        <div className="sb-flip-sentence">
          {sentence || 'Ready — sign a word or sentence to show it clearly here.'}
        </div>

        <div style={{ textAlign: 'center', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
          SignBridge Listener Display · Press Esc to exit
        </div>
      </div>
    </div>
  );
}

interface SettingsModalProps {
  open: boolean;
  settings: AppSettings;
  voices: VoiceOption[];
  onChange: (next: AppSettings) => void;
  onClose: () => void;
}

export function SettingsModal({ open, settings, voices, onChange, onClose }: SettingsModalProps) {
  if (!open) return null;

  return (
    <div className="sb-modal-backdrop" role="dialog" aria-modal="true" aria-label="SignBridge Settings">
      <div className="sb-modal-card">
        <div className="sb-card-header">
          <div className="sb-card-title" style={{ fontSize: '1.1rem' }}>
            Settings &amp; Preferences
          </div>
          <button type="button" className="sb-btn-secondary" onClick={onClose} aria-label="Close Settings">
            <X size={15} />
          </button>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', marginTop: '8px' }}>
          <label style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.9rem' }}>
            <span>Auto-speak completed sentences</span>
            <input
              type="checkbox"
              checked={settings.speechEnabled}
              onChange={(e) => onChange({ ...settings, speechEnabled: e.target.checked })}
            />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '5px', fontSize: '0.85rem' }}>
            <span>English Voice ({voices.length} available on this device)</span>
            <select
              className="sb-input"
              value={settings.voiceURI}
              onChange={(e) => onChange({ ...settings, voiceURI: e.target.value })}
            >
              <option value="">System Default English Voice</option>
              {voices.map((v) => (
                <option key={v.voiceURI} value={v.voiceURI}>
                  {v.name} ({v.lang})
                </option>
              ))}
            </select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '5px', fontSize: '0.85rem' }}>
            <span>Speaking Speed: {settings.speechRate.toFixed(2)}x</span>
            <input
              type="range"
              min={0.75}
              max={1.3}
              step={0.05}
              value={settings.speechRate}
              onChange={(e) => onChange({ ...settings, speechRate: Number(e.target.value) })}
            />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '5px', fontSize: '0.85rem' }}>
            <span>Listener Speech Caption Language</span>
            <select
              className="sb-input"
              value={settings.speechLang}
              onChange={(e) => onChange({ ...settings, speechLang: e.target.value })}
            >
              <option value="en-IN">English (India · en-IN)</option>
              <option value="en-US">English (US · en-US)</option>
              <option value="en-GB">English (UK · en-GB)</option>
            </select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '5px', fontSize: '0.85rem' }}>
            <span>Confidence Strictness: {Math.round(settings.confidenceThreshold * 100)}%</span>
            <input
              type="range"
              min={0.4}
              max={0.85}
              step={0.02}
              value={settings.confidenceThreshold}
              onChange={(e) => onChange({ ...settings, confidenceThreshold: Number(e.target.value) })}
            />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '5px', fontSize: '0.85rem' }}>
            <span>Hold Frames Before Accepting Sign: {settings.stabilityFrames} frames</span>
            <input
              type="range"
              min={2}
              max={6}
              step={1}
              value={settings.stabilityFrames}
              onChange={(e) => onChange({ ...settings, stabilityFrames: Number(e.target.value) })}
            />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '5px', fontSize: '0.85rem' }}>
            <span>Optional Gemini API Key (for online AI sentence polish)</span>
            <input
              type="password"
              className="sb-input"
              value={settings.geminiApiKey}
              onChange={(e) => onChange({ ...settings, geminiApiKey: e.target.value })}
              placeholder="Leave blank to keep 100% offline local grammar"
            />
          </label>
        </div>

        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '18px' }}>
          <button type="button" className="sb-btn-primary" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
}

export function ShortcutsModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  if (!open) return null;
  const rows = [
    ['Space', 'Speak full sentence & save to transcript'],
    ['M', 'Start / stop listening to the other person'],
    ['Backspace', 'Remove the last signed word'],
    ['C', 'Clear current sentence tray'],
    ['F', 'Open giant Listener Display screen'],
    ['Esc', 'Close modals'],
  ];

  return (
    <div className="sb-modal-backdrop" role="dialog" aria-modal="true" aria-label="Keyboard Shortcuts">
      <div className="sb-modal-card">
        <div className="sb-card-header">
          <div className="sb-card-title" style={{ fontSize: '1.1rem' }}>
            Keyboard Shortcuts
          </div>
          <button type="button" className="sb-btn-secondary" onClick={onClose} aria-label="Close Shortcuts">
            <X size={15} />
          </button>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', marginTop: '10px' }}>
          {rows.map(([keyName, desc]) => (
            <div
              key={keyName}
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                padding: '9px 12px',
                borderRadius: '10px',
                background: 'var(--bg-canvas)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <span style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>{desc}</span>
              <kbd
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.8rem',
                  padding: '3px 9px',
                  borderRadius: '6px',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-strong)',
                }}
              >
                {keyName}
              </kbd>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

import { useRef, useState } from 'react';
import { AlertTriangle, Camera, Download, PlusCircle, Trash2, Upload, Volume2 } from 'lucide-react';
import type { CustomSignTemplate } from '../types/sign';
import {
  buildCustomSignTemplate,
  findSimilarCustomSign,
  parseSignPack,
  serializeSignPack,
} from '../engine/dtwMatcher';
import { speakText } from '../engine/speechEngine';
import { fetchCustomSignByCode, shareCustomSignToCloud } from '../engine/cloudSync';
import { Button } from './ui/Primitives';

interface CustomSignStudioProps {
  customSigns: CustomSignTemplate[];
  cameraActive: boolean;
  onStartCamera: () => Promise<void>;
  recordSingleTake: (onProgress: (pct: number) => void) => Promise<number[][]>;
  onSaveSign: (tpl: CustomSignTemplate) => void;
  onDeleteSign: (id: string) => void;
  onImportSigns: (imported: CustomSignTemplate[]) => void;
}

export function CustomSignStudio({
  customSigns,
  cameraActive,
  onStartCamera,
  recordSingleTake,
  onSaveSign,
  onDeleteSign,
  onImportSigns,
}: CustomSignStudioProps) {
  const [label, setLabel] = useState('');
  const [spokenPhrase, setSpokenPhrase] = useState('');
  const [phase, setPhase] = useState<'idle' | 'countdown' | 'recording' | 'done'>('idle');
  const [countdownNum, setCountdownNum] = useState(3);
  const [takeIndex, setTakeIndex] = useState(0);
  const [takeProgress, setTakeProgress] = useState(0);
  const [takes, setTakes] = useState<number[][][]>([]);
  const [conflictWarning, setConflictWarning] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const runGuidedRecording = async () => {
    const cleanLabel = label.trim();
    if (!cleanLabel) {
      setStatusMsg('Please type a short Sign Name first (e.g., "Chai" or "Mom").');
      return;
    }

    setConflictWarning(null);
    setStatusMsg(null);
    if (!cameraActive) {
      await onStartCamera();
    }

    const collected: number[][][] = [];
    setTakes([]);

    for (let t = 1; t <= 3; t += 1) {
      setTakeIndex(t);
      setPhase('countdown');
      for (let c = 3; c >= 1; c -= 1) {
        setCountdownNum(c);
        await new Promise((r) => setTimeout(r, 650));
      }

      setPhase('recording');
      setTakeProgress(0);
      const seq = await recordSingleTake((pct) => setTakeProgress(pct));
      collected.push(seq);
      setTakes([...collected]);
    }

    const similar = findSimilarCustomSign(collected, customSigns);
    if (similar) {
      setConflictWarning(
        `Heads up: This movement looks fairly close to "${similar.conflict.label}". You can still save it or re-record a slightly more distinct gesture.`
      );
    }

    const tpl = buildCustomSignTemplate(cleanLabel, spokenPhrase.trim() || cleanLabel, collected);
    onSaveSign(tpl);
    setPhase('done');
    setStatusMsg(`Saved "${tpl.label}"! Try doing your sign on the Conversation Desk.`);
    setLabel('');
    setSpokenPhrase('');
  };

  const [cloudCode, setCloudCode] = useState('');
  const [cloudBusy, setCloudBusy] = useState(false);
  const [cloudNotice, setCloudNotice] = useState<string | null>(null);

  const handleShareSign = async (tpl: CustomSignTemplate) => {
    setCloudBusy(true);
    setCloudNotice(`Uploading "${tpl.label}" to Cloudflare D1...`);
    const res = await shareCustomSignToCloud(tpl);
    setCloudBusy(false);
    if (res?.shareCode) {
      try {
        await navigator.clipboard?.writeText(res.shareCode);
      } catch {
        // Clipboard permission is optional.
      }
      setCloudNotice(`Shared "${tpl.label}" on Cloudflare D1 — Code: ${res.shareCode} (copied if permitted)`);
    } else {
      setCloudNotice('Cloud share unavailable right now — you can still use Export Pack.');
    }
  };

  const handleImportByCode = async () => {
    const clean = cloudCode.trim().toUpperCase();
    if (!clean) {
      setCloudNotice('Enter a 6-character D1 share code first.');
      return;
    }
    setCloudBusy(true);
    setCloudNotice(`Fetching pack ${clean} from Cloudflare D1...`);
    const imported = await fetchCustomSignByCode(clean);
    setCloudBusy(false);
    if (imported) {
      onSaveSign(imported);
      setCloudCode('');
      setCloudNotice(`Imported "${imported.label}" from Cloudflare D1 code ${clean}.`);
    } else {
      setCloudNotice(`No shared sign found for code "${clean}".`);
    }
  };

  const handleExport = () => {
    const json = serializeSignPack(customSigns);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `signbridge-pack-${new Date().toISOString().slice(0, 10)}.signpack.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const txt = await file.text();
      const imported = parseSignPack(txt);
      onImportSigns(imported);
      setStatusMsg(`Imported ${imported.length} custom sign(s).`);
    } catch {
      setStatusMsg('Could not read that file. Please select a valid .signpack.json export.');
    } finally {
      e.target.value = '';
    }
  };

  const handleLoadStarterPack = async () => {
    try {
      const res = await fetch('/samples/starter_isl.signpack.json');
      if (!res.ok) throw new Error('Failed to fetch starter pack');
      const txt = await res.text();
      const imported = parseSignPack(txt);
      onImportSigns(imported);
      setStatusMsg(`Loaded ${imported.length} real ISL starter signs (water, food, please, thank you, yes, etc.).`);
    } catch {
      setStatusMsg('Starter pack file could not be loaded right now.');
    }
  };

  return (
    <div className="sb-desk-grid">
      <section className="sb-card" aria-label="Teach a New Custom Sign">
        <div className="sb-card-header">
          <div className="sb-card-title">
            <PlusCircle size={17} color="#a78bfa" />
            <span>Teach a 5-Second Custom Sign</span>
          </div>
          {!cameraActive && (
            <button type="button" className="sb-btn-secondary" onClick={() => void onStartCamera()}>
              <Camera size={14} />
              Start Camera
            </button>
          )}
        </div>

        <p style={{ marginTop: 0, fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
          Create your own signs for names, places, food, medicines, or home phrases. SignBridge learns your gesture locally in 3 quick takes — no cloud training needed.
        </p>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginTop: '14px' }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: '5px', fontSize: '0.82rem', fontWeight: 600 }}>
            <span>1. Short Sign Name</span>
            <input
              type="text"
              className="sb-input"
              value={label}
              onChange={(e) => setLabel(e.target.value)}
              placeholder='e.g. "Chai", "Asthma Inhaler", "Mom"'
            />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '5px', fontSize: '0.82rem', fontWeight: 600 }}>
            <span>2. What SignBridge should say aloud (optional)</span>
            <input
              type="text"
              className="sb-input"
              value={spokenPhrase}
              onChange={(e) => setSpokenPhrase(e.target.value)}
              placeholder='e.g. "Could you please bring my inhaler?"'
            />
          </label>

          <button
            type="button"
            className="sb-btn-primary"
            style={{ justifyContent: 'center', padding: '12px' }}
            disabled={phase === 'countdown' || phase === 'recording'}
            onClick={() => void runGuidedRecording()}
          >
            <Camera size={16} />
            {phase === 'countdown'
              ? `Take ${takeIndex}/3 starts in ${countdownNum}...`
              : phase === 'recording'
                ? `Recording Take ${takeIndex}/3 (${takeProgress}%) — Perform Sign Now`
                : '3. Record 3 Quick Takes & Save'}
          </button>

          {takes.length > 0 && (
            <div style={{ display: 'flex', gap: '8px' }}>
              {[1, 2, 3].map((n) => (
                <div
                  key={n}
                  style={{
                    flex: 1,
                    padding: '8px',
                    borderRadius: '8px',
                    textAlign: 'center',
                    fontSize: '0.78rem',
                    fontWeight: 600,
                    background: takes.length >= n ? 'var(--accent-isl-soft)' : 'var(--bg-canvas)',
                    color: takes.length >= n ? '#6ee7b7' : 'var(--text-muted)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  Take {n} {takes.length >= n ? 'Captured' : 'Pending'}
                </div>
              ))}
            </div>
          )}

          {conflictWarning && (
            <div
              style={{
                display: 'flex',
                gap: '8px',
                padding: '10px 12px',
                borderRadius: '10px',
                background: 'rgba(245, 158, 11, 0.14)',
                border: '1px solid rgba(245, 158, 11, 0.45)',
                color: '#fde68a',
                fontSize: '0.84rem',
              }}
            >
              <AlertTriangle size={18} style={{ flexShrink: 0 }} />
              <span>{conflictWarning}</span>
            </div>
          )}

          {statusMsg && (
            <div
              style={{
                padding: '10px 12px',
                borderRadius: '10px',
                background: 'var(--accent-custom-soft)',
                color: '#ede9fe',
                fontSize: '0.85rem',
              }}
            >
              {statusMsg}
            </div>
          )}
        </div>
      </section>

      <section className="sb-card" aria-label="Saved Custom Signs">
        <div className="sb-card-header">
          <div className="sb-card-title">
            <span>Your Custom Sign Library ({customSigns.length})</span>
          </div>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,.signpack.json"
              style={{ display: 'none' }}
              onChange={(e) => void handleImportFile(e)}
            />
            <Button variant="secondary" size="sm" onClick={() => fileInputRef.current?.click()}>
              <Upload size={14} />
              Import Pack
            </Button>
            <Button
              variant="secondary"
              size="sm"
              disabled={customSigns.length === 0}
              onClick={handleExport}
            >
              <Download size={14} />
              Export Pack
            </Button>
          </div>
        </div>

        <div className="sb-input-row" style={{ marginTop: 0, marginBottom: '12px' }}>
          <input
            type="text"
            className="sb-input"
            value={cloudCode}
            maxLength={12}
            onChange={(e) => setCloudCode(e.target.value.toUpperCase())}
            placeholder="Paste D1 share code (e.g. A7K9P2)..."
            aria-label="Cloudflare D1 share code"
          />
          <Button
            variant="primary"
            size="sm"
            disabled={cloudBusy}
            onClick={() => void handleImportByCode()}
          >
            Fetch Code
          </Button>
        </div>

        {cloudNotice && (
          <div
            style={{
              marginBottom: '12px',
              padding: '9px 12px',
              borderRadius: '10px',
              background: 'var(--accent-asl-soft)',
              border: '1px solid rgba(56, 189, 248, 0.3)',
              color: 'var(--text-primary)',
              fontSize: '0.82rem',
            }}
          >
            {cloudNotice}
          </div>
        )}

        {customSigns.length === 0 ? (
          <div style={{ color: 'var(--text-muted)', fontSize: '0.88rem', padding: '16px 0', display: 'flex', flexDirection: 'column', gap: '12px', alignItems: 'flex-start' }}>
            <span>No custom signs saved yet. Record your first personal sign on the left — or load our real ISL everyday starter pack below.</span>
            <button type="button" className="sb-btn-secondary" onClick={() => void handleLoadStarterPack()}>
              <PlusCircle size={14} />
              Load 16 Real ISL Starter Signs (Water, Food, Please...)
            </button>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            {customSigns.map((tpl) => (
              <div
                key={tpl.id}
                style={{
                  padding: '12px',
                  borderRadius: '12px',
                  background: 'var(--bg-canvas)',
                  border: '1px solid var(--border-subtle)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: '12px',
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.95rem' }}>{tpl.label}</div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                    Speaks: &ldquo;{tpl.spokenPhrase}&rdquo; · {tpl.samples.length} takes
                  </div>
                </div>
                <div style={{ display: 'flex', gap: '6px' }}>
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={cloudBusy}
                    onClick={() => void handleShareSign(tpl)}
                    title="Share sign via Cloudflare D1 code"
                  >
                    Share
                  </Button>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => speakText(tpl.spokenPhrase)}
                    title="Test voice output"
                  >
                    <Volume2 size={14} />
                  </Button>
                  <Button
                    variant="danger"
                    size="sm"
                    onClick={() => onDeleteSign(tpl.id)}
                    title="Delete custom sign"
                  >
                    <Trash2 size={14} />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

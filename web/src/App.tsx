import { useEffect, useState } from 'react';
import { CameraStage } from './components/CameraStage';
import { CustomSignStudio } from './components/CustomSignStudio';
import { HeaderBar, type WorkspaceTab } from './components/HeaderBar';
import { ListenerPanel } from './components/ListenerPanel';
import { ListenerFlipModal, SettingsModal, ShortcutsModal } from './components/Modals';
import { SentenceTray } from './components/SentenceTray';
import { SignGuide } from './components/SignGuide';
import { speakText } from './engine/speechEngine';
import { useSignBridge } from './hooks/useSignBridge';

export default function App() {
  const sb = useSignBridge();
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('desk');
  const [flipModalOpen, setFlipModalOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);

  // Studio keyboard shortcuts (ignored while typing inside input/select/textarea)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inField =
        target?.tagName === 'INPUT' ||
        target?.tagName === 'TEXTAREA' ||
        target?.tagName === 'SELECT';

      if (e.key === 'Escape') {
        setFlipModalOpen(false);
        setSettingsOpen(false);
        setShortcutsOpen(false);
        return;
      }
      if (inField) return;

      if (e.code === 'Space') {
        e.preventDefault();
        void sb.speakAndCommitSentence();
      } else if (e.key.toLowerCase() === 'm') {
        e.preventDefault();
        sb.toggleListening();
      } else if (e.key === 'Backspace') {
        sb.setTokens((prev) => prev.slice(0, -1));
      } else if (e.key.toLowerCase() === 'c') {
        sb.setTokens([]);
      } else if (e.key.toLowerCase() === 'f') {
        setFlipModalOpen((v) => !v);
      } else if (e.key === '?') {
        setShortcutsOpen((v) => !v);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [sb]);

  return (
    <div className="sb-shell">
      <HeaderBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        activePack={sb.settings.activePack}
        onPackChange={(pack) => sb.setSettings((prev) => ({ ...prev, activePack: pack }))}
        customCount={sb.customSigns.length}
        modelStatus={sb.modelStatus}
        cloudStatus={sb.cloudStatus}
        onOpenSettings={() => setSettingsOpen(true)}
        onOpenShortcuts={() => setShortcutsOpen(true)}
      />

      <main className="sb-main">
        {activeTab === 'desk' && (
          <div className="sb-desk-grid">
            <div className="sb-stack">
              <CameraStage
                videoRef={sb.videoRef}
                canvasRef={sb.canvasRef}
                cameraActive={sb.cameraActive}
                cameraError={sb.cameraError}
                sampleModeLabel={sb.activeSampleMeta}
                motionState={sb.motionState}
                showSkeleton={sb.settings.showSkeleton}
                onToggleSkeleton={() =>
                  sb.setSettings((prev) => ({ ...prev, showSkeleton: !prev.showSkeleton }))
                }
                onStartCamera={() => void sb.startCamera()}
                onStopCamera={sb.stopCamera}
                diagnostics={sb.diagnostics}
                liveCandidate={sb.liveCandidate}
                alternatives={sb.alternatives}
              />

              <SentenceTray
                tokens={sb.tokens}
                onRemoveToken={(id) => sb.setTokens((prev) => prev.filter((t) => t.id !== id))}
                onUndoLast={() => sb.setTokens((prev) => prev.slice(0, -1))}
                onClearAll={() => sb.setTokens([])}
                onSpeakAndCommit={() => void sb.speakAndCommitSentence()}
                onQuickPhrase={sb.triggerQuickPhrase}
                sampleClips={sb.sampleClips}
                activeSampleId={sb.activeSampleId}
                onPlaySampleClip={sb.playSampleClip}
              />
            </div>

            <ListenerPanel
              naturalSentence={sb.naturalSentence}
              tokens={sb.tokens}
              onReplaySpeech={() =>
                speakText(sb.naturalSentence, {
                  rate: sb.settings.speechRate,
                  pitch: sb.settings.speechPitch,
                  voiceURI: sb.settings.voiceURI,
                })
              }
              onOpenFlipScreen={() => setFlipModalOpen(true)}
              isListening={sb.isListening}
              micSupported={sb.micSupported}
              micError={sb.micError}
              interimCaption={sb.interimCaption}
              onToggleListening={sb.toggleListening}
              onSubmitListenerText={sb.submitListenerText}
              history={sb.history}
              onClearHistory={sb.clearHistory}
            />
          </div>
        )}

        {activeTab === 'custom' && (
          <CustomSignStudio
            customSigns={sb.customSigns}
            cameraActive={sb.cameraActive}
            onStartCamera={sb.startCamera}
            recordSingleTake={sb.recordSingleTake}
            onSaveSign={(tpl) => sb.setCustomSigns((prev) => [tpl, ...prev])}
            onDeleteSign={(id) => sb.setCustomSigns((prev) => prev.filter((s) => s.id !== id))}
            onImportSigns={(imported) =>
              sb.setCustomSigns((prev) => {
                const map = new Map(prev.map((s) => [s.id, s]));
                for (const s of imported) map.set(s.id, s);
                return Array.from(map.values());
              })
            }
          />
        )}

        {activeTab === 'guide' && (
          <SignGuide
            islWords={sb.vocab.isl}
            aslWords={sb.vocab.asl}
            customSigns={sb.customSigns}
          />
        )}
      </main>

      <ListenerFlipModal
        open={flipModalOpen}
        sentence={
          sb.naturalSentence ||
          [...sb.history].reverse().find((h) => h.role === 'signer')?.text ||
          ''
        }
        flipped={sb.settings.listenerFlip}
        onToggleFlip={() =>
          sb.setSettings((prev) => ({ ...prev, listenerFlip: !prev.listenerFlip }))
        }
        onSpeak={() =>
          speakText(
            sb.naturalSentence ||
              [...sb.history].reverse().find((h) => h.role === 'signer')?.text ||
              '',
            {
              rate: sb.settings.speechRate,
              pitch: sb.settings.speechPitch,
              voiceURI: sb.settings.voiceURI,
            }
          )
        }
        onClose={() => setFlipModalOpen(false)}
      />

      <SettingsModal
        open={settingsOpen}
        settings={sb.settings}
        voices={sb.voices}
        onChange={sb.setSettings}
        onClose={() => setSettingsOpen(false)}
      />

      <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
    </div>
  );
}

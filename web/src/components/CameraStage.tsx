import type { RefObject } from 'react';
import { Camera, CameraOff, Eye, EyeOff, Sun, Video } from 'lucide-react';
import type { MotionState, PredictionCandidate, TrackingDiagnostics } from '../types/sign';

interface CameraStageProps {
  videoRef: RefObject<HTMLVideoElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  cameraActive: boolean;
  cameraError: string | null;
  sampleModeLabel: string | null;
  motionState: MotionState;
  showSkeleton: boolean;
  onToggleSkeleton: () => void;
  onStartCamera: () => void;
  onStopCamera: () => void;
  diagnostics: TrackingDiagnostics;
  liveCandidate: PredictionCandidate | null;
  alternatives: PredictionCandidate[];
}

function framingBadgeText(diag: TrackingDiagnostics): { text: string; warn: boolean } {
  if (diag.lightingScore < 22) return { text: 'Low Light · Brighten Room', warn: true };
  if (diag.framingStatus === 'too_close') return { text: 'Move Back Slightly', warn: true };
  if (diag.framingStatus === 'too_far') return { text: 'Sit Closer to Camera', warn: true };
  if (diag.framingStatus === 'hands_low') return { text: 'Raise Hands into View', warn: true };
  if (diag.framingStatus === 'no_person') return { text: 'Step into Frame', warn: true };
  return { text: `Good Framing · ${diag.lightingScore}% Light`, warn: false };
}

export function CameraStage({
  videoRef,
  canvasRef,
  cameraActive,
  cameraError,
  sampleModeLabel,
  motionState,
  showSkeleton,
  onToggleSkeleton,
  onStartCamera,
  onStopCamera,
  diagnostics,
  liveCandidate,
  alternatives,
}: CameraStageProps) {
  const framing = framingBadgeText(diagnostics);
  const showStageOverlay = cameraActive || Boolean(sampleModeLabel);

  return (
    <section className="sb-card" aria-label="Signing Camera Monitor">
      <div className="sb-card-header">
        <div className="sb-card-title">
          <Video size={16} color="#10b981" />
          <span>Signing Camera</span>
        </div>
        <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
          <button
            type="button"
            className="sb-btn-secondary"
            onClick={onToggleSkeleton}
            title="Show or hide MediaPipe hand & pose lines"
          >
            {showSkeleton ? <Eye size={14} /> : <EyeOff size={14} />}
            <span>{showSkeleton ? 'Skeleton On' : 'Skeleton Off'}</span>
          </button>
          {cameraActive ? (
            <button type="button" className="sb-btn-danger" onClick={onStopCamera}>
              <CameraOff size={14} />
              Stop Camera
            </button>
          ) : (
            <button type="button" className="sb-btn-primary" onClick={onStartCamera}>
              <Camera size={15} />
              Start Camera
            </button>
          )}
        </div>
      </div>

      <div
        className="sb-stage-wrap"
        style={
          !cameraActive && sampleModeLabel
            ? {
                backgroundImage:
                  'radial-gradient(circle at 50% 35%, rgba(16, 185, 129, 0.12), rgba(7, 10, 15, 0.96)), linear-gradient(rgba(148, 163, 184, 0.06) 1px, transparent 1px), linear-gradient(90deg, rgba(148, 163, 184, 0.06) 1px, transparent 1px)',
                backgroundSize: '100% 100%, 32px 32px, 32px 32px',
              }
            : undefined
        }
      >
        <video
          ref={videoRef}
          className="sb-video-mirrored"
          playsInline
          muted
          style={{ display: cameraActive ? 'block' : 'none' }}
        />
        <canvas ref={canvasRef} className="sb-canvas-overlay" />

        {showStageOverlay ? (
          <>
            <div className="sb-overlay-top">
              <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                <span
                  className={`sb-chip ${
                    motionState === 'SIGNING'
                      ? 'is-signing'
                      : motionState === 'COOLDOWN'
                        ? 'is-cooldown'
                        : ''
                  }`}
                >
                  {sampleModeLabel
                    ? `Sample: ${sampleModeLabel}`
                    : motionState === 'SIGNING'
                      ? 'Signing Active'
                      : motionState === 'COOLDOWN'
                        ? 'Accepted · Ready Next'
                        : 'Ready · Raise Hands'}
                </span>
                <span className="sb-chip" style={{ fontFamily: 'var(--font-mono)' }}>
                  {diagnostics.fps} FPS · {diagnostics.handsVisible}H
                </span>
              </div>

              <span className={`sb-chip ${framing.warn ? 'is-warn' : ''}`}>
                <Sun size={13} />
                {framing.text}
              </span>
            </div>

            <div className="sb-live-hud">
              <div>
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: '2px' }}>
                  Live AI Recognition
                </div>
                {liveCandidate ? (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                    <span style={{ fontWeight: 700, fontSize: '1.05rem', color: '#ffffff' }}>
                      &ldquo;{liveCandidate.displayLabel}&rdquo;
                    </span>
                    <span
                      className={`sb-token-lang ${
                        liveCandidate.language === 'ASL'
                          ? 'is-asl'
                          : liveCandidate.language === 'CUSTOM'
                            ? 'is-custom'
                            : ''
                      }`}
                    >
                      {liveCandidate.language}
                    </span>
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem', color: '#6ee7b7' }}>
                      {Math.round(liveCandidate.confidence * 100)}%
                    </span>
                  </div>
                ) : (
                  <div style={{ fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
                    {diagnostics.handsVisible > 0
                      ? 'Tracking hand shape & movement...'
                      : 'Show your hands comfortably in front of chest height.'}
                  </div>
                )}
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '4px' }}>
                <div className="sb-hud-bar" aria-hidden="true">
                  <div
                    className="sb-hud-fill"
                    style={{ width: `${Math.round((liveCandidate?.confidence ?? 0) * 100)}%` }}
                  />
                </div>
                {alternatives.length > 1 && (
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>
                    Also: {alternatives.slice(1, 3).map((a) => a.displayLabel).join(', ')}
                  </div>
                )}
              </div>
            </div>
          </>
        ) : (
          <div className="sb-empty-stage">
            <Camera size={36} color="#10b981" />
            <div style={{ fontFamily: 'var(--font-display)', fontSize: '1.15rem', fontWeight: 700 }}>
              {cameraError ? 'Camera Not Started' : 'Ready to Sign with Your Webcam'}
            </div>
            <p style={{ maxWidth: '420px', margin: 0, fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              {cameraError ??
                'All camera tracking and sign translation run privately inside your browser. Video never leaves your laptop.'}
            </p>
            <button type="button" className="sb-btn-primary" onClick={onStartCamera}>
              <Camera size={16} />
              Turn On Laptop Camera
            </button>
          </div>
        )}
      </div>
    </section>
  );
}

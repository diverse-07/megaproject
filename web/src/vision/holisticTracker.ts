import { FilesetResolver, HolisticLandmarker } from '@mediapipe/tasks-vision';
import type { FramingStatus, HolisticFrame, LandmarkPoint, TrackingDiagnostics } from '../types/sign';

const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

const POSE_LINKS: ReadonlyArray<readonly [number, number]> = [
  [11, 12],
  [11, 13], [13, 15],
  [12, 14], [14, 16],
];

function toPoints(raw: Array<{ x: number; y: number; z: number; visibility?: number }> | undefined): LandmarkPoint[] {
  if (!raw || raw.length === 0) return [];
  return raw.map((p) => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility }));
}

export class HolisticTracker {
  private landmarker: HolisticLandmarker | null = null;
  private lightCanvas: HTMLCanvasElement | null = null;
  private lightCtx: CanvasRenderingContext2D | null = null;
  private delegate: 'GPU' | 'CPU' = 'GPU';

  async init(onStatus?: (msg: string) => void): Promise<'GPU' | 'CPU'> {
    if (this.landmarker) return this.delegate;
    onStatus?.('Loading MediaPipe vision runtime...');
    const vision = await FilesetResolver.forVisionTasks('/wasm/mediapipe');

    try {
      onStatus?.('Initializing Holistic Landmarker (GPU)...');
      this.landmarker = await HolisticLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: '/models/holistic_landmarker.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
      });
      this.delegate = 'GPU';
    } catch {
      onStatus?.('GPU delegate unavailable, falling back to CPU...');
      this.landmarker = await HolisticLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: '/models/holistic_landmarker.task',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
      });
      this.delegate = 'CPU';
    }
    return this.delegate;
  }

  detectVideo(video: HTMLVideoElement, timestampMs: number): HolisticFrame | null {
    if (!this.landmarker || video.readyState < 2) return null;
    const res = this.landmarker.detectForVideo(video, timestampMs);
    return {
      timestampMs,
      pose: toPoints(res.poseLandmarks?.[0]),
      leftHand: toPoints(res.leftHandLandmarks?.[0]),
      rightHand: toPoints(res.rightHandLandmarks?.[0]),
      face: toPoints(res.faceLandmarks?.[0]),
    };
  }

  estimateLightingScore(video: HTMLVideoElement): number {
    if (typeof document === 'undefined' || video.videoWidth === 0) return 75;
    if (!this.lightCanvas) {
      this.lightCanvas = document.createElement('canvas');
      this.lightCanvas.width = 32;
      this.lightCanvas.height = 24;
      this.lightCtx = this.lightCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (!this.lightCtx) return 75;
    this.lightCtx.drawImage(video, 0, 0, 32, 24);
    const data = this.lightCtx.getImageData(0, 0, 32, 24).data;
    let total = 0;
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i] ?? 0;
      const g = data[i + 1] ?? 0;
      const b = data[i + 2] ?? 0;
      total += 0.299 * r + 0.587 * g + 0.114 * b;
    }
    return Math.round((total / (32 * 24) / 255) * 100);
  }

  close(): void {
    this.landmarker?.close();
    this.landmarker = null;
  }
}

export function computeFramingDiagnostics(
  frame: HolisticFrame,
  lightingScore: number,
  fps: number,
  motionEnergy: number
): TrackingDiagnostics {
  const hasLeft = frame.leftHand.length >= 21;
  const hasRight = frame.rightHand.length >= 21;
  const handsVisible = (hasLeft ? 1 : 0) + (hasRight ? 1 : 0);

  let framingStatus: FramingStatus = 'good';
  const lSh = frame.pose[11];
  const rSh = frame.pose[12];

  if (frame.pose.length < 13 || !lSh || !rSh) {
    framingStatus = handsVisible > 0 ? 'good' : 'no_person';
  } else {
    const shWidth = Math.hypot(lSh.x - rSh.x, lSh.y - rSh.y);
    if (shWidth > 0.62) framingStatus = 'too_close';
    else if (shWidth < 0.14) framingStatus = 'too_far';
    else if (handsVisible === 0) framingStatus = 'hands_low';
  }

  return {
    handsVisible,
    lightingScore,
    framingStatus,
    fps,
    motionEnergy,
  };
}

export function drawHolisticOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  frame: HolisticFrame,
  mirrorX = true
): void {
  ctx.clearRect(0, 0, width, height);
  const px = (x: number) => (mirrorX ? (1 - x) * width : x * width);
  const py = (y: number) => y * height;

  // Pose shoulders & arms
  if (frame.pose.length > 16) {
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.lineWidth = 2.5;
    for (const [a, b] of POSE_LINKS) {
      const pa = frame.pose[a];
      const pb = frame.pose[b];
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo(px(pa.x), py(pa.y));
      ctx.lineTo(px(pb.x), py(pb.y));
      ctx.stroke();
    }
  }

  const drawHand = (pts: LandmarkPoint[], stroke: string, dot: string) => {
    if (pts.length < 21) return;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2.2;
    for (const [a, b] of HAND_CONNECTIONS) {
      const pa = pts[a];
      const pb = pts[b];
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo(px(pa.x), py(pa.y));
      ctx.lineTo(px(pb.x), py(pb.y));
      ctx.stroke();
    }
    ctx.fillStyle = dot;
    for (let i = 0; i < 21; i += 1) {
      const p = pts[i];
      if (!p) continue;
      ctx.beginPath();
      ctx.arc(px(p.x), py(p.y), i === 0 || i % 4 === 0 ? 4.2 : 2.8, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  drawHand(frame.leftHand, 'rgba(16, 185, 129, 0.9)', '#34d399');
  drawHand(frame.rightHand, 'rgba(56, 189, 248, 0.95)', '#38bdf8');
}

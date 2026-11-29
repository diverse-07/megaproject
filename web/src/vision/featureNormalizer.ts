import type { HolisticFrame, LandmarkPoint } from '../types/sign';

export const FEATURE_DIM = 156;
export const SEQ_LEN = 40;
export const ASL_SEQ_LEN = 30;
export const INCLUDE_SEQ_LEN = 200;

const POSE_ANCHOR_INDICES = [0, 11, 12, 13, 14, 15, 16, 23] as const;

function clamp(value: number, lo: number, hi: number): number {
  return value < lo ? lo : value > hi ? hi : value;
}

function norm3(dx: number, dy: number, dz: number): number {
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function isNonZeroPoint(pt: LandmarkPoint | undefined): pt is LandmarkPoint {
  if (!pt) return false;
  return Math.abs(pt.x) > 1e-6 || Math.abs(pt.y) > 1e-6 || Math.abs(pt.z) > 1e-6;
}

function hasAnyHandPoints(hand: LandmarkPoint[]): boolean {
  if (hand.length < 21) return false;
  for (let i = 0; i < 21; i += 1) {
    if (isNonZeroPoint(hand[i])) return true;
  }
  return false;
}

function writeNormalizedHand(
  hand: LandmarkPoint[],
  midX: number,
  midY: number,
  midZ: number,
  shoulderScale: number,
  present: boolean,
  target: Float32Array,
  offset: number
): void {
  if (!present || hand.length < 21) return;
  const wrist = hand[0];
  const midMcp = hand[9];
  if (!wrist || !midMcp) return;

  const palmScale = Math.max(
    norm3(midMcp.x - wrist.x, midMcp.y - wrist.y, midMcp.z - wrist.z),
    1e-4
  );

  // Slot 0 encodes wrist location relative to shoulder center.
  target[offset] = clamp((wrist.x - midX) / shoulderScale, -5, 5);
  target[offset + 1] = clamp((wrist.y - midY) / shoulderScale, -5, 5);
  target[offset + 2] = clamp((wrist.z - midZ) / shoulderScale, -5, 5);

  for (let i = 1; i < 21; i += 1) {
    const pt = hand[i];
    if (!pt) continue;
    const base = offset + i * 3;
    target[base] = clamp((pt.x - wrist.x) / palmScale, -5, 5);
    target[base + 1] = clamp((pt.y - wrist.y) / palmScale, -5, 5);
    target[base + 2] = clamp((pt.z - wrist.z) / palmScale, -5, 5);
  }
}

/**
 * Extract 156-dim camera- and scale-invariant MediaPipe Holistic vector.
 * Matches ml/features.py extract_frame_features bit-for-bit.
 */
export function extractFrameFeatures(frame: HolisticFrame): Float32Array {
  const out = new Float32Array(FEATURE_DIM);
  const { pose, leftHand, rightHand } = frame;

  const lSh = pose[11];
  const rSh = pose[12];
  let midX = 0.5;
  let midY = 0.45;
  let midZ = 0.0;
  let shoulderScale = 0.25;

  if (
    lSh &&
    rSh &&
    norm3(lSh.x - rSh.x, lSh.y - rSh.y, lSh.z - rSh.z) > 1e-5
  ) {
    midX = 0.5 * (lSh.x + rSh.x);
    midY = 0.5 * (lSh.y + rSh.y);
    midZ = 0.5 * (lSh.z + rSh.z);
    shoulderScale = Math.max(norm3(lSh.x - rSh.x, lSh.y - rSh.y, lSh.z - rSh.z), 0.08);
  }

  const lp = hasAnyHandPoints(leftHand);
  const rp = hasAnyHandPoints(rightHand);

  writeNormalizedHand(leftHand, midX, midY, midZ, shoulderScale, lp, out, 0);
  writeNormalizedHand(rightHand, midX, midY, midZ, shoulderScale, rp, out, 63);

  for (let idx = 0; idx < POSE_ANCHOR_INDICES.length; idx += 1) {
    const srcIdx = POSE_ANCHOR_INDICES[idx]!;
    const pt = pose[srcIdx];
    if (!isNonZeroPoint(pt)) continue;
    const base = 126 + idx * 3;
    out[base] = clamp((pt.x - midX) / shoulderScale, -5, 5);
    out[base + 1] = clamp((pt.y - midY) / shoulderScale, -5, 5);
    out[base + 2] = clamp((pt.z - midZ) / shoulderScale, -5, 5);
  }

  out[150] = lp ? 1 : 0;
  out[151] = rp ? 1 : 0;
  if (lp && rp && leftHand[0] && rightHand[0]) {
    out[152] = clamp(
      norm3(
        leftHand[0].x - rightHand[0].x,
        leftHand[0].y - rightHand[0].y,
        leftHand[0].z - rightHand[0].z
      ) / shoulderScale,
      0,
      5
    );
  }

  const mouthL = pose[9];
  const mouthR = pose[10];
  if (isNonZeroPoint(mouthL) && isNonZeroPoint(mouthR)) {
    const mx = 0.5 * (mouthL.x + mouthR.x);
    const my = 0.5 * (mouthL.y + mouthR.y);
    const mz = 0.5 * (mouthL.z + mouthR.z);
    if (rp && rightHand[8]) {
      out[153] = clamp(
        norm3(rightHand[8].x - mx, rightHand[8].y - my, rightHand[8].z - mz) / shoulderScale,
        0,
        5
      );
    }
    if (lp && leftHand[8]) {
      out[154] = clamp(
        norm3(leftHand[8].x - mx, leftHand[8].y - my, leftHand[8].z - mz) / shoulderScale,
        0,
        5
      );
    }
  }

  const earL = pose[7];
  const earR = pose[8];
  if (isNonZeroPoint(earL) && isNonZeroPoint(earR)) {
    out[155] = clamp((earL.y - earR.y) / shoulderScale, -2, 2);
  }

  return out;
}

export function resampleFeatureSequence(
  frames: Float32Array[],
  targetLen = SEQ_LEN,
  featDim = FEATURE_DIM
): Float32Array {
  const out = new Float32Array(targetLen * featDim);
  const tLen = frames.length;
  if (tLen === 0) return out;
  if (tLen === 1) {
    const first = frames[0]!;
    for (let t = 0; t < targetLen; t += 1) {
      out.set(first.subarray(0, featDim), t * featDim);
    }
    return out;
  }

  for (let dstT = 0; dstT < targetLen; dstT += 1) {
    const pos = (dstT / (targetLen - 1)) * (tLen - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, tLen - 1);
    const alpha = pos - lo;
    const fLo = frames[lo]!;
    const fHi = frames[hi]!;
    const dstOffset = dstT * featDim;
    for (let c = 0; c < featDim; c += 1) {
      const a = fLo[c] ?? 0;
      const b = fHi[c] ?? 0;
      out[dstOffset + c] = a + (b - a) * alpha;
    }
  }
  return out;
}

/**
 * Convert sequence to wrist-normalized (30 x 126) array expected by asl_77.onnx.
 */
export function projectToAsl77Input(frames: HolisticFrame[], targetLen = ASL_SEQ_LEN): Float32Array {
  const perFrame: Float32Array[] = frames.map((frame) => {
    const vec = new Float32Array(126);
    const encodeHand = (hand: LandmarkPoint[], base: number) => {
      if (!hasAnyHandPoints(hand)) return;
      const w = hand[0];
      const mcp = hand[9];
      if (!w || !mcp) return;
      const palm = Math.max(norm3(mcp.x - w.x, mcp.y - w.y, mcp.z - w.z), 0.04);
      const targetPalm = 0.09; // Matches [0..1] image hand span observed in asl_77 probe
      const s = targetPalm / palm;
      for (let i = 0; i < 21; i += 1) {
        const pt = hand[i];
        if (!pt) continue;
        vec[base + i * 3] = (pt.x - w.x) * s;
        vec[base + i * 3 + 1] = (pt.y - w.y) * s;
        vec[base + i * 3 + 2] = (pt.z - w.z) * s;
      }
    };
    encodeHand(frame.leftHand, 0);
    encodeHand(frame.rightHand, 63);
    return vec;
  });

  return resampleFeatureSequence(perFrame, targetLen, 126);
}

/**
 * Align live Holistic frames to AI4Bharat INCLUDE-263 (200 x 134) virtual 1920x1080 canvas.
 */
export function projectToIncludeCanvas(
  frames: HolisticFrame[],
  targetFrames = INCLUDE_SEQ_LEN
): Float32Array {
  const out = new Float32Array(targetFrames * 134);
  if (frames.length === 0) return out;

  const usable = Math.min(frames.length, targetFrames);
  const widths: number[] = [];
  const centersX: number[] = [];
  const centersY: number[] = [];

  for (let t = 0; t < usable; t += 1) {
    const pose = frames[t]!.pose;
    const lSh = pose[11];
    const rSh = pose[12];
    if (lSh && rSh) {
      const w = Math.hypot(lSh.x - rSh.x, lSh.y - rSh.y);
      if (w > 0.04) {
        widths.push(w);
        centersX.push(0.5 * (lSh.x + rSh.x));
        centersY.push(0.5 * (lSh.y + rSh.y));
      }
    }
  }

  const median = (arr: number[], fallback: number): number => {
    if (arr.length === 0) return fallback;
    const sorted = [...arr].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)] ?? fallback;
  };

  const scale = widths.length > 0 ? 260 / median(widths, 0.25) : 1920;
  const cx = median(centersX, 0.5);
  const cy = median(centersY, 0.42);
  const refCx = 960;
  const refCy = 440;

  for (let t = 0; t < usable; t += 1) {
    const frame = frames[t]!;
    const dst = t * 134;

    for (let i = 0; i < 25; i += 1) {
      const pt = frame.pose[i];
      if (!pt) continue;
      out[dst + i * 2] = (pt.x - cx) * scale + refCx;
      out[dst + i * 2 + 1] = (pt.y - cy) * scale + refCy;
    }

    if (hasAnyHandPoints(frame.leftHand)) {
      for (let i = 0; i < 21; i += 1) {
        const pt = frame.leftHand[i];
        if (!pt) continue;
        out[dst + 50 + i * 2] = (pt.x - cx) * scale + refCx;
        out[dst + 50 + i * 2 + 1] = (pt.y - cy) * scale + refCy;
      }
    }

    if (hasAnyHandPoints(frame.rightHand)) {
      for (let i = 0; i < 21; i += 1) {
        const pt = frame.rightHand[i];
        if (!pt) continue;
        out[dst + 92 + i * 2] = (pt.x - cx) * scale + refCx;
        out[dst + 92 + i * 2 + 1] = (pt.y - cy) * scale + refCy;
      }
    }
  }

  return out;
}

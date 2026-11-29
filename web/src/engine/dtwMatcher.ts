import type { CustomSignPack, CustomSignTemplate, PredictionCandidate } from '../types/sign';
import { FEATURE_DIM, SEQ_LEN } from '../vision/featureNormalizer';

function cosineDistance(a: number[], b: number[]): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i += 1) {
    const av = a[i] ?? 0;
    const bv = b[i] ?? 0;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom < 1e-8) return 1;
  return Math.max(0, Math.min(2, 1 - dot / denom));
}

/**
 * Sakoe-Chiba banded Dynamic Time Warping distance between two (T x D) sequences.
 */
export function bandedDtwDistance(seqA: number[][], seqB: number[][], bandWidth = 6): number {
  const n = seqA.length;
  const m = seqB.length;
  if (n === 0 || m === 0) return Infinity;

  const INF = 1e9;
  let prev = new Float64Array(m + 1).fill(INF);
  let curr = new Float64Array(m + 1).fill(INF);
  prev[0] = 0;

  for (let i = 1; i <= n; i += 1) {
    curr.fill(INF);
    const jCenter = Math.round((i * m) / n);
    const jStart = Math.max(1, jCenter - bandWidth);
    const jEnd = Math.min(m, jCenter + bandWidth);
    const rowA = seqA[i - 1]!;

    for (let j = jStart; j <= jEnd; j += 1) {
      const d = cosineDistance(rowA, seqB[j - 1]!);
      const minPrev = Math.min(prev[j]!, curr[j - 1]!, prev[j - 1]!);
      curr[j] = d + minPrev;
    }

    const tmp = prev;
    prev = curr;
    curr = tmp;
  }

  return prev[m]! / Math.max(n, m);
}

export function flatFloatToMatrix(flat: Float32Array, seqLen = SEQ_LEN, featDim = FEATURE_DIM): number[][] {
  const rows: number[][] = [];
  for (let t = 0; t < seqLen; t += 1) {
    const start = t * featDim;
    rows.push(Array.from(flat.subarray(start, start + featDim)));
  }
  return rows;
}

export function computeMeanSequence(samples: number[][][]): number[][] {
  if (samples.length === 0) return [];
  const seqLen = samples[0]!.length;
  const featDim = samples[0]![0]?.length ?? FEATURE_DIM;
  const mean: number[][] = Array.from({ length: seqLen }, () => new Array<number>(featDim).fill(0));

  for (const sample of samples) {
    for (let t = 0; t < seqLen; t += 1) {
      const src = sample[t];
      const dst = mean[t]!;
      if (!src) continue;
      for (let c = 0; c < featDim; c += 1) {
        dst[c] = (dst[c] ?? 0) + (src[c] ?? 0) / samples.length;
      }
    }
  }
  return mean;
}

/**
 * Build a calibrated DTW acceptance threshold from within-class sample consistency.
 */
export function buildCustomSignTemplate(
  label: string,
  spokenPhrase: string,
  samples: number[][][],
  existingId?: string
): CustomSignTemplate {
  const meanSequence = computeMeanSequence(samples);
  let maxSelfDist = 0.08;
  for (const s of samples) {
    const d = bandedDtwDistance(s, meanSequence);
    if (d > maxSelfDist) maxSelfDist = d;
  }
  const threshold = Math.max(0.14, Math.min(0.32, maxSelfDist * 1.65 + 0.04));
  const now = Date.now();
  return {
    id: existingId ?? `custom_${now}_${Math.random().toString(36).slice(2, 7)}`,
    label: label.trim(),
    spokenPhrase: (spokenPhrase || label).trim(),
    samples,
    meanSequence,
    threshold,
    createdAt: now,
    updatedAt: now,
  };
}

export interface CustomMatchResult {
  candidate: PredictionCandidate | null;
  bestDistance: number;
}

export function matchCustomSigns(
  querySeq: number[][],
  templates: CustomSignTemplate[]
): CustomMatchResult {
  if (templates.length === 0 || querySeq.length === 0) {
    return { candidate: null, bestDistance: Infinity };
  }

  let bestTemplate: CustomSignTemplate | null = null;
  let bestDist = Infinity;

  for (const tpl of templates) {
    const dMean = bandedDtwDistance(querySeq, tpl.meanSequence);
    let minSample = dMean;
    for (const sample of tpl.samples) {
      const ds = bandedDtwDistance(querySeq, sample);
      if (ds < minSample) minSample = ds;
    }
    const blended = 0.55 * minSample + 0.45 * dMean;
    if (blended < bestDist) {
      bestDist = blended;
      bestTemplate = tpl;
    }
  }

  if (!bestTemplate || bestDist > bestTemplate.threshold) {
    return { candidate: null, bestDistance: bestDist };
  }

  // Convert distance [0..threshold] into intuitive [0.60..0.99] confidence score.
  const ratio = 1 - bestDist / Math.max(bestTemplate.threshold * 1.15, 1e-4);
  const confidence = Math.max(0.6, Math.min(0.99, 0.58 + ratio * 0.42));

  return {
    candidate: {
      gloss: bestTemplate.label.toLowerCase(),
      displayLabel: bestTemplate.spokenPhrase,
      language: 'CUSTOM',
      source: 'custom',
      confidence,
    },
    bestDistance: bestDist,
  };
}

/**
 * Check if a candidate recording is dangerously similar to another already-saved custom sign.
 */
export function findSimilarCustomSign(
  newSamples: number[][][],
  existing: CustomSignTemplate[],
  ignoreId?: string
): { conflict: CustomSignTemplate; distance: number } | null {
  const meanNew = computeMeanSequence(newSamples);
  for (const tpl of existing) {
    if (tpl.id === ignoreId) continue;
    const dist = bandedDtwDistance(meanNew, tpl.meanSequence);
    if (dist < 0.085) {
      return { conflict: tpl, distance: dist };
    }
  }
  return null;
}

export function serializeSignPack(signs: CustomSignTemplate[]): string {
  const pack: CustomSignPack = {
    format: 'signbridge.signpack.v1',
    exportedAt: new Date().toISOString(),
    signs,
  };
  return JSON.stringify(pack, null, 2);
}

export function parseSignPack(rawJson: string): CustomSignTemplate[] {
  const parsed: unknown = JSON.parse(rawJson);
  if (
    !parsed ||
    typeof parsed !== 'object' ||
    !('format' in parsed) ||
    (parsed as { format: unknown }).format !== 'signbridge.signpack.v1' ||
    !('signs' in parsed) ||
    !Array.isArray((parsed as { signs: unknown }).signs)
  ) {
    throw new Error('Invalid .signpack.json file format');
  }
  const signs = (parsed as CustomSignPack).signs;
  return signs.filter(
    (s) =>
      Boolean(s) &&
      typeof s.label === 'string' &&
      Array.isArray(s.meanSequence) &&
      s.meanSequence.length > 0
  );
}

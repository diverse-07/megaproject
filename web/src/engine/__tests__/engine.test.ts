import { describe, expect, it } from 'vitest';
import type { HolisticFrame, LandmarkPoint } from '../../types/sign';
import {
  extractFrameFeatures,
  FEATURE_DIM,
  projectToAsl77Input,
  projectToIncludeCanvas,
  resampleFeatureSequence,
  SEQ_LEN,
} from '../../vision/featureNormalizer';
import {
  buildCustomSignTemplate,
  findSimilarCustomSign,
  matchCustomSigns,
  parseSignPack,
  serializeSignPack,
} from '../dtwMatcher';
import { cleanGlossSequenceOffline } from '../grammarEngine';
import { MotionStabilityGate } from '../motionGate';

function makeHolisticFrame(shiftX = 0, shiftY = 0, scale = 1): HolisticFrame {
  const pose: LandmarkPoint[] = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0 }));
  pose[0] = { x: 0.5 * scale + shiftX, y: 0.22 * scale + shiftY, z: 0 };
  pose[11] = { x: 0.62 * scale + shiftX, y: 0.42 * scale + shiftY, z: 0 };
  pose[12] = { x: 0.38 * scale + shiftX, y: 0.42 * scale + shiftY, z: 0 };
  pose[15] = { x: 0.65 * scale + shiftX, y: 0.48 * scale + shiftY, z: 0 };
  pose[16] = { x: 0.35 * scale + shiftX, y: 0.48 * scale + shiftY, z: 0 };

  const leftHand: LandmarkPoint[] = Array.from({ length: 21 }, () => ({ x: 0, y: 0, z: 0 }));
  const rightHand: LandmarkPoint[] = Array.from({ length: 21 }, (_, j) => ({
    x: (0.35 + j * 0.002) * scale + shiftX,
    y: (0.48 - j * 0.004) * scale + shiftY,
    z: -0.002 * j * scale,
  }));
  rightHand[9] = { x: 0.35 * scale + shiftX, y: 0.4 * scale + shiftY, z: -0.01 * scale };

  return { timestampMs: 0, pose, leftHand, rightHand, face: [] };
}

describe('featureNormalizer parity', () => {
  it('produces scale and translation invariant 156-dim features', () => {
    const f1 = extractFrameFeatures(makeHolisticFrame(0, 0, 1));
    const f2 = extractFrameFeatures(makeHolisticFrame(0.12, -0.07, 0.75));
    expect(f1.length).toBe(FEATURE_DIM);
    expect(f1[150]).toBe(0);
    expect(f1[151]).toBe(1);
    let maxDiff = 0;
    for (let i = 0; i < FEATURE_DIM; i += 1) {
      maxDiff = Math.max(maxDiff, Math.abs((f1[i] ?? 0) - (f2[i] ?? 0)));
    }
    expect(maxDiff).toBeLessThan(1e-4);
  });

  it('projects sequences cleanly to ASL-77 and INCLUDE-263 shapes', () => {
    const frames = Array.from({ length: 16 }, () => makeHolisticFrame());
    const asl = projectToAsl77Input(frames);
    const inc = projectToIncludeCanvas(frames);
    expect(asl.length).toBe(30 * 126);
    expect(inc.length).toBe(200 * 134);
  });
});

describe('DTW custom sign matcher', () => {
  const makeSyntheticGesture = (amp: number) =>
    Array.from({ length: SEQ_LEN }, (_, t) =>
      Array.from({ length: FEATURE_DIM }, (__, d) =>
        d === 64 ? amp * Math.sin((t / SEQ_LEN) * Math.PI) : d === 67 ? 0.4 : 0
      )
    );

  it('learns a custom sign and matches similar live repetitions while rejecting different signs', () => {
    const samples = [makeSyntheticGesture(1.0), makeSyntheticGesture(1.05), makeSyntheticGesture(0.95)];
    const tpl = buildCustomSignTemplate('Medicine', 'I need my medicine', samples);
    const match = matchCustomSigns(makeSyntheticGesture(1.02), [tpl]);
    expect(match.candidate?.displayLabel).toBe('I need my medicine');
    expect((match.candidate?.confidence ?? 0) > 0.7).toBe(true);

    const conflict = findSimilarCustomSign(samples, [tpl]);
    expect(conflict).not.toBeNull();

    const different = makeSyntheticGesture(-1.2);
    const miss = matchCustomSigns(different, [tpl]);
    expect(miss.candidate).toBeNull();
  });

  it('roundtrips custom signs via .signpack.json serialization', () => {
    const tpl = buildCustomSignTemplate('Water', 'Water please', [makeSyntheticGesture(0.8)]);
    const raw = serializeSignPack([tpl]);
    const restored = parseSignPack(raw);
    expect(restored).toHaveLength(1);
    expect(restored[0]?.label).toBe('Water');
  });
});

describe('MotionStabilityGate', () => {
  it('stays IDLE on stationary resting hands and prevents duplicate spam during cooldown', () => {
    const gate = new MotionStabilityGate({
      minSigningEnergy: 0.02,
      stopEnergy: 0.005,
      stabilityFrames: 2,
      cooldownMs: 1000,
      minConfidence: 0.6,
      minWindowFrames: 3,
      maxWindowFrames: 20,
    });

    const calm = new Float32Array(FEATURE_DIM).fill(0.1);
    const candidate = {
      gloss: 'hello',
      displayLabel: 'hello',
      language: 'ISL' as const,
      source: 'isl_core' as const,
      confidence: 0.9,
    };

    // Resting hand does not spam tokens
    for (let i = 0; i < 6; i += 1) {
      const r = gate.step(calm, 1, i * 33, candidate);
      expect(r.emitted).toBeNull();
      expect(r.state).toBe('IDLE');
    }

    // Active signing triggers SIGNING -> stabilized emission -> COOLDOWN
    let emittedCount = 0;
    for (let t = 1; t <= 10; t += 1) {
      const moving = new Float32Array(FEATURE_DIM);
      moving[0] = t * 0.08;
      moving[64] = t * 0.1;
      const r = gate.step(moving, 1, 300 + t * 40, candidate);
      if (r.emitted) emittedCount += 1;
    }
    expect(emittedCount).toBe(1);
    expect(gate.getState()).toBe('COOLDOWN');
  });
});

describe('Offline grammar naturalizer', () => {
  it('applies ISL SOV, time-first, negation, copula, and Wh-question rules', () => {
    expect(cleanGlossSequenceOffline(['I', 'WATER', 'WANT'])).toBe('I want water.');
    expect(cleanGlossSequenceOffline(['TOMORROW', 'I', 'MARKET', 'GO'])).toBe('Tomorrow, I go to market.');
    expect(cleanGlossSequenceOffline(['YOUR', 'NAME', 'WHAT'])).toBe('What is your name?');
    expect(cleanGlossSequenceOffline(['I', 'KNOW', 'NOT'])).toBe('I do not know.');
    expect(cleanGlossSequenceOffline(['I', 'HAPPY'])).toBe('I am happy.');
    expect(cleanGlossSequenceOffline(['H', 'E', 'L', 'P'])).toBe('Please help me.');
    expect(cleanGlossSequenceOffline(['I', 'N', 'D', 'I', 'A'])).toBe('INDIA');
  });

  it('handles resampling cleanly', () => {
    const flat = resampleFeatureSequence([new Float32Array(FEATURE_DIM).fill(0.5)], SEQ_LEN, FEATURE_DIM);
    expect(flat.length).toBe(SEQ_LEN * FEATURE_DIM);
    expect(flat[0]).toBeCloseTo(0.5, 4);
  });
});

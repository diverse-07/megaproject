import type { MotionState, PredictionCandidate, RecognitionSource } from '../types/sign';

export interface MotionGateConfig {
  minSigningEnergy: number;
  stopEnergy: number;
  stabilityFrames: number;
  cooldownMs: number;
  minConfidence: number;
  minWindowFrames: number;
  maxWindowFrames: number;
}

export const DEFAULT_MOTION_GATE_CONFIG: MotionGateConfig = {
  minSigningEnergy: 0.015,
  stopEnergy: 0.006,
  stabilityFrames: 3,
  cooldownMs: 1100,
  minConfidence: 0.56,
  minWindowFrames: 12,
  maxWindowFrames: 48,
};

export interface GateStepResult {
  state: MotionState;
  motionEnergy: number;
  emitted: PredictionCandidate | null;
}

/**
 * Anti-spam gesture endpointing and stability gate.
 * Prevents resting hands, camera entry, and repeated identical tokens per sign.
 */
export class MotionStabilityGate {
  private state: MotionState = 'IDLE';
  private prevVec: Float32Array | null = null;
  private cooldownUntil = 0;
  private quietStreak = 0;
  private activeFrames = 0;
  private candidateStreak: PredictionCandidate[] = [];
  private lastEmittedGloss = '';
  private lastEmittedAt = 0;

  constructor(private config: MotionGateConfig = { ...DEFAULT_MOTION_GATE_CONFIG }) {}

  updateConfig(partial: Partial<MotionGateConfig>): void {
    this.config = { ...this.config, ...partial };
  }

  getState(): MotionState {
    return this.state;
  }

  reset(): void {
    this.state = 'IDLE';
    this.prevVec = null;
    this.cooldownUntil = 0;
    this.quietStreak = 0;
    this.activeFrames = 0;
    this.candidateStreak = [];
  }

  step(
    featureVec: Float32Array,
    handsVisible: number,
    nowMs: number,
    topCandidate: PredictionCandidate | null
  ): GateStepResult {
    const energy = this.computeHandMotionEnergy(featureVec, handsVisible);
    this.prevVec = featureVec;

    if (this.state === 'COOLDOWN') {
      if (nowMs >= this.cooldownUntil && energy < this.config.minSigningEnergy * 1.4) {
        this.state = 'IDLE';
        this.candidateStreak = [];
        this.activeFrames = 0;
      }
      return { state: this.state, motionEnergy: energy, emitted: null };
    }

    if (handsVisible === 0) {
      this.quietStreak += 1;
      if (this.quietStreak >= 5) {
        this.state = 'IDLE';
        this.activeFrames = 0;
        this.candidateStreak = [];
      }
      return { state: this.state, motionEnergy: energy, emitted: null };
    }

    if (this.state === 'IDLE') {
      if (energy >= this.config.minSigningEnergy) {
        this.state = 'SIGNING';
        this.quietStreak = 0;
        this.activeFrames = 1;
        this.candidateStreak = [];
      } else if (
        topCandidate &&
        topCandidate.source === 'asl_77' &&
        topCandidate.confidence >= Math.max(this.config.minConfidence + 0.14, 0.72)
      ) {
        // Static fingerspelling hold (low motion energy, very high confidence) still transitions into SIGNING.
        this.state = 'SIGNING';
        this.quietStreak = 0;
        this.activeFrames = 1;
        this.candidateStreak = [topCandidate];
      }
      return { state: this.state, motionEnergy: energy, emitted: null };
    }

    // SIGNING state
    this.activeFrames += 1;
    if (energy < this.config.stopEnergy) {
      this.quietStreak += 1;
    } else {
      this.quietStreak = 0;
    }

    if (topCandidate && topCandidate.confidence >= this.config.minConfidence) {
      this.candidateStreak.push(topCandidate);
      if (this.candidateStreak.length > 10) {
        this.candidateStreak.shift();
      }
    }

    const stabilized = this.checkStabilizedCandidate(nowMs);
    if (stabilized && this.activeFrames >= this.config.minWindowFrames) {
      this.commitEmission(stabilized, nowMs);
      return { state: this.state, motionEnergy: energy, emitted: stabilized };
    }

    if (this.quietStreak >= 10 || this.activeFrames >= this.config.maxWindowFrames) {
      if (stabilized) {
        this.commitEmission(stabilized, nowMs);
        return { state: this.state, motionEnergy: energy, emitted: stabilized };
      }
      this.state = 'IDLE';
      this.activeFrames = 0;
      this.quietStreak = 0;
      this.candidateStreak = [];
    }

    return { state: this.state, motionEnergy: energy, emitted: null };
  }

  private commitEmission(candidate: PredictionCandidate, nowMs: number): void {
    this.lastEmittedGloss = candidate.displayLabel.toLowerCase();
    this.lastEmittedAt = nowMs;
    this.state = 'COOLDOWN';
    this.cooldownUntil = nowMs + this.config.cooldownMs;
    this.activeFrames = 0;
    this.quietStreak = 0;
    this.candidateStreak = [];
  }

  private checkStabilizedCandidate(nowMs: number): PredictionCandidate | null {
    const n = this.config.stabilityFrames;
    if (this.candidateStreak.length < n) return null;

    const tail = this.candidateStreak.slice(-n);
    const counts = new Map<string, { items: PredictionCandidate[]; totalConf: number }>();
    for (const c of tail) {
      const key = `${c.source}:${c.displayLabel.toLowerCase()}`;
      const entry = counts.get(key) ?? { items: [], totalConf: 0 };
      entry.items.push(c);
      entry.totalConf += c.confidence;
      counts.set(key, entry);
    }

    let winner: { items: PredictionCandidate[]; totalConf: number } | null = null;
    for (const entry of counts.values()) {
      if (entry.items.length >= Math.max(2, Math.ceil(n * 0.75))) {
        if (!winner || entry.totalConf > winner.totalConf) {
          winner = entry;
        }
      }
    }
    if (!winner) return null;

    const rep = winner.items[winner.items.length - 1]!;
    const avgConf = winner.totalConf / winner.items.length;
    if (avgConf < this.config.minConfidence) return null;

    const sameRecent =
      rep.displayLabel.toLowerCase() === this.lastEmittedGloss &&
      nowMs - this.lastEmittedAt < this.config.cooldownMs * 2.2;
    if (sameRecent) return null;

    const bestSource: RecognitionSource = rep.source;
    return {
      ...rep,
      source: bestSource,
      confidence: avgConf,
    };
  }

  private computeHandMotionEnergy(vec: Float32Array, handsVisible: number): number {
    if (!this.prevVec || handsVisible === 0) return 0;
    let sum = 0;
    let count = 0;
    // Focus energy on wrist placement + hand finger articulation + elbow anchors (dims 0..146)
    for (let i = 0; i < 147; i += 1) {
      const a = vec[i] ?? 0;
      const b = this.prevVec[i] ?? 0;
      if (Math.abs(a) < 1e-6 && Math.abs(b) < 1e-6) continue;
      sum += Math.abs(a - b);
      count += 1;
    }
    return count > 0 ? sum / count : 0;
  }
}

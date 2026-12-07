import * as ort from 'onnxruntime-web/wasm';
import type {
  CustomSignTemplate,
  HolisticFrame,
  ModelStatus,
  PredictionCandidate,
  SignLanguagePack,
} from '../types/sign';
import { flatFloatToMatrix, matchCustomSigns } from '../engine/dtwMatcher';
import { humanizeGloss } from '../engine/grammarEngine';
import {
  extractFrameFeatures,
  FEATURE_DIM,
  projectToAsl77Input,
  projectToIncludeCanvas,
  resampleFeatureSequence,
  SEQ_LEN,
} from './featureNormalizer';

interface OnnxMeta {
  model_id: string;
  input_name: string;
  output_name: string;
  classes: string[];
  seq_len?: number;
  default_seq_len?: number;
}

interface LoadedModel {
  session: ort.InferenceSession;
  meta: OnnxMeta;
}

function softmaxTopK(logits: Float32Array, k = 3): Array<{ idx: number; prob: number }> {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    const v = logits[i] ?? -Infinity;
    if (v > maxVal) maxVal = v;
  }
  const exps = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const e = Math.exp((logits[i] ?? -100) - maxVal);
    exps[i] = e;
    sum += e;
  }
  const pairs: Array<{ idx: number; prob: number }> = [];
  for (let i = 0; i < logits.length; i += 1) {
    pairs.push({ idx: i, prob: (exps[i] ?? 0) / Math.max(sum, 1e-12) });
  }
  pairs.sort((a, b) => b.prob - a.prob);
  return pairs.slice(0, k);
}

export class SignOnnxEngine {
  private islCore: LoadedModel | null = null;
  private islInclude: LoadedModel | null = null;
  private asl77: LoadedModel | null = null;
  private readyPromise: Promise<ModelStatus> | null = null;

  async init(onStatus?: (step: string) => void): Promise<ModelStatus> {
    if (this.readyPromise) return this.readyPromise;
    this.readyPromise = this.loadAll(onStatus);
    return this.readyPromise;
  }

  private async tryLoadModel(onnxUrl: string, metaUrl: string): Promise<LoadedModel | null> {
    try {
      const metaRes = await fetch(metaUrl);
      if (!metaRes.ok) return null;
      const meta = (await metaRes.json()) as OnnxMeta;
      const session = await ort.InferenceSession.create(onnxUrl, {
        executionProviders: ['wasm'],
      });
      return { session, meta };
    } catch {
      return null;
    }
  }

  private async loadAll(onStatus?: (step: string) => void): Promise<ModelStatus> {
    ort.env.wasm.wasmPaths = '/wasm/ort/';
    ort.env.wasm.numThreads = 1;

    onStatus?.('Loading custom SignBridge neural engine...');
    this.islCore = await this.tryLoadModel('/models/signbridge_core.onnx', '/models/signbridge_core_meta.json');

    onStatus?.('Loading AI4Bharat INCLUDE-263 ISL Transformer...');
    this.islInclude = await this.tryLoadModel('/models/isl_include263.onnx', '/models/isl_include263_meta.json');

    onStatus?.('Loading 77-class ASL CNN+BiLSTM model...');
    this.asl77 = await this.tryLoadModel('/models/asl_77.onnx', '/models/asl_77_meta.json');

    const readyCount = (this.islCore ? 1 : 0) + (this.islInclude ? 1 : 0) + (this.asl77 ? 1 : 0);
    return {
      holisticReady: true,
      islCoreReady: Boolean(this.islCore),
      islIncludeReady: Boolean(this.islInclude),
      aslReady: Boolean(this.asl77),
      backend: 'onnxruntime-web (WASM)',
      error: readyCount === 0 ? 'No ONNX sign models could be loaded from /models/.' : null,
      loadingStep: readyCount > 0 ? 'All local neural models ready' : 'Model load error',
    };
  }

  async classifyWindow(
    frames: HolisticFrame[],
    activePack: SignLanguagePack,
    customSigns: CustomSignTemplate[]
  ): Promise<{ top: PredictionCandidate | null; alternatives: PredictionCandidate[] }> {
    if (frames.length < 4) return { top: null, alternatives: [] };

    const seqFeatures = frames.map((f) => extractFrameFeatures(f));
    const resampledFlat = resampleFeatureSequence(seqFeatures, SEQ_LEN, FEATURE_DIM);
    const resampledMatrix = flatFloatToMatrix(resampledFlat, SEQ_LEN, FEATURE_DIM);

    const candidates: PredictionCandidate[] = [];

    // 1. User-trained custom signs ALWAYS evaluated first (personal names, medicines, local slang).
    if (customSigns.length > 0) {
      const customMatch = matchCustomSigns(resampledMatrix, customSigns);
      if (customMatch.candidate) {
        candidates.push(customMatch.candidate);
      }
    }

    // 2. SignBridge Custom Neural Network (camera-invariant everyday ISL+ASL).
    if (this.islCore && (activePack === 'ISL' || activePack === 'BOTH')) {
      const tensor = new ort.Tensor('float32', resampledFlat, [1, SEQ_LEN, FEATURE_DIM]);
      const outputs = await this.islCore.session.run({
        [this.islCore.meta.input_name]: tensor,
      });
      const logitsTensor = outputs[this.islCore.meta.output_name];
      if (logitsTensor) {
        const topK = softmaxTopK(logitsTensor.data as Float32Array, 3);
        for (const item of topK) {
          const gloss = this.islCore.meta.classes[item.idx] ?? 'unknown';
          candidates.push({
            gloss,
            displayLabel: humanizeGloss(gloss),
            language: 'ISL',
            source: 'isl_core',
            confidence: item.prob,
          });
        }
      }
    }

    // 3. AI4Bharat INCLUDE-263 ISL Transformer.
    if (this.islInclude && (activePack === 'ISL' || activePack === 'BOTH')) {
      const canvas200 = projectToIncludeCanvas(frames, 200);
      const tensor = new ort.Tensor('float32', canvas200, [1, 200, 134]);
      const outputs = await this.islInclude.session.run({
        [this.islInclude.meta.input_name]: tensor,
      });
      const logitsTensor = outputs[this.islInclude.meta.output_name];
      if (logitsTensor) {
        const topK = softmaxTopK(logitsTensor.data as Float32Array, 3);
        for (const item of topK) {
          const gloss = this.islInclude.meta.classes[item.idx] ?? 'unknown';
          candidates.push({
            gloss,
            displayLabel: humanizeGloss(gloss),
            language: 'ISL',
            source: 'isl_include',
            confidence: item.prob,
          });
        }
      }
    }

    // 4. 77-class ASL CNN+BiLSTM+Attention (letters A-Z + 51 conversation words).
    if (this.asl77 && (activePack === 'ASL' || activePack === 'BOTH')) {
      const aslInput = projectToAsl77Input(frames, 30);
      const tensor = new ort.Tensor('float32', aslInput, [1, 30, 126]);
      const outputs = await this.asl77.session.run({
        [this.asl77.meta.input_name]: tensor,
      });
      const logitsTensor = outputs[this.asl77.meta.output_name];
      if (logitsTensor) {
        const topK = softmaxTopK(logitsTensor.data as Float32Array, 3);
        for (const item of topK) {
          const gloss = this.asl77.meta.classes[item.idx] ?? 'unknown';
          candidates.push({
            gloss,
            displayLabel: gloss.length === 1 ? gloss : humanizeGloss(gloss),
            language: 'ASL',
            source: 'asl_77',
            confidence: item.prob,
          });
        }
      }
    }

    // Sort with slight priority boost for personal custom signs > high-confidence predictions.
    candidates.sort((a, b) => {
      const aScore = a.source === 'custom' ? a.confidence + 0.08 : a.confidence;
      const bScore = b.source === 'custom' ? b.confidence + 0.08 : b.confidence;
      return bScore - aScore;
    });

    const deduped: PredictionCandidate[] = [];
    const seen = new Set<string>();
    for (const c of candidates) {
      const key = `${c.language}:${c.displayLabel.toLowerCase()}`;
      if (seen.has(key)) continue;
      seen.add(key);
      deduped.push(c);
    }

    return {
      top: deduped[0] ?? null,
      alternatives: deduped.slice(0, 4),
    };
  }

  getVocabularyByLanguage(): { isl: string[]; asl: string[] } {
    const islSet = new Set<string>();
    for (const g of this.islCore?.meta.classes ?? []) islSet.add(humanizeGloss(g));
    for (const g of this.islInclude?.meta.classes ?? []) islSet.add(humanizeGloss(g));
    const aslList = (this.asl77?.meta.classes ?? []).map((g) => (g.length === 1 ? g : humanizeGloss(g)));
    return {
      isl: Array.from(islSet).sort(),
      asl: Array.from(new Set(aslList)).sort(),
    };
  }
}

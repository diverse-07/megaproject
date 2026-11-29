export type SignLanguagePack = 'ISL' | 'ASL' | 'BOTH';

export interface LandmarkPoint {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface HolisticFrame {
  timestampMs: number;
  pose: LandmarkPoint[];
  leftHand: LandmarkPoint[];
  rightHand: LandmarkPoint[];
  face: LandmarkPoint[];
}

export type RecognitionSource = 'custom' | 'isl_core' | 'isl_include' | 'asl_77';

export interface PredictionCandidate {
  gloss: string;
  displayLabel: string;
  language: 'ISL' | 'ASL' | 'CUSTOM';
  source: RecognitionSource;
  confidence: number;
}

export type MotionState = 'IDLE' | 'SIGNING' | 'COOLDOWN';

export interface SentenceToken {
  id: string;
  rawGloss: string;
  displayWord: string;
  source: RecognitionSource;
  confidence: number;
  language: 'ISL' | 'ASL' | 'CUSTOM';
  timestamp: number;
}

export interface CustomSignTemplate {
  id: string;
  label: string;
  spokenPhrase: string;
  samples: number[][][]; // [sampleIdx][frameIdx (40)][156]
  meanSequence: number[][]; // [40][156]
  threshold: number;
  createdAt: number;
  updatedAt: number;
}

export interface CustomSignPack {
  format: 'signbridge.signpack.v1';
  exportedAt: string;
  signs: CustomSignTemplate[];
}

export interface ConversationEntry {
  id: string;
  role: 'signer' | 'listener';
  rawGlosses?: string;
  text: string;
  timestamp: number;
  pack?: SignLanguagePack;
}

export type FramingStatus = 'good' | 'too_close' | 'too_far' | 'hands_low' | 'no_person';

export interface TrackingDiagnostics {
  handsVisible: number;
  lightingScore: number; // 0..100 luminance proxy
  framingStatus: FramingStatus;
  fps: number;
  motionEnergy: number;
}

export interface AppSettings {
  activePack: SignLanguagePack;
  speechEnabled: boolean;
  speechRate: number;
  speechPitch: number;
  voiceURI: string;
  geminiApiKey: string;
  showSkeleton: boolean;
  confidenceThreshold: number;
  stabilityFrames: number;
  cooldownMs: number;
  listenerFlip: boolean;
  speechLang: string;
}

export interface ModelStatus {
  holisticReady: boolean;
  islCoreReady: boolean;
  islIncludeReady: boolean;
  aslReady: boolean;
  backend: string;
  error: string | null;
  loadingStep: string;
}

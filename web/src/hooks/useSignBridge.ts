import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  AppSettings,
  ConversationEntry,
  CustomSignTemplate,
  HolisticFrame,
  ModelStatus,
  MotionState,
  PredictionCandidate,
  SentenceToken,
  TrackingDiagnostics,
} from '../types/sign';
import type { SampleClipMeta } from '../components/SentenceTray';
import {
  loadCustomSigns,
  loadStoredSettings,
  saveCustomSigns,
  saveStoredSettings,
} from '../engine/customSignStore';
import { flatFloatToMatrix } from '../engine/dtwMatcher';
import { cleanGlossSequenceOffline, polishWithGeminiIfConfigured } from '../engine/grammarEngine';
import { DEFAULT_MOTION_GATE_CONFIG, MotionStabilityGate } from '../engine/motionGate';
import {
  createListenerCaptionsController,
  listEnglishVoices,
  speakText,
  type SpeechRecognizerController,
  type VoiceOption,
} from '../engine/speechEngine';
import { extractFrameFeatures, FEATURE_DIM, resampleFeatureSequence, SEQ_LEN } from '../vision/featureNormalizer';
import {
  computeFramingDiagnostics,
  drawHolisticOverlay,
  HolisticTracker,
} from '../vision/holisticTracker';
import { SignOnnxEngine } from '../vision/onnxClassifier';
import {
  clearCloudTurns,
  fetchCloudHealth,
  loadCloudTurns,
  saveCloudTurn,
  type CloudStatus,
} from '../engine/cloudSync';

interface LoadedSampleClip extends SampleClipMeta {
  frames: HolisticFrame[];
}

const DEFAULT_SETTINGS: AppSettings = {
  activePack: 'BOTH',
  speechEnabled: true,
  speechRate: 0.98,
  speechPitch: 1.0,
  voiceURI: '',
  geminiApiKey: '',
  showSkeleton: true,
  confidenceThreshold: 0.56,
  stabilityFrames: 3,
  cooldownMs: 1100,
  listenerFlip: false,
  speechLang: 'en-IN',
};

export function useSignBridge() {
  const [settings, setSettings] = useState<AppSettings>(() => loadStoredSettings(DEFAULT_SETTINGS));
  const [customSigns, setCustomSigns] = useState<CustomSignTemplate[]>(() => loadCustomSigns());
  const [tokens, setTokens] = useState<SentenceToken[]>([]);
  const [lastSpokenSentence, setLastSpokenSentence] = useState('');
  const [geminiPolishedDraft, setGeminiPolishedDraft] = useState<string | null>(null);
  const [history, setHistory] = useState<ConversationEntry[]>([]);
  const [cloudStatus, setCloudStatus] = useState<CloudStatus>({
    connected: false,
    turnsCount: 0,
    packsCount: 0,
  });
  const [voices, setVoices] = useState<VoiceOption[]>([]);

  const refreshCloudStatus = useCallback(() => {
    void fetchCloudHealth().then((status) => {
      setCloudStatus(status);
    });
  }, []);

  const appendTurn = useCallback((entry: ConversationEntry) => {
    setHistory((prev) => [...prev, entry]);
    void saveCloudTurn(entry).then((saved) => {
      if (saved) {
        setCloudStatus((prev) => ({
          ...prev,
          connected: true,
          turnsCount: prev.turnsCount + 1,
        }));
      }
    });
  }, []);

  const clearHistory = useCallback(() => {
    setHistory([]);
    void clearCloudTurns().then((cleared) => {
      if (cleared) {
        setCloudStatus((prev) => ({ ...prev, connected: true, turnsCount: 0 }));
      }
    });
  }, []);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [motionState, setMotionState] = useState<MotionState>('IDLE');
  const [liveCandidate, setLiveCandidate] = useState<PredictionCandidate | null>(null);
  const [alternatives, setAlternatives] = useState<PredictionCandidate[]>([]);
  const [diagnostics, setDiagnostics] = useState<TrackingDiagnostics>({
    handsVisible: 0,
    lightingScore: 75,
    framingStatus: 'good',
    fps: 0,
    motionEnergy: 0,
  });

  const [modelStatus, setModelStatus] = useState<ModelStatus>({
    holisticReady: false,
    islCoreReady: false,
    islIncludeReady: false,
    aslReady: false,
    backend: 'wasm',
    error: null,
    loadingStep: 'Loading local sign language models...',
  });

  const [vocab, setVocab] = useState<{ isl: string[]; asl: string[] }>({ isl: [], asl: [] });
  const [sampleClips, setSampleClips] = useState<LoadedSampleClip[]>([]);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);

  const [isListening, setIsListening] = useState(false);
  const [micSupported, setMicSupported] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [interimCaption, setInterimCaption] = useState('');

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const sampleTimerRef = useRef<number | null>(null);

  const trackerRef = useRef(new HolisticTracker());
  const onnxRef = useRef(new SignOnnxEngine());
  const gateRef = useRef(new MotionStabilityGate({ ...DEFAULT_MOTION_GATE_CONFIG }));
  const frameWindowRef = useRef<HolisticFrame[]>([]);
  const lastInferTimeRef = useRef(0);
  const inferBusyRef = useRef(false);
  const lastTopCandidateRef = useRef<PredictionCandidate | null>(null);
  const fpsCounterRef = useRef({ frames: 0, lastReset: performance.now(), fps: 0 });
  const customTakeFramesRef = useRef<Float32Array[] | null>(null);
  const speechCtrlRef = useRef<SpeechRecognizerController | null>(null);

  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const customSignsRef = useRef(customSigns);
  customSignsRef.current = customSigns;

  useEffect(() => {
    saveStoredSettings(settings);
    gateRef.current.updateConfig({
      minConfidence: settings.confidenceThreshold,
      stabilityFrames: settings.stabilityFrames,
      cooldownMs: settings.cooldownMs,
    });
  }, [settings]);

  useEffect(() => {
    saveCustomSigns(customSigns);
  }, [customSigns]);

  // Compute live English preview from active draft tokens; retain lastSpokenSentence after committing.
  const naturalSentence = useMemo(() => {
    if (tokens.length > 0) {
      return geminiPolishedDraft ?? cleanGlossSequenceOffline(tokens.map((t) => t.displayWord), settings.activePack);
    }
    return lastSpokenSentence;
  }, [tokens, geminiPolishedDraft, settings.activePack, lastSpokenSentence]);

  useEffect(() => {
    setGeminiPolishedDraft(null);
  }, [tokens]);

  // Initialize ONNX models, voices, SpeechRecognition, and real validation sample clips.
  useEffect(() => {
    let mounted = true;
    void onnxRef.current.init((step) => {
      if (mounted) setModelStatus((prev) => ({ ...prev, loadingStep: step }));
    }).then((status) => {
      if (!mounted) return;
      setModelStatus((prev) => ({ ...status, holisticReady: prev.holisticReady }));
      setVocab(onnxRef.current.getVocabularyByLanguage());
    });

    fetch('/samples/real_isl_samples.json')
      .then((r) => (r.ok ? (r.json() as Promise<LoadedSampleClip[]>) : ([] as LoadedSampleClip[])))
      .then((list) => {
        if (mounted && Array.isArray(list)) setSampleClips(list);
      })
      .catch(() => {});

    void fetchCloudHealth().then((status) => {
      if (mounted) setCloudStatus(status);
    });
    void loadCloudTurns().then((remoteTurns) => {
      if (mounted && remoteTurns && remoteTurns.length > 0) {
        setHistory((prev) => (prev.length === 0 ? remoteTurns : prev));
      }
    });

    const refreshVoices = () => setVoices(listEnglishVoices());
    refreshVoices();
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.onvoiceschanged = refreshVoices;
    }

    const ctrl = createListenerCaptionsController({
      lang: settings.speechLang,
      onInterim: (txt) => setInterimCaption(txt),
      onFinal: (txt) => {
        setInterimCaption('');
        appendTurn({
          id: `l_${Date.now()}`,
          role: 'listener',
          text: txt,
          timestamp: Date.now(),
        });
      },
      onError: (err) => setMicError(err),
      onStateChange: (active) => setIsListening(active),
    });
    speechCtrlRef.current = ctrl;
    setMicSupported(ctrl.isSupported);

    return () => {
      mounted = false;
      ctrl.stop();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      if (sampleTimerRef.current) clearInterval(sampleTimerRef.current);
    };
  }, [settings.speechLang]);

  const appendRecognizedToken = useCallback((candidate: PredictionCandidate) => {
    setTokens((prev) => [
      ...prev,
      {
        id: `tok_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        rawGloss: candidate.gloss,
        displayWord: candidate.displayLabel,
        source: candidate.source,
        confidence: candidate.confidence,
        language: candidate.language,
        timestamp: Date.now(),
      },
    ]);
  }, []);

  const processHolisticFrame = useCallback(
    async (frame: HolisticFrame, mirrorOverlay: boolean, lightScore = 78) => {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (canvas) {
        const targetW = video && video.videoWidth > 0 ? video.videoWidth : 640;
        const targetH = video && video.videoHeight > 0 ? video.videoHeight : 400;
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          if (settingsRef.current.showSkeleton) {
            drawHolisticOverlay(ctx, canvas.width, canvas.height, frame, mirrorOverlay);
          } else {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        }
      }

      const vec = extractFrameFeatures(frame);
      if (customTakeFramesRef.current) {
        customTakeFramesRef.current.push(vec);
      }

      const win = frameWindowRef.current;
      win.push(frame);
      if (win.length > 44) win.shift();

      fpsCounterRef.current.frames += 1;
      const now = performance.now();
      if (now - fpsCounterRef.current.lastReset >= 1000) {
        fpsCounterRef.current.fps = fpsCounterRef.current.frames;
        fpsCounterRef.current.frames = 0;
        fpsCounterRef.current.lastReset = now;
      }

      const handsVisible = (frame.leftHand.length >= 21 ? 1 : 0) + (frame.rightHand.length >= 21 ? 1 : 0);

      if (!inferBusyRef.current && now - lastInferTimeRef.current >= 110 && win.length >= 6) {
        inferBusyRef.current = true;
        lastInferTimeRef.current = now;
        try {
          const result = await onnxRef.current.classifyWindow(
            win.slice(-40),
            settingsRef.current.activePack,
            customSignsRef.current
          );
          lastTopCandidateRef.current = result.top;
          setLiveCandidate(result.top);
          setAlternatives(result.alternatives);
        } finally {
          inferBusyRef.current = false;
        }
      }

      const gateRes = gateRef.current.step(
        vec,
        handsVisible,
        Date.now(),
        lastTopCandidateRef.current
      );
      setMotionState(gateRes.state);
      setDiagnostics(
        computeFramingDiagnostics(frame, lightScore, fpsCounterRef.current.fps, gateRes.motionEnergy)
      );
      if (gateRes.emitted) {
        appendRecognizedToken(gateRes.emitted);
        lastTopCandidateRef.current = null;
      }
    },
    [appendRecognizedToken]
  );

  const stopSamplePlayback = useCallback(() => {
    if (sampleTimerRef.current) {
      clearInterval(sampleTimerRef.current);
      sampleTimerRef.current = null;
    }
    setActiveSampleId(null);
  }, []);

  const stopCamera = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraActive(false);
    setLiveCandidate(null);
    setAlternatives([]);
    gateRef.current.reset();
    setMotionState('IDLE');
  }, []);

  const startCamera = useCallback(async () => {
    stopSamplePlayback();
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('This browser cannot open cameras directly. Please use Chrome or Edge on HTTPS/localhost.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 600 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      await trackerRef.current.init((msg) => setModelStatus((prev) => ({ ...prev, loadingStep: msg })));
      setModelStatus((prev) => ({ ...prev, holisticReady: true }));

      const video = videoRef.current;
      if (!video) return;
      video.srcObject = stream;
      await video.play();
      setCameraActive(true);
      frameWindowRef.current = [];
      lastTopCandidateRef.current = null;
      gateRef.current.reset();
      setMotionState('IDLE');

      let lastVideoTime = -1;
      const tick = () => {
        if (!streamRef.current || !videoRef.current) return;
        const vid = videoRef.current;
        if (vid.currentTime !== lastVideoTime && vid.readyState >= 2) {
          lastVideoTime = vid.currentTime;
          const holistic = trackerRef.current.detectVideo(vid, performance.now());
          if (holistic) {
            const light = trackerRef.current.estimateLightingScore(vid);
            void processHolisticFrame(holistic, true, light);
          }
        }
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Camera permission was blocked.';
      setCameraError(
        `Camera access failed (${msg}). Allow webcam access in your browser address bar, or test using the sample clips below.`
      );
      stopCamera();
    }
  }, [processHolisticFrame, stopCamera, stopSamplePlayback]);

  const playSampleClip = useCallback(
    (sampleId: string) => {
      const clip = sampleClips.find((c) => c.id === sampleId);
      if (!clip || clip.frames.length === 0) return;
      if (cameraActive) stopCamera();
      stopSamplePlayback();

      frameWindowRef.current = [];
      lastTopCandidateRef.current = null;
      gateRef.current.reset();
      setMotionState('IDLE');
      setActiveSampleId(sampleId);
      let idx = 0;

      // Feed sample frames twice cleanly through ONNX + MotionGate so both skeleton & prediction settle
      sampleTimerRef.current = window.setInterval(() => {
        const frame = clip.frames[idx % clip.frames.length]!;
        void processHolisticFrame(frame, false, 84);
        idx += 1;
        if (idx >= clip.frames.length * 2) {
          stopSamplePlayback();
        }
      }, 45);
    },
    [cameraActive, processHolisticFrame, sampleClips, stopCamera, stopSamplePlayback]
  );

  const speakAndCommitSentence = useCallback(async () => {
    if (tokens.length === 0) return;
    const raw = tokens.map((t) => t.displayWord);
    const offline = cleanGlossSequenceOffline(raw, settings.activePack);
    const polished = await polishWithGeminiIfConfigured(raw, offline, settings.geminiApiKey);
    setLastSpokenSentence(polished);

    if (settings.speechEnabled) {
      speakText(polished, {
        rate: settings.speechRate,
        pitch: settings.speechPitch,
        voiceURI: settings.voiceURI,
      });
    }

    appendTurn({
      id: `s_${Date.now()}`,
      role: 'signer',
      rawGlosses: raw.join(' · '),
      text: polished,
      timestamp: Date.now(),
      pack: settings.activePack,
    });
    setTokens([]);
  }, [appendTurn, settings, tokens]);

  const triggerQuickPhrase = useCallback(
    (phrase: string) => {
      setLastSpokenSentence(phrase);
      if (settings.speechEnabled) {
        speakText(phrase, {
          rate: settings.speechRate,
          pitch: settings.speechPitch,
          voiceURI: settings.voiceURI,
        });
      }
      appendTurn({
        id: `q_${Date.now()}`,
        role: 'signer',
        text: phrase,
        timestamp: Date.now(),
        pack: settings.activePack,
      });
    },
    [appendTurn, settings]
  );

  const recordSingleTake = useCallback(async (onProgress: (pct: number) => void): Promise<number[][]> => {
    customTakeFramesRef.current = [];
    const totalMs = 1350;
    const started = performance.now();

    while (performance.now() - started < totalMs) {
      const pct = Math.min(100, Math.round(((performance.now() - started) / totalMs) * 100));
      onProgress(pct);
      await new Promise((r) => setTimeout(r, 60));
    }
    onProgress(100);

    const captured = customTakeFramesRef.current ?? [];
    customTakeFramesRef.current = null;
    const resampled = resampleFeatureSequence(
      captured.length > 0 ? captured : [new Float32Array(FEATURE_DIM)],
      SEQ_LEN,
      FEATURE_DIM
    );
    return flatFloatToMatrix(resampled, SEQ_LEN, FEATURE_DIM);
  }, []);

  const toggleListening = useCallback(() => {
    setMicError(null);
    if (!speechCtrlRef.current?.isSupported) {
      setMicError('Live speech captions require Chrome or Edge.');
      return;
    }
    if (isListening) speechCtrlRef.current.stop();
    else speechCtrlRef.current.start();
  }, [isListening]);

  const submitListenerText = useCallback(
    (text: string) => {
      appendTurn({ id: `l_${Date.now()}`, role: 'listener', text, timestamp: Date.now() });
    },
    [appendTurn]
  );

  const activeSampleMeta = useMemo(
    () => sampleClips.find((s) => s.id === activeSampleId)?.label ?? null,
    [sampleClips, activeSampleId]
  );

  return {
    settings,
    setSettings,
    customSigns,
    setCustomSigns,
    tokens,
    setTokens,
    naturalSentence,
    history,
    setHistory,
    clearHistory,
    cloudStatus,
    refreshCloudStatus,
    voices,
    cameraActive,
    cameraError,
    motionState,
    liveCandidate,
    alternatives,
    diagnostics,
    modelStatus,
    vocab,
    sampleClips,
    activeSampleId,
    activeSampleMeta,
    isListening,
    micSupported,
    micError,
    interimCaption,
    videoRef,
    canvasRef,
    startCamera,
    stopCamera,
    playSampleClip,
    speakAndCommitSentence,
    triggerQuickPhrase,
    recordSingleTake,
    toggleListening,
    submitListenerText,
  };
}

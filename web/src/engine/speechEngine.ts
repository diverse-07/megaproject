export interface VoiceOption {
  voiceURI: string;
  name: string;
  lang: string;
}

export function listEnglishVoices(): VoiceOption[] {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return [];
  return window.speechSynthesis
    .getVoices()
    .filter((v) => v.lang.toLowerCase().startsWith('en'))
    .map((v) => ({
      voiceURI: v.voiceURI,
      name: v.name,
      lang: v.lang,
    }));
}

export function speakText(
  text: string,
  options: { rate?: number; pitch?: number; voiceURI?: string } = {}
): void {
  const clean = text.trim();
  if (!clean || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(clean);
  utter.rate = options.rate ?? 0.98;
  utter.pitch = options.pitch ?? 1.0;
  utter.lang = 'en-IN';

  if (options.voiceURI) {
    const match = window.speechSynthesis.getVoices().find((v) => v.voiceURI === options.voiceURI);
    if (match) utter.voice = match;
  }
  window.speechSynthesis.speak(utter);
}

export interface SpeechRecognizerController {
  isSupported: boolean;
  start: () => void;
  stop: () => void;
}

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

export function createListenerCaptionsController(callbacks: {
  lang?: string;
  onInterim: (text: string) => void;
  onFinal: (text: string) => void;
  onError: (msg: string) => void;
  onStateChange: (active: boolean) => void;
}): SpeechRecognizerController {
  if (typeof window === 'undefined') {
    return { isSupported: false, start: () => {}, stop: () => {} };
  }

  const w = window as unknown as {
    SpeechRecognition?: new () => SpeechRecognitionLike;
    webkitSpeechRecognition?: new () => SpeechRecognitionLike;
  };
  const Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
  if (!Ctor) {
    return { isSupported: false, start: () => {}, stop: () => {} };
  }

  let recognition: SpeechRecognitionLike | null = null;
  let desiredActive = false;

  const start = () => {
    desiredActive = true;
    try {
      recognition = new Ctor();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = callbacks.lang ?? 'en-IN';
      recognition.onresult = (ev) => {
        let interim = '';
        for (let i = ev.resultIndex; i < ev.results.length; i += 1) {
          const res = ev.results[i];
          if (!res) continue;
          const txt = res[0].transcript.trim();
          if (res.isFinal) {
            if (txt) callbacks.onFinal(txt);
            callbacks.onInterim('');
          } else {
            interim += (interim ? ' ' : '') + txt;
          }
        }
        if (interim) callbacks.onInterim(interim);
      };
      recognition.onerror = (ev) => {
        if (ev.error === 'not-allowed' || ev.error === 'service-not-allowed') {
          desiredActive = false;
          callbacks.onError('Microphone permission blocked. Allow mic access or type below.');
        } else if (ev.error !== 'no-speech' && ev.error !== 'aborted') {
          callbacks.onError(`Speech caption issue (${ev.error}). You can also type below.`);
        }
      };
      recognition.onend = () => {
        if (desiredActive) {
          try {
            recognition?.start();
          } catch {
            desiredActive = false;
            callbacks.onStateChange(false);
          }
        } else {
          callbacks.onStateChange(false);
        }
      };
      recognition.start();
      callbacks.onStateChange(true);
    } catch {
      desiredActive = false;
      callbacks.onError('Speech captions could not start here. Use typed reply below.');
      callbacks.onStateChange(false);
    }
  };

  const stop = () => {
    desiredActive = false;
    try {
      recognition?.stop();
    } catch {
      // ignore
    }
    callbacks.onStateChange(false);
  };

  return { isSupported: true, start, stop };
}

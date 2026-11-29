import type { SignLanguagePack } from '../types/sign';

const LABEL_ALIASES: Record<string, string> = {
  thank_you: 'thank you',
  thankyou: 'thank you',
  goodmorning: 'good morning',
  goodafternoon: 'good afternoon',
  goodevening: 'good evening',
  goodnight: 'good night',
  howareyou: 'how are you',
  biglarge: 'big',
  smalllittle: 'small',
  storeorshop: 'shop',
  streetorroad: 'street',
  trainticket: 'train ticket',
  trainstation: 'train station',
  youplural: 'you all',
  exmonsoon: 'monsoon',
  raceethnicity: 'culture',
  secondnumber: 'second',
};

const WH_WORDS = new Set(['what', 'where', 'who', 'why', 'when', 'how']);
const TIME_MARKERS = new Set([
  'today',
  'tomorrow',
  'yesterday',
  'now',
  'morning',
  'afternoon',
  'evening',
  'night',
  'monday',
  'tuesday',
  'wednesday',
  'thursday',
  'friday',
  'saturday',
  'sunday',
]);
const NOUNS_NEEDING_ARTICLE = new Set([
  'doctor',
  'hospital',
  'teacher',
  'student',
  'book',
  'pen',
  'car',
  'bus',
  'train',
  'house',
  'phone',
  'cellphone',
  'computer',
  'laptop',
  'apple',
  'job',
  'key',
  'friend',
  'family',
]);
const ADJECTIVES_AFTER_BE = new Set([
  'happy',
  'sad',
  'angry',
  'sick',
  'tired',
  'hungry',
  'thirsty',
  'good',
  'bad',
  'fine',
  'ready',
  'afraid',
  'healthy',
  'cold',
  'hot',
  'sorry',
]);

export function humanizeGloss(gloss: string): string {
  const key = gloss.trim().toLowerCase();
  if (LABEL_ALIASES[key]) return LABEL_ALIASES[key]!;
  return key.replace(/_/g, ' ');
}

function collapseConsecutiveDuplicates(words: string[]): string[] {
  const out: string[] = [];
  for (const w of words) {
    const clean = w.trim();
    if (!clean) continue;
    const prev = out[out.length - 1];
    if (prev && prev.toLowerCase() === clean.toLowerCase()) continue;
    out.push(clean);
  }
  return out;
}

function mergeFingerspellingLetters(words: string[]): string[] {
  const merged: string[] = [];
  let letterRun = '';
  for (const w of words) {
    if (w.length === 1 && /^[a-z]$/i.test(w)) {
      letterRun += w.toUpperCase();
    } else {
      if (letterRun) {
        merged.push(letterRun);
        letterRun = '';
      }
      merged.push(w);
    }
  }
  if (letterRun) merged.push(letterRun);
  return merged;
}

/**
 * Deterministic, zero-latency local English naturalizer respecting ISL SOV / ASL Topic-Comment rules.
 * Mirrors linguistic findings documented in chetx27/ishaara-isl (Time-first, SOV, Copula omission, Wh-final).
 */
export function cleanGlossSequenceOffline(
  rawTokens: string[],
  _pack: SignLanguagePack = 'BOTH'
): string {
  const normalized = mergeFingerspellingLetters(
    collapseConsecutiveDuplicates(rawTokens.map(humanizeGloss))
  );
  if (normalized.length === 0) return '';

  // Single greeting / exclamation fast-paths
  if (normalized.length === 1) {
    const w = normalized[0]!;
    const lower = w.toLowerCase();
    if (lower === 'help') return 'Please help me.';
    if (lower === 'thank you') return 'Thank you!';
    if (lower === 'sorry') return 'I am sorry.';
    if (lower === 'how are you') return 'How are you?';
    return w.charAt(0).toUpperCase() + w.slice(1);
  }

  let tokens = [...normalized];
  let prefix = '';

  // 1. Time marker fronted (TOMORROW I MARKET GO -> Tomorrow, ...)
  if (tokens.length > 2 && TIME_MARKERS.has(tokens[0]!.toLowerCase())) {
    const t = tokens.shift()!;
    prefix = `${t.charAt(0).toUpperCase() + t.slice(1)}, `;
  }

  const lastLower = tokens[tokens.length - 1]!.toLowerCase();
  const hasNegEnd = tokens.length >= 2 && (lastLower === 'no' || lastLower === 'not');
  const hasWhEnd = WH_WORDS.has(lastLower);
  const firstLower = tokens[0]!.toLowerCase();

  // 2. ISL Wh-final question reorder: "YOUR NAME WHAT" -> "What is your name?"
  if (hasWhEnd && tokens.length >= 2 && tokens.length <= 5) {
    const wh = tokens.pop()!;
    const body = tokens.join(' ').replace(/\bi\b/gi, 'I');
    if (body === 'you' || body === 'your name' || body === 'name' || body === 'time') {
      const capWh = wh.charAt(0).toUpperCase() + wh.slice(1);
      return `${prefix}${capWh} is ${body === 'you' ? 'it' : body}?`;
    }
    const capWh = wh.charAt(0).toUpperCase() + wh.slice(1);
    return `${prefix}${capWh} ${body}?`;
  }

  // 3. Clause-final negation: "I KNOW NOT" -> "I do not know."
  if (hasNegEnd) {
    tokens.pop();
    if (firstLower === 'i' && tokens.length >= 2) {
      return `${prefix}I do not ${tokens.slice(1).join(' ')}.`;
    }
    if (firstLower === 'you' && tokens.length >= 2) {
      return `${prefix}You do not ${tokens.slice(1).join(' ')}.`;
    }
  }

  // 4. SOV -> SVO swap for 3-token Pronoun + Object + Action clauses ("I WATER WANT" -> "I want water.")
  if (
    tokens.length === 3 &&
    (firstLower === 'i' || firstLower === 'we' || firstLower === 'you' || firstLower === 'he' || firstLower === 'she')
  ) {
    const subj = firstLower === 'i' ? 'I' : firstLower;
    const mid = tokens[1]!.toLowerCase();
    const end = tokens[2]!.toLowerCase();
    const COMMON_VERBS = new Set([
      'want',
      'need',
      'like',
      'love',
      'eat',
      'drink',
      'help',
      'know',
      'understand',
      'see',
      'hear',
      'give',
      'take',
      'go',
      'come',
      'read',
      'write',
      'buy',
      'call',
    ]);
    if (COMMON_VERBS.has(end) && !COMMON_VERBS.has(mid)) {
      const PLACE_NOUNS = new Set(['market', 'home', 'hospital', 'school', 'office', 'bank', 'park', 'city']);
      const obj =
        end === 'go' && PLACE_NOUNS.has(mid)
          ? `to ${mid === 'home' ? 'home' : mid}`
          : NOUNS_NEEDING_ARTICLE.has(mid)
            ? `a ${mid}`
            : mid;
      const sentence = `${subj} ${end} ${obj}`.replace('go to home', 'go home');
      return `${prefix}${sentence.charAt(0).toUpperCase() + sentence.slice(1)}.`;
    }
  }

  // 5. Missing copula restoration: "I HAPPY" -> "I am happy."
  if (tokens.length === 2) {
    const a = tokens[0]!.toLowerCase();
    const b = tokens[1]!.toLowerCase();
    if (a === 'i' && ADJECTIVES_AFTER_BE.has(b)) {
      return `${prefix}I am ${b}.`;
    }
    if ((a === 'he' || a === 'she' || a === 'it') && ADJECTIVES_AFTER_BE.has(b)) {
      return `${prefix}${a.charAt(0).toUpperCase() + a.slice(1)} is ${b}.`;
    }
    if ((a === 'we' || a === 'you' || a === 'they') && ADJECTIVES_AFTER_BE.has(b)) {
      return `${prefix}${a.charAt(0).toUpperCase() + a.slice(1)} are ${b}.`;
    }
    if ((a === 'need' || a === 'want') && NOUNS_NEEDING_ARTICLE.has(b)) {
      return `${prefix}I ${a} a ${b}.`;
    }
    if (a === 'need' || a === 'want') {
      return `${prefix}I ${a} ${b}.`;
    }
  }

  const joined = tokens
    .map((t) => (t.toLowerCase() === 'i' ? 'I' : t))
    .join(' ');
  const finalText = `${prefix}${joined.charAt(0).toUpperCase() + joined.slice(1)}`;
  return /[.!?]$/.test(finalText) ? finalText : `${finalText}.`;
}

/**
 * Optional online Gemini neural grammar polish (called only if user configured an API key & online).
 */
export async function polishWithGeminiIfConfigured(
  rawTokens: string[],
  offlineSentence: string,
  apiKey: string
): Promise<string> {
  const key = apiKey.trim();
  if (!key || rawTokens.length < 2 || (typeof navigator !== 'undefined' && !navigator.onLine)) {
    return offlineSentence;
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 3500);
  try {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=${encodeURIComponent(key)}`;
    const res = await fetch(url, {
      method: 'POST',
      signal: controller.signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [
          {
            parts: [
              {
                text:
                  `Convert this sequence of sign-language glosses into ONE short, polite, natural spoken English sentence without adding invented facts or explanations.\nGlosses: ${rawTokens.join(' ')}\nDraft: ${offlineSentence}\nNatural English:`,
              },
            ],
          },
        ],
        generationConfig: { temperature: 0.1, maxOutputTokens: 48 },
      }),
    });
    if (!res.ok) return offlineSentence;
    const data = (await res.json()) as {
      candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
    };
    const text = data.candidates?.[0]?.content?.parts?.[0]?.text?.trim();
    return text && text.length > 0 && text.length < 220 ? text : offlineSentence;
  } catch {
    return offlineSentence;
  } finally {
    clearTimeout(timeout);
  }
}

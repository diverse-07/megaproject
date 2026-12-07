# SignBridge Annotated File Map (`ml/` and `web/`)

Every file in this repository has a focused responsibility. Below is a complete map of the Python ML pipeline, datasets/models, and browser web application.

---

## Root & Documentation

- [README.md](../README.md) — Project overview, Mermaid pipeline diagram, model metrics table, quickstart, and shortcuts.
- [LICENSE](../LICENSE) & [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) — Project MIT code license, code-vs-weight `CC-BY-SA-4.0` notice, and pinned upstream commit SHAs.
- [docs/HOW_IT_WORKS_PLAIN_ENGLISH.md](../docs/HOW_IT_WORKS_PLAIN_ENGLISH.md) — Plain-English explanation without technical jargon.
- [docs/ARCHITECTURE_AND_ML.md](../docs/ARCHITECTURE_AND_ML.md) — Mathematical & deep learning engineering reference.
- [docs/FILE_GUIDE.md](../docs/FILE_GUIDE.md) — This file-by-file map.
- [.gitignore](../.gitignore) — Ignores `web/node_modules/`, `web/dist/`, `__pycache__/`, and OS/env temp files while preserving source, docs, models, WASM runtimes, and compact landmark clips.

---

## Python ML Training, Dataset Harvesting & ONNX Export (`ml/`)

- [ml/requirements.txt](../ml/requirements.txt) — Python dependencies (`torch`, `onnx`, `onnxruntime`, `pose-format`, `scikit-learn`, `pandas`, `pyarrow`, `numpy`).
- [ml/pose_reader.py](../ml/pose_reader.py) — Decodes `.pose-mediapipe.pose` binary streams using `pose-format` into `[0, 1]`-normalized `pose`, `left_hand`, `right_hand`, and `face` sequences.
- [ml/features.py](../ml/features.py) — Computes the `156`-dim camera-invariant Holistic feature vector + `40`-frame linear temporal resampler + virtual `1920×1080` shoulder-aligned canvas adapter (`134`-dim) for `INCLUDE-263`.
- [ml/model.py](../ml/model.py) — Defines **`SignBridgeNet`** (velocity deltas + temporal Conv1d `k=3,5` + 2-layer BiGRU + 1-layer TransformerEncoder + Attention/Max pooling + L2 embedding head).
- [ml/harvest_bridgeconn_isl.py](../ml/harvest_bridgeconn_isl.py) — Streams all 7 shards of `bridgeconn/sign-dictionary-isl` over HTTPS without saving `.mp4` videos to disk, extracting everyday ISL lemmas into `ml/data/bridgeconn_isl/`.
- [ml/train_signbridge.py](../ml/train_signbridge.py) — Enforces clip-ID stratified train/val split before augmentation, trains `SignBridgeNet`, exports `signbridge_core.onnx`, logs validation Top-1/Top-3/Macro-F1 metrics, and verifies PyTorch↔ONNX parity.
- [ml/export_include263_onnx.py](../ml/export_include263_onnx.py) — Loads `AI4Bharat/INCLUDE` (`augs_transformer.pth`) and exports `isl_include263.onnx` (`263` classes) + parity verification.
- [ml/export_asl_onnx.py](../ml/export_asl_onnx.py) — Loads `namratha2412/asl-improved-recognition` (`best_model.pth`) and exports `asl_77.onnx` (`77` classes) + parity verification.
- [ml/export_sample_clips.py](../ml/export_sample_clips.py) — Exports `5` held-out validation `.npz` clips (`help`, `good`, `hear`, `happy`, `friend`) into `web/public/samples/real_isl_samples.json` for camera-free browser verification.
- [ml/export_starter_signpack.py](../ml/export_starter_signpack.py) — Bundles `16` everyday harvested ISL words (`water`, `food`, `mother`, `please`, `thank`, `yes`, etc.) into `web/public/samples/starter_isl.signpack.json`.
- [ml/tests/test_ml_pipeline.py](../ml/tests/test_ml_pipeline.py) — Unit tests verifying scale/translation invariance, `SignBridgeNet` L2 embedding geometry, and valid ONNX inference across all 3 models.
- `ml/downloads/` — Downloaded upstream checkpoints (`include263_transformer.pth`, `include_263_label_map.json`, `asl_best_model.pth`, `asl_label_encoder_classes.npy`, `asl_model_config.json`).
- `ml/data/bridgeconn_isl/` — `254` compressed Holistic `.npz` clips + `manifest.json`.
- `ml/artifacts/` — Exported `.onnx` models and `*_meta.json` model cards.

---

## Browser Web Application (`web/`)

- [web/package.json](../web/package.json), [web/vite.config.ts](../web/vite.config.ts), [web/wrangler.jsonc](../web/wrangler.jsonc), [web/schema.sql](../web/schema.sql), & [web/tsconfig.json](../web/tsconfig.json) — Strict TypeScript (`tsc --noEmit`), Cloudflare Vite plugin + Worker bindings, D1 schema (`sessions`, `conversation_turns`, `custom_sign_packs`), Vitest test setup, and preview server (`port 4174`).
- [web/src/worker/index.ts](../web/src/worker/index.ts) — Hono Cloudflare Worker API (`/api/health`, `/api/sessions/:sessionId/turns`, `/api/signpacks`, `/api/signpacks/:code`) backed by Cloudflare D1 (`signbridge-db`).
- [web/src/engine/cloudSync.ts](../web/src/engine/cloudSync.ts) — Fault-tolerant client API helpers syncing conversation transcripts and 6-character D1 custom sign share codes with graceful offline fallback.
- [web/src/components/ui/Primitives.tsx](../web/src/components/ui/Primitives.tsx) — Accessible `Button`, `Badge`, and `ModalDialog` primitives (`shadcn/ui` MIT conventions).
- [web/scripts/sync-runtime.mjs](../web/scripts/sync-runtime.mjs) — Copies MediaPipe WASM, ONNX Runtime Web WASM, and `ml/artifacts/*.onnx` into `web/public/` so everything loads locally with zero CDN requirement.
- [web/src/types/sign.ts](../web/src/types/sign.ts) — Shared TypeScript interfaces (`HolisticFrame`, `PredictionCandidate`, `SentenceToken`, `CustomSignTemplate`, `TrackingDiagnostics`, `AppSettings`).
- [web/src/vision/featureNormalizer.ts](../web/src/vision/featureNormalizer.ts) — Browser mirror of `ml/features.py` (156-dim features + ASL wrist-normalized projection + INCLUDE virtual canvas adapter).
- [web/src/vision/holisticTracker.ts](../web/src/vision/holisticTracker.ts) — Initializes `HolisticLandmarker` (GPU with automatic CPU fallback), draws dual-color hand/pose skeleton overlays, and calculates lighting & framing diagnostics.
- [web/src/vision/onnxClassifier.ts](../web/src/vision/onnxClassifier.ts) — Loads `signbridge_core.onnx`, `isl_include263.onnx`, and `asl_77.onnx` in ONNX Runtime Web, merges Custom DTW priorities with neural logits per selected language mode (`ISL`, `ASL`, `BOTH`).
- [web/src/engine/motionGate.ts](../web/src/engine/motionGate.ts) — Finite-state stability gate (`IDLE -> SIGNING -> COOLDOWN`) eliminating duplicate word spam.
- [web/src/engine/dtwMatcher.ts](../web/src/engine/dtwMatcher.ts) — Sakoe-Chiba banded DTW + Cosine Distance matcher, adaptive threshold calibration, similarity conflict guard, and `.signpack.json` serializer.
- [web/src/engine/grammarEngine.ts](../web/src/engine/grammarEngine.ts) — Offline ISL/ASL gloss-to-English naturalizer + optional user-configured Gemini API key refinement.
- [web/src/engine/speechEngine.ts](../web/src/engine/speechEngine.ts) — Web Speech synthesis (voice picker, speed/pitch controls) + Web SpeechRecognition live listener caption controller.
- [web/src/engine/customSignStore.ts](../web/src/engine/customSignStore.ts) — `localStorage` persistence (4-decimal compact rounding) for custom signs and preferences.
- [web/src/engine/__tests__/engine.test.ts](../web/src/engine/__tests__/engine.test.ts) — Vitest unit tests covering feature invariance, ONNX projections, DTW matching/export, anti-spam gating, and grammar transformation.
- [web/src/hooks/useSignBridge.ts](../web/src/hooks/useSignBridge.ts) — Coordinates webcam/sample loop, throttled ONNX inference, 30fps `MotionStabilityGate` stepping, custom 3-take recording, speech synthesis, and two-way conversation history.
- [web/src/components/HeaderBar.tsx](../web/src/components/HeaderBar.tsx) — Top navigation bar (`Conversation Desk`, `Custom Signs`, `Sign Guide`), `ISL | ASL | ISL + ASL` toggle, AI readiness & D1 Cloud sync pills, Settings & Shortcuts buttons.
- [web/src/components/CameraStage.tsx](../web/src/components/CameraStage.tsx) — Mirrored webcam preview + skeleton canvas + FPS/framing HUD + live AI recognition confidence bar.
- [web/src/components/SentenceTray.tsx](../web/src/components/SentenceTray.tsx) — Editable token chips tray, Quick Phrases, Speak/Undo/Clear buttons, and real held-out sample clip triggers.
- [web/src/components/ListenerPanel.tsx](../web/src/components/ListenerPanel.tsx) — High-contrast Spoken Output readout, Flip Screen trigger, Two-Way Live Mic Captions + typed reply fallback, and copyable Conversation Transcript.
- [web/src/components/CustomSignStudio.tsx](../web/src/components/CustomSignStudio.tsx) — Guided 3-take 5-second custom sign recorder, conflict warnings, voice preview, starter pack loader, `.signpack.json` export/import, and D1 share code upload/fetch.
- [web/src/components/SignGuide.tsx](../web/src/components/SignGuide.tsx) — Searchable directory across `377+` supported `ISL`, `ASL`, and `Custom` signs.
- [web/src/components/Modals.tsx](../web/src/components/Modals.tsx) — Full-screen Listener Flip (`180°`) modal, Settings modal, and Keyboard Shortcuts modal.
- [web/src/styles/studio.css](../web/src/styles/studio.css) — High-contrast accessible dark studio styling and responsive desktop/laptop/tablet grid rules.
- [web/src/App.tsx](../web/src/App.tsx) & [web/src/main.tsx](../web/src/main.tsx) — Application shell and global keyboard shortcut wiring.

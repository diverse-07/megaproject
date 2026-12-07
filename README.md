# SignBridge (`megaproject`)

**Real-Time, Two-Way Sign Language Communication Studio for Laptops** — supporting **Indian Sign Language (ISL)**, **American Sign Language (ASL)**, and **5-Second Custom Signs**, translated into **natural spoken English** plus live **speech-to-text captions** so mute/deaf signers and hearing listeners can talk naturally face-to-face.

> **Privacy-First & Local-First:** All webcam skeleton tracking and neural-network sign recognition run inside your browser using **MediaPipe Holistic** + **ONNX Runtime Web (WASM)**. Raw webcam video never leaves your laptop.

---

## Documentation Hub

Start with whichever guide fits your background:

1. [**Plain-English Guide (`docs/HOW_IT_WORKS_PLAIN_ENGLISH.md`)**](docs/HOW_IT_WORKS_PLAIN_ENGLISH.md) — Zero-jargon explanation of every concept, how the camera sees hands, why words don't spam repeatedly, and how 5-second Custom Signs work.
2. [**Technical Architecture & ML Research (`docs/ARCHITECTURE_AND_ML.md`)**](docs/ARCHITECTURE_AND_ML.md) — Deep dive into the 156-dim camera-invariant feature vector, `SignBridgeNet` PyTorch neural architecture, training/validation methodology, ONNX parity checks, `MotionStabilityGate`, and ISL SOV grammar engineering.
3. [**Annotated File Map (`docs/FILE_GUIDE.md`)**](docs/FILE_GUIDE.md) — What every folder and file in `ml/` and `web/` is responsible for.

---

## Core Features

- **Dual Language Support (`ISL`, `ASL`, and `ISL + ASL` Auto Mode):** Switch between Indian Sign Language, American Sign Language (letters `A–Z` + words), or simultaneous recognition.
- **Three Local Neural Networks + Few-Shot DTW Engine:**
  - `SignBridgeNet` (`4.19 MB` ONNX) — custom PyTorch Temporal Conv + 2-Layer BiGRU + Transformer Encoder + Attention Pooling trained on camera-invariant MediaPipe Holistic ISL clips.
  - `AI4Bharat INCLUDE-263` (`14.71 MB` ONNX) — peer-reviewed IIT Madras / AI4Bharat 263-class ISL Transformer.
  - `ASL-77` (`12.44 MB` ONNX) — 77-class ASL CNN + BiLSTM + Attention (`A–Z` + 51 conversation words).
  - **16 Starter ISL Templates + Unlimited 5-Second Custom Signs** — dynamic time warping (DTW) over normalized hand-pose trajectories with conflict detection and `.signpack.json` export/import.
- **Two-Way Conversation Desk:**
  - **Signer → Listener:** Editable Sentence Tray, quick emergency/daily phrase pills, natural English grammar naturalizer (supports ISL Time-first, Subject-Object-Verb, Copula restoration, Clause-final negation, and Wh-questions), Web Speech API voice output (`Space`), and **Flip 180° Listener Display** (`F`).
  - **Listener → Signer:** Live browser microphone Speech-to-Text captions (`M`), full conversation transcript export, and a direct typed-reply box fallback.
- **Privacy-First Vision + Optional Cloudflare D1 Cloud Sync:** Webcam video never leaves your laptop — **MediaPipe Holistic** + **ONNX Runtime Web (WASM)** execute locally in Chrome/Edge, while a lightweight **Cloudflare Workers + Hono + D1 (`signbridge-db`)** backend persists two-way conversation transcripts and generates shareable 6-character codes for custom sign packs.
- **No-Camera Sample Playback:** Click any **Test Real Dataset Clip** (`▶ help`, `▶ good`, `▶ hear`, `▶ happy`, `▶ friend`) to watch real held-out `bridgeconn/sign-dictionary-isl` skeleton landmarks stream live through the ONNX neural engine in Chrome/Edge.

---

## System Pipeline

```mermaid
flowchart LR
    Cam["Laptop Webcam / Real Sample Clip"] --> MP["MediaPipe Holistic Landmarker<br/>(Pose + Left Hand + Right Hand)"]
    MP --> Norm["156-dim Shoulder/Wrist Normalized Features<br/>+ 134-dim INCLUDE Canvas + 126-dim ASL"]
    Norm --> M1["SignBridgeNet ONNX<br/>(37 Core ISL Words)"]
    Norm --> M2["INCLUDE-263 ONNX<br/>(263 ISL Words)"]
    Norm --> M3["ASL-77 ONNX<br/>(A-Z + 51 ASL Words)"]
    Norm --> DTW["Custom Sign DTW Matcher<br/>(User 5s Signs + 16 Starter)"]
    M1 & M2 & M3 & DTW --> Gate["Anti-Spam MotionStabilityGate<br/>(IDLE -> SIGNING -> COOLDOWN)"]
    Gate --> Tray["Editable Sentence Tray"]
    Tray --> Grammar["English Grammar Engine<br/>(Offline Rules + Optional Gemini Key)"]
    Grammar --> Out["Large Listener Screen + Flip 180°<br/>+ Laptop Speaker Voice (TTS)"]
    Mic["Other Person Mic / Typed Input"] --> Captions["Live Two-Way Captions & Transcript"]
```

---

## Models & Datasets Used

| Model Artifact | Source / Architecture | Vocabulary Scope | Verification / Reported Metrics | ONNX Size & Parity |
|---|---|---|---|---|
| `signbridge_core.onnx` | Custom **`SignBridgeNet`** (`ml/model.py`) trained on `bridgeconn/sign-dictionary-isl` (`254` harvested Holistic clips) | `37` core multi-clip ISL signs | **53.7% Top-1**, **61.0% Top-3**, **0.457 Macro-F1** on strict unseen clip-ID val split | `4.19 MB` (`3.34e-06` PyTorch↔ONNX diff) |
| `isl_include263.onnx` | Pretrained **AI4Bharat INCLUDE** Transformer (`AI4Bharat/INCLUDE`) | `263` everyday ISL signs | `81.34%` official INCLUDE checkpoint validation score | `14.71 MB` (`3.81e-06` PyTorch↔ONNX diff) |
| `asl_77.onnx` | Pretrained **`namratha2412/asl-improved-recognition`** (MIT) | `77` ASL classes (`A–Z` + `51` words) | `64.61%` reported validation accuracy | `12.44 MB` (`9.54e-06` PyTorch↔ONNX diff) |
| `starter_isl.signpack.json` | Harvested `bridgeconn/sign-dictionary-isl` templates | `16` everyday ISL essentials (`water`, `food`, `please`, `thank`, `yes`, etc.) | Few-shot Cosine+DTW templates | `4.88 MB` JSON |

*(Full upstream provenance, pinned commit SHAs, and code-vs-weight licenses (`MIT` code, `Apache-2.0` MediaPipe runtime, `CC-BY-SA-4.0` `bridgeconn` data/derivatives) are documented in [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).)*

---

## Quick Start (Run Locally on Your Laptop)

### 1. Start the Web App (Node.js 20+)

```bash
cd web
npm install
npm run build
npm run preview
```

Then open **`http://127.0.0.1:4174/`** in **Google Chrome** or **Microsoft Edge**.

*(All MediaPipe WASM files, ONNX Runtime WASM files, `holistic_landmarker.task`, and `.onnx` models are already synced in `web/public/`. If you retrain models in Python, run `npm run sync-runtime` inside `web/` to copy fresh artifacts from `ml/artifacts/`.)*

### 2. Run Automated Tests

```bash
# Python ML pipeline tests (feature invariance, ONNX inference, SignBridgeNet shape/norms)
python -m unittest discover -s ml/tests -v

# Frontend strict TypeScript check, Vitest unit tests, and Vite production build
cd web
npm run typecheck
npm test
npm run build
```

### 3. Retrain or Re-Export Models (Optional, Python 3.11+)

```bash
pip install -r ml/requirements.txt

# Harvest clean everyday ISL clips from bridgeconn/sign-dictionary-isl shards
python -m ml.harvest_bridgeconn_isl --shards 1 2 3 4 5 6 7 --workers 4

# Train SignBridgeNet with strict clip-ID train/val split and export ONNX
python -m ml.train_signbridge --min-clips 3 --epochs 55

# Export pretrained INCLUDE-263 and ASL-77 checkpoints to ONNX + parity checks
python -m ml.export_include263_onnx
python -m ml.export_asl_onnx
python -m ml.export_sample_clips
python -m ml.export_starter_signpack
```

---

## Keyboard Shortcuts Inside SignBridge

| Key | Action |
|---|---|
| `Space` | Speak complete sentence aloud and commit to conversation log |
| `M` | Start or stop listening to the other person's microphone |
| `Backspace` | Remove the last recognized word from Sentence Tray |
| `C` | Clear the current Sentence Tray |
| `F` | Open full-screen **Flip 180° Listener Display** |
| `?` | Open Keyboard Shortcuts modal |
| `Esc` | Close active modal |

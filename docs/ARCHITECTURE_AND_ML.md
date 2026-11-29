# Technical Architecture & Machine Learning Engineering Reference

This document details the mathematical feature representation, neural architecture, training/validation methodology, ONNX export parity verification, finite-state gesture endpointing, and linguistic post-processing inside SignBridge.

---

## 1. Camera-Invariant 156-Dim Holistic Feature Representation

Implemented identically in Python ([ml/features.py](file:///C:/Users/Harsh/.gemini/antigravity/scratch/signbridge/ml/features.py)) and TypeScript ([web/src/vision/featureNormalizer.ts](file:///C:/Users/Harsh/.gemini/antigravity/scratch/signbridge/web/src/vision/featureNormalizer.ts)):

Given a single frame from MediaPipe Holistic (`pose[33]`, `leftHand[21]`, `rightHand[21]` in normalized image coordinates):

1. **Torso Anchor & Scale:**
   $$\mathbf{c}_{\text{sh}} = \frac{\mathbf{p}_{11} + \mathbf{p}_{12}}{2}, \qquad s_{\text{sh}} = \max(\|\mathbf{p}_{11} - \mathbf{p}_{12}\|_2, 0.08)$$
   where indices `11` and `12` are left and right shoulders.

2. **Per-Hand Articulation + Placement (`63` dims left + `63` dims right = `126` dims):**
   - If a hand is undetected in a frame, all `63` values are strictly zeroed (`0.0`).
   - Otherwise, let $\mathbf{w} = \mathbf{h}_0$ (wrist) and $s_{\text{palm}} = \max(\|\mathbf{h}_9 - \mathbf{h}_0\|_2, 10^{-4})$ (wrist-to-middle-MCP scale):
     - Slot `0`: $(\mathbf{w} - \mathbf{c}_{\text{sh}}) / s_{\text{sh}}$ (captures signing location near face/chin/chest/neutral space).
     - Slots `1..20`: $(\mathbf{h}_i - \mathbf{w}) / s_{\text{palm}}$ (translation- and distance-invariant finger pose), clipped to `[-5, 5]`.

3. **Upper-Body Posture Anchors (`8 × 3 = 24` dims):**
   Pose joints `[0 (nose), 11, 12 (shoulders), 13, 14 (elbows), 15, 16 (wrists), 23 (left hip)]` expressed as $(\mathbf{p}_k - \mathbf{c}_{\text{sh}}) / s_{\text{sh}}$.

4. **Spatial & Non-Manual Relational Signals (`6` dims):**
   - `left_hand_present` $\in \{0, 1\}$, `right_hand_present` $\in \{0, 1\}$
   - Inter-wrist separation $\|\mathbf{w}_L - \mathbf{w}_R\|_2 / s_{\text{sh}}$
   - Index fingertip proximity to mouth midpoint (`pose[9..10]`) for right & left hands divided by $s_{\text{sh}}$ (critical for distinguishing `eat`, `drink`, `speak`, `mother`, `father`, `thank`)
   - Head tilt proxy `(pose[7].y - pose[8].y) / s_{\text{sh}}`

Sequences are linearly resampled along time to `T = 40` frames, producing tensors of shape `(B, 40, 156)`. Both `ml/tests/test_ml_pipeline.py` and `web/src/engine/__tests__/engine.test.ts` assert bit-level translation & uniform-scale invariance (`max_diff < 1e-4`).

---

## 2. Model Ensemble & Training Methodology

### A. Custom Model: `SignBridgeNet` ([ml/model.py](file:///C:/Users/Harsh/.gemini/antigravity/scratch/signbridge/ml/model.py))

```text
Input (B, 40, 156)
  ├── First-order temporal velocity delta: cat([0, x[:, 1:] - x[:, :-1]]) -> (B, 40, 312)
  ├── Linear(312 -> 192) + LayerNorm + GELU + Dropout
  ├── Residual TemporalConvBlock(k=3) + LayerNorm + GELU
  ├── Residual TemporalConvBlock(k=5) + LayerNorm + GELU
  ├── 2-Layer Bidirectional GRU (hidden=96 per direction -> 192)
  ├── 1-Layer Pre-Norm TransformerEncoder (d_model=192, 4 heads, ffn=384)
  ├── Dual Temporal Pooling: cat([AttentionPooling(192), MaxPool_t(192)]) -> (B, 384)
  ├── L2-Normalized Embedding Projection -> (B, 192)
  └── Linear Classifier Head -> logits (B, 37)
```

#### Dataset Harvest & Leakage-Free Validation ([ml/harvest_bridgeconn_isl.py](file:///C:/Users/Harsh/.gemini/antigravity/scratch/signbridge/ml/harvest_bridgeconn_isl.py), [ml/train_signbridge.py](file:///C:/Users/Harsh/.gemini/antigravity/scratch/signbridge/ml/train_signbridge.py))
- Streamed all 7 shards (`shard_00001-train.tar` – `shard_00007-train.tar`) of **`bridgeconn/sign-dictionary-isl`** (`CC-BY-SA-4.0`) using `pose-format` (`0.15.0`), retaining `.pose-mediapipe.pose` Holistic coordinates strictly matching everyday conversation lemmas (`254` clips saved across `91` lemmas; skipping raw `.mp4` blobs).
- **Strict Split Hygiene:** Filtered classes to those having $\ge 3$ independent real source recordings (`37` classes, `162` real clips) and performed a stratified **source-clip-level split BEFORE any data augmentation** (`train_ids.isdisjoint(val_ids)` verified via runtime assert).
- **Train-Only Augmentations:** Temporal speed warp (`0.84x–1.18x`), active-joint Gaussian jitter ($\sigma = 0.018$, exact-zero masking preserved for missing hands), proportional scale jitter (`0.93–1.07`), and `4%` frame dropout — paired with inverse-sqrt class weights, label smoothing (`0.08`), AdamW (`lr=1.4e-3`, `weight_decay=1e-2`), and `CosineAnnealingLR` over `55` epochs.
- **Measured Results (Held-Out Unseen Validation Clips):**
  - `val_top1_acc = 0.537` (**53.7%** across 37 classes vs `2.7%` random baseline)
  - `val_top3_acc = 0.610` (**61.0%**)
  - `val_macro_f1 = 0.457`
  - `onnx_bytes = 4.19 MB`, `max_onnx_parity_diff = 3.34e-06`

### B. Pretrained Multi-Language Backbones

1. **AI4Bharat `INCLUDE-263` ISL Transformer ([ml/export_include263_onnx.py](file:///C:/Users/Harsh/.gemini/antigravity/scratch/signbridge/ml/export_include263_onnx.py)):**
   - Pure-PyTorch re-implementation of `PositionEmbedding` + 2-layer 4-head `BertEncoderLayer` + temporal `max` pooling matching all `40` `state_dict` keys (`strict=True`) of `augs_transformer.pth` (`score = 0.8134`, `263` classes).
   - Exported to `isl_include263.onnx` (`14.71 MB`, PyTorch↔ONNX max diff `3.81e-06`).
   - **Empirical Cross-Dataset Probe:** Evaluated `isl_include263.onnx` on 40 overlapping `bridgeconn` clips (`boat`, `book`, `bad`, `brother`, `child`, etc.): assigning right/left hand channels dynamically (`swap=True` in probe) increased cross-dataset hits (`0/40 -> 2/40` top-1, `4/40 -> 7/40` top-5), demonstrating why camera-invariant `SignBridgeNet` + DTW starter templates are essential for cross-camera robustness rather than relying solely on pixel-space weights.

2. **77-Class ASL CNN+BiLSTM+Attention ([ml/export_asl_onnx.py](file:///C:/Users/Harsh/.gemini/antigravity/scratch/signbridge/ml/export_asl_onnx.py)):**
   - Reconstructs `ImprovedASLModel` (`conv_layers` Conv1d `126->128->256` + 2-layer BiLSTM `256` + Bahdanau attention + MLP `512->256->77`) matching `namratha2412/asl-improved-recognition` (`strict=True`, `64.61%` reported val acc, `12.44 MB` ONNX, parity diff `9.54e-06`).
   - Empirical canonical-pose probe confirmed the checkpoint expects wrist-centered coordinates (`open palm` shifted off-origin at `[0.5, 0.5]` misclassified as `'understand'`, whereas wrist-centered open palm cleanly classified `'B'` at `54.7%`). Implemented matching wrist-centered palm scaling in `projectToAsl77Input()`.

---

## 3. Anti-Spam Motion Gate & Few-Shot Custom Sign DTW

- **Motion Gate (`web/src/engine/motionGate.ts`):**
  Computes per-frame articulation energy across normalized hand & arm channels (`0..146`), transitioning cleanly through `IDLE -> SIGNING -> COOLDOWN`. Emits at most once per gesture window when top candidate confidence meets `confidenceThreshold` (default `0.56`) across `stabilityFrames` (`3`) consecutive updates and blocks repeat duplicates for `2.2 × cooldownMs` (while allowing static high-confidence ASL fingerspelling holds above `minConfidence + 0.14`).
- **Custom DTW Matcher (`web/src/engine/dtwMatcher.ts`):**
  Sakoe-Chiba banded (`bandWidth=6`) Dynamic Time Warping over per-frame Cosine Distance (`(40 x 156)` templates), calibrated dynamically from intra-class variance (`threshold = clamp(maxSelfDist * 1.65 + 0.04, 0.14, 0.32)`). Includes similarity conflict checking (`dist < 0.085`) and `.signpack.json` persistence.

---

## 4. Rule-Based Gloss-to-English Grammar Engine ([grammarEngine.ts](file:///C:/Users/Harsh/.gemini/antigravity/scratch/signbridge/web/src/engine/grammarEngine.ts))

Applies five deterministic transformations informed by ISL linguistic structure (`chetx27/ishaara-isl` rules):
1. Adjacent duplicate removal + consecutive single-letter fingerspelling merge (`H E L P` → `HELP`).
2. Time marker preservation at sentence start (`TOMORROW I MARKET GO` → `"Tomorrow, I go to market."`).
3. Wh-final question inversion (`YOUR NAME WHAT` → `"What is your name?"`).
4. Clause-final negation normalization (`I KNOW NOT` → `"I do not know."`).
5. Subject-Object-Verb → Subject-Verb-Object reordering + missing copula insertion (`I HAPPY` → `"I am happy."`).

When online and a user-supplied Gemini key is present in Settings, `polishWithGeminiIfConfigured()` optionally refines multi-word sentences with a 3.5s abort timeout and automatic offline fallback.

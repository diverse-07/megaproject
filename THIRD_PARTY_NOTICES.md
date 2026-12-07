# Third-Party Licenses, Provenance & Supply-Chain Audit Notice

This file documents the pinned provenance, licenses, and verification checks for all third-party software, machine learning weights, and datasets integrated into **SignBridge (`megaproject`)**, prepared via the `githubify` supply-chain and license auditing workflow (audited **2026-12-07**).

---

## 1. Provenance & Vetting Summary

| Component | Role in SignBridge | Upstream Source | Pinned Revision / Version | License | Vetting Notes |
|---|---|---|---|---|---|
| **Google MediaPipe** | Browser hand & upper-body tracking (`@mediapipe/tasks-vision` + `holistic_landmarker.task`) | https://github.com/google-ai-edge/mediapipe | `master@11847bdc08be0ef58f8c7b53dd57290efdcc22fc` (npm `^1.2.3`, upstream release `v1.3.0`) | `Apache-2.0` | Active (`38,058` stars, CI present, bus factor top-1 `41.9%`); Apache-2.0 attribution retained below |
| **Microsoft ONNX Runtime Web** | In-browser neural network inference (`onnxruntime-web` & Python `onnxruntime`) | https://github.com/microsoft/onnxruntime | `main@05962210373bf46cd07cf0d58c9867316e7768f5` (npm `^1.31.1`, upstream release `v1.32.0`) | `MIT` | Active, `SECURITY.md` present, top-1 `26.6%`, OpenSSF Scorecard `6.8` (`2022-08-15`) |
| **Pose Format (`pose-format`)** | Offline `.pose-mediapipe.pose` parser in Python (`ml/pose_reader.py`) | https://github.com/sign-language-processing/pose | `master@5119d5aed321f32f0ce952949ca5f187438e5248` (PyPI `v0.15.0`) | `MIT` | Active (`79d` ago, CI present, `117` stars); pure binary `.pose` parser |
| **AI4Bharat INCLUDE** | `isl_include263.onnx` weights + 263 ISL label map | https://github.com/AI4Bharat/INCLUDE | `master@df348f4a640060d4d39f02556d9f96851e8c46c7` (`augs_transformer.pth`) | `MIT` | Research release (`43` stars, pushed `2021-05-16`); converted cleanly offline to ONNX (`weights_only=True` with explicit scalar allowlist) |
| **ASL Improved Recognition** | `asl_77.onnx` weights (`A–Z` + 51 words) | https://huggingface.co/namratha2412/asl-improved-recognition | `sha@256b59f8f316b8a672e9c3e74f50b149ab2490ac` | `MIT` | Passes strict `torch.load(..., weights_only=True)` + `np.load(..., allow_pickle=False)` offline before ONNX export |
| **ISL Bible Dictionary Poses** | Source `.pose-mediapipe.pose` recordings for `SignBridgeNet` & starter samples | https://huggingface.co/datasets/bridgeconn/sign-dictionary-isl | `sha@aa6f00a8352bbc56230242a920012a219a840d76` | `CC-BY-SA-4.0` | Derived artifacts (`ml/data/bridgeconn_isl/`, `web/public/samples/*`, `signbridge_core.onnx`) share-alike under `CC-BY-SA-4.0` |

### Removed / Avoided Unlicensed Assets
- **`Kibalama/wlasl-upper-arm-pose-landmarks` (`wlasl_pose.parquet`):** Flagged during audit (`license: None`, no open-source license in HF metadata) and unused by any runtime or training script; removed from `ml/downloads/`.
- **Grammar Reference Hygiene:** English gloss-reordering rules in `web/src/engine/grammarEngine.ts` are original TypeScript code derived directly from standard linguistic literature (Vasishta, Woodward, & De Santis, 1980 — *An Introduction to Indian Sign Language*).

---

## 2. Supply-Chain & Serialization Hardening Applied

- **Safe Model Loading (`ml/export_asl_onnx.py` & `ml/export_include263_onnx.py`):** Enforces `torch.load(..., weights_only=True)` (with minimal explicit NumPy scalar `safe_globals` for `include263_transformer.pth`) and `allow_pickle=False` for `.npy` labels; browsers execute strictly static `.onnx` graphs via WASM.
- **Frontend Dependency Audit (`web/`):** Upgraded `vitest` to `5.1.2`, resolving `3` transitive dev vulnerabilities (`2` critical `tinypool` prototype pollution / RCE advisories + `1` moderate `@vitest/mocker` path traversal). Final `npm audit --json` reports **`0` vulnerabilities across all `155` packages**.

---

## 3. Upstream Notices & License Texts

### Bridge Connectivity Solutions Pvt. Ltd. — `bridgeconn/sign-dictionary-isl` (CC-BY-SA-4.0)
- **Project:** Indian Sign Language Bible (ISLV) Dictionary (`CC BY-SA 4.0`).
- **ShareAlike & Attribution:** Clips in `ml/data/bridgeconn_isl/`, real sample clips in `web/public/samples/real_isl_samples.json`, starter templates in `web/public/samples/starter_isl.signpack.json`, and weights derived therefrom (`signbridge_core.onnx`) remain licensed under **Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`)**: https://creativecommons.org/licenses/by-sa/4.0/.

### AI4Bharat — `INCLUDE` (MIT License)
```text
MIT License

Copyright (c) [2021] [AI4Bharat]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

### `sign-language-processing/pose` (`pose-format`) (MIT License)
```text
MIT License

Copyright (c) 2021 Amit Moryossef

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

### Microsoft ONNX Runtime (`microsoft/onnxruntime`) (MIT License)
```text
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

### Namratha — `namratha2412/asl-improved-recognition` (MIT License)
- Pretrained ASL recognition model weights (`best_model.pth`, 2025) licensed under the MIT License via Hugging Face (`sha: 256b59f8f316b8a672e9c3e74f50b149ab2490ac`).

### Google MediaPipe (`google-ai-edge/mediapipe`) (Apache License 2.0)
- Licensed under the **Apache License, Version 2.0** (`https://www.apache.org/licenses/LICENSE-2.0`). Bundled WASM and `.task` runtime artifacts are redistributed unmodified from `@mediapipe/tasks-vision` and Google Storage official releases.

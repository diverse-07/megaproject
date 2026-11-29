"""Unit tests for SignBridge Python ML pipeline: features, ONNX exports, and readers."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ml.features import (
    FEATURE_DIM,
    SEQ_LEN,
    extract_frame_features,
    extract_sequence_features,
    project_holistic_to_include_canvas,
)


def _sample_holistic_frame(shift_x: float = 0.0, shift_y: float = 0.0, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pose = np.zeros((33, 3), dtype=np.float32)
    pose[0] = [0.5 * scale + shift_x, 0.22 * scale + shift_y, 0.0]
    pose[11] = [0.62 * scale + shift_x, 0.42 * scale + shift_y, 0.0]
    pose[12] = [0.38 * scale + shift_x, 0.42 * scale + shift_y, 0.0]
    pose[13] = [0.68 * scale + shift_x, 0.58 * scale + shift_y, 0.0]
    pose[14] = [0.32 * scale + shift_x, 0.58 * scale + shift_y, 0.0]
    pose[15] = [0.65 * scale + shift_x, 0.48 * scale + shift_y, 0.0]
    pose[16] = [0.35 * scale + shift_x, 0.48 * scale + shift_y, 0.0]
    pose[23] = [0.58 * scale + shift_x, 0.72 * scale + shift_y, 0.0]

    rh = np.zeros((21, 3), dtype=np.float32)
    base_pts = np.linspace(0.0, 0.08, 21, dtype=np.float32)
    for j in range(21):
        rh[j] = [
            (0.35 + base_pts[j] * 0.3) * scale + shift_x,
            (0.48 - base_pts[j]) * scale + shift_y,
            (-0.002 * j) * scale,
        ]
    rh[9] = [0.35 * scale + shift_x, 0.40 * scale + shift_y, -0.01 * scale]

    lh = np.zeros((21, 3), dtype=np.float32)
    return pose, lh, rh


class TestFeatureExtraction(unittest.TestCase):
    def test_feature_dim_and_missing_hand_zeroing(self) -> None:
        pose, lh, rh = _sample_holistic_frame()
        vec = extract_frame_features(pose, lh, rh)
        self.assertEqual(vec.shape, (FEATURE_DIM,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.allclose(vec[:63], 0.0))
        self.assertFalse(np.allclose(vec[63:126], 0.0))
        self.assertEqual(vec[150], 0.0)  # left_hand_present
        self.assertEqual(vec[151], 1.0)  # right_hand_present

    def test_translation_and_scale_invariance(self) -> None:
        p1, l1, r1 = _sample_holistic_frame(shift_x=0.0, shift_y=0.0, scale=1.0)
        p2, l2, r2 = _sample_holistic_frame(shift_x=0.14, shift_y=-0.08, scale=0.72)
        f1 = extract_frame_features(p1, l1, r1)
        f2 = extract_frame_features(p2, l2, r2)
        max_diff = float(np.max(np.abs(f1 - f2)))
        self.assertLess(max_diff, 1e-4)

    def test_sequence_resampling_and_include_canvas_projection(self) -> None:
        p, l, r = _sample_holistic_frame()
        pose_seq = np.repeat(p[None, ...], 18, axis=0)
        lh_seq = np.repeat(l[None, ...], 18, axis=0)
        rh_seq = np.repeat(r[None, ...], 18, axis=0)

        feats = extract_sequence_features(pose_seq, lh_seq, rh_seq)
        self.assertEqual(feats.shape, (SEQ_LEN, FEATURE_DIM))

        canvas = project_holistic_to_include_canvas(pose_seq, lh_seq, rh_seq, target_frames=200)
        self.assertEqual(canvas.shape, (200, 134))
        # After frame 18, INCLUDE canvas is cleanly zero-padded.
        self.assertTrue(np.allclose(canvas[18:], 0.0))
        # Mid-shoulder maps near (960, 440)
        mid_x = 0.5 * (canvas[0, 11 * 2] + canvas[0, 12 * 2])
        mid_y = 0.5 * (canvas[0, 11 * 2 + 1] + canvas[0, 12 * 2 + 1])
        self.assertAlmostEqual(float(mid_x), 960.0, places=3)
        self.assertAlmostEqual(float(mid_y), 440.0, places=3)


class TestOnnxArtifacts(unittest.TestCase):
    def test_asl_77_onnx_inference(self) -> None:
        model_path = Path("ml/artifacts/asl_77.onnx")
        meta_path = Path("ml/artifacts/asl_77_meta.json")
        self.assertTrue(model_path.exists(), "asl_77.onnx missing")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["num_classes"], 77)

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        dummy = np.zeros((1, 30, 126), dtype=np.float32)
        logits = sess.run([meta["output_name"]], {meta["input_name"]: dummy})[0]
        self.assertEqual(logits.shape, (1, 77))
        self.assertTrue(np.all(np.isfinite(logits)))

    def test_include_263_onnx_inference(self) -> None:
        model_path = Path("ml/artifacts/isl_include263.onnx")
        meta_path = Path("ml/artifacts/isl_include263_meta.json")
        self.assertTrue(model_path.exists(), "isl_include263.onnx missing")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["num_classes"], 263)

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        dummy = np.zeros((1, 200, 134), dtype=np.float32)
        logits = sess.run([meta["output_name"]], {meta["input_name"]: dummy})[0]
        self.assertEqual(logits.shape, (1, 263))
        self.assertTrue(np.all(np.isfinite(logits)))

    def test_signbridge_core_onnx_inference(self) -> None:
        model_path = Path("ml/artifacts/signbridge_core.onnx")
        meta_path = Path("ml/artifacts/signbridge_core_meta.json")
        self.assertTrue(model_path.exists(), "signbridge_core.onnx missing")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(meta["num_classes"], 30)

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        dummy = np.zeros((1, SEQ_LEN, FEATURE_DIM), dtype=np.float32)
        logits, emb = sess.run([meta["output_name"], meta["embedding_output"]], {meta["input_name"]: dummy})
        self.assertEqual(logits.shape, (1, meta["num_classes"]))
        self.assertEqual(emb.shape, (1, 192))
        self.assertTrue(np.all(np.isfinite(logits)))
        self.assertAlmostEqual(float(np.linalg.norm(emb[0])), 1.0, places=4)


class TestSignBridgeModelArchitecture(unittest.TestCase):
    def test_signbridge_net_forward_and_l2_embedding(self) -> None:
        import torch
        from ml.model import SignBridgeNet

        net = SignBridgeNet(num_classes=16, feature_dim=FEATURE_DIM, model_dim=192)
        net.eval()
        x = torch.randn(3, SEQ_LEN, FEATURE_DIM)
        with torch.no_grad():
            logits, emb = net(x)
        self.assertEqual(tuple(logits.shape), (3, 16))
        self.assertEqual(tuple(emb.shape), (3, 192))
        norms = torch.linalg.norm(emb, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones(3), atol=1e-4))


if __name__ == "__main__":
    unittest.main()

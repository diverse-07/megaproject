"""Camera- and scale-invariant MediaPipe Holistic feature extractor.

Matches web/src/vision/featureNormalizer.ts bit-for-bit so Python training
and browser ONNX/DTW inference operate on the exact same geometry.
"""

from __future__ import annotations

import numpy as np

FEATURE_DIM = 156
SEQ_LEN = 40

# MediaPipe Pose indices: nose, L/R shoulders, L/R elbows, L/R wrists, left hip
POSE_ANCHOR_INDICES = (0, 11, 12, 13, 14, 15, 16, 23)


def _norm3(vec: np.ndarray) -> float:
    return float(np.sqrt(np.sum(vec * vec, axis=-1)))


def _normalize_hand(
    hand: np.ndarray,
    mid_shoulder: np.ndarray,
    shoulder_scale: float,
    present: bool,
) -> np.ndarray:
    out = np.zeros((21, 3), dtype=np.float32)
    if not present or np.allclose(hand, 0.0):
        return out.reshape(63)

    wrist = hand[0]
    middle_mcp = hand[9]
    palm_scale = max(_norm3(middle_mcp - wrist), 1e-4)

    # Slot 0 encodes wrist placement relative to torso center (location in signing space).
    out[0] = (wrist - mid_shoulder) / shoulder_scale
    # Slots 1..20 encode scale-invariant articulated finger/knuckle geometry.
    out[1:] = (hand[1:] - wrist[None, :]) / palm_scale
    return np.clip(out.reshape(63), -5.0, 5.0).astype(np.float32)


def extract_frame_features(
    pose_frame: np.ndarray,
    left_hand_frame: np.ndarray,
    right_hand_frame: np.ndarray,
    left_present: bool | None = None,
    right_present: bool | None = None,
) -> np.ndarray:
    """Extract a 156-dim invariant feature vector from one Holistic frame.

    Inputs expected in [0, 1] image coordinates:
      pose_frame: (33, 3)
      left_hand_frame: (21, 3)
      right_hand_frame: (21, 3)
    """
    if pose_frame.shape[0] >= 13 and not np.allclose(pose_frame[11], pose_frame[12]):
        l_sh = pose_frame[11]
        r_sh = pose_frame[12]
        mid_shoulder = 0.5 * (l_sh + r_sh)
        shoulder_scale = max(_norm3(l_sh - r_sh), 0.08)
    else:
        mid_shoulder = np.array([0.5, 0.45, 0.0], dtype=np.float32)
        shoulder_scale = 0.25

    lp = (not np.allclose(left_hand_frame, 0.0)) if left_present is None else left_present
    rp = (not np.allclose(right_hand_frame, 0.0)) if right_present is None else right_present

    lh_feat = _normalize_hand(left_hand_frame, mid_shoulder, shoulder_scale, lp)
    rh_feat = _normalize_hand(right_hand_frame, mid_shoulder, shoulder_scale, rp)

    pose_anchors = np.zeros((len(POSE_ANCHOR_INDICES), 3), dtype=np.float32)
    for out_i, src_i in enumerate(POSE_ANCHOR_INDICES):
        if src_i < pose_frame.shape[0] and not np.allclose(pose_frame[src_i], 0.0):
            pose_anchors[out_i] = (pose_frame[src_i] - mid_shoulder) / shoulder_scale
    pose_feat = np.clip(pose_anchors.reshape(24), -5.0, 5.0).astype(np.float32)

    # Extra spatial cues: inter-hand distance, head-tilt, mouth/wrist proximity, presence flags.
    extra = np.zeros((6,), dtype=np.float32)
    extra[0] = 1.0 if lp else 0.0
    extra[1] = 1.0 if rp else 0.0
    if lp and rp:
        extra[2] = np.clip(_norm3(left_hand_frame[0] - right_hand_frame[0]) / shoulder_scale, 0.0, 5.0)
    if pose_frame.shape[0] > 10 and not np.allclose(pose_frame[9], 0.0) and not np.allclose(pose_frame[10], 0.0):
        mouth_center = 0.5 * (pose_frame[9] + pose_frame[10])
        if rp:
            extra[3] = np.clip(_norm3(right_hand_frame[8] - mouth_center) / shoulder_scale, 0.0, 5.0)
        if lp:
            extra[4] = np.clip(_norm3(left_hand_frame[8] - mouth_center) / shoulder_scale, 0.0, 5.0)
    if pose_frame.shape[0] > 8 and not np.allclose(pose_frame[7], 0.0) and not np.allclose(pose_frame[8], 0.0):
        extra[5] = np.clip((pose_frame[7, 1] - pose_frame[8, 1]) / shoulder_scale, -2.0, 2.0)

    return np.concatenate([lh_feat, rh_feat, pose_feat, extra], axis=0).astype(np.float32)


def resample_sequence(features: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    """Linearly resample a (T, D) feature matrix to fixed `target_len` frames."""
    t_len, feat_dim = features.shape
    if t_len == 0:
        return np.zeros((target_len, feat_dim), dtype=np.float32)
    if t_len == 1:
        return np.repeat(features, target_len, axis=0).astype(np.float32)
    if t_len == target_len:
        return features.astype(np.float32, copy=False)

    src_x = np.linspace(0.0, 1.0, t_len, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((target_len, feat_dim), dtype=np.float32)
    for col in range(feat_dim):
        out[:, col] = np.interp(dst_x, src_x, features[:, col])
    return out


def extract_sequence_features(
    pose: np.ndarray,
    left_hand: np.ndarray,
    right_hand: np.ndarray,
    target_len: int = SEQ_LEN,
) -> np.ndarray:
    """Extract (target_len, 156) invariant feature sequence from Holistic landmark arrays."""
    t_len = pose.shape[0]
    frames = np.empty((t_len, FEATURE_DIM), dtype=np.float32)
    for t in range(t_len):
        frames[t] = extract_frame_features(pose[t], left_hand[t], right_hand[t])
    return resample_sequence(frames, target_len=target_len)


def project_holistic_to_include_canvas(
    pose: np.ndarray,
    left_hand: np.ndarray,
    right_hand: np.ndarray,
    target_frames: int = 200,
) -> np.ndarray:
    """Map MediaPipe Holistic [0..1] landmarks onto AI4Bharat INCLUDE (target_frames, 134) canvas.

    Aligns person shoulder center to (960, 480) and shoulder width to ~260px
    so webcam camera distance & framing match INCLUDE studio videos.
    """
    t_len = pose.shape[0]
    if t_len == 0:
        return np.zeros((target_frames, 134), dtype=np.float32)

    usable_t = min(t_len, target_frames)
    out = np.zeros((target_frames, 134), dtype=np.float32)

    ref_cx, ref_cy = 960.0, 440.0
    ref_shoulder_px = 260.0

    valid_widths: list[float] = []
    valid_centers: list[np.ndarray] = []
    for t in range(usable_t):
        if not np.allclose(pose[t, 11], pose[t, 12]):
            w = float(np.linalg.norm(pose[t, 11, :2] - pose[t, 12, :2]))
            if w > 0.04:
                valid_widths.append(w)
                valid_centers.append(0.5 * (pose[t, 11, :2] + pose[t, 12, :2]))

    scale = (ref_shoulder_px / float(np.median(valid_widths))) if valid_widths else 1920.0
    center = np.median(np.stack(valid_centers, axis=0), axis=0) if valid_centers else np.array([0.5, 0.42])

    for t in range(usable_t):
        p25 = pose[t, :25, :2].copy()
        p25[:, 0] = (p25[:, 0] - center[0]) * scale + ref_cx
        p25[:, 1] = (p25[:, 1] - center[1]) * scale + ref_cy

        lh21 = np.zeros((21, 2), dtype=np.float32)
        if not np.allclose(left_hand[t], 0.0):
            lh21[:, 0] = (left_hand[t, :, 0] - center[0]) * scale + ref_cx
            lh21[:, 1] = (left_hand[t, :, 1] - center[1]) * scale + ref_cy

        rh21 = np.zeros((21, 2), dtype=np.float32)
        if not np.allclose(right_hand[t], 0.0):
            rh21[:, 0] = (right_hand[t, :, 0] - center[0]) * scale + ref_cx
            rh21[:, 1] = (right_hand[t, :, 1] - center[1]) * scale + ref_cy

        out[t, 0:50] = p25.reshape(50)
        out[t, 50:92] = lh21.reshape(42)
        out[t, 92:134] = rh21.reshape(42)

    return out

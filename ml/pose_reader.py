"""Utilities for reading MediaPipe Holistic landmarks from pose-format (.pose) binaries."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Sequence

import numpy as np
from pose_format import Pose


@dataclass(frozen=True)
class HolisticSequence:
    """Extracted MediaPipe Holistic sequence in normalized image coordinates."""

    fps: float
    width: int
    height: int
    pose: np.ndarray        # (T, 33, 3) float32
    left_hand: np.ndarray   # (T, 21, 3) float32
    right_hand: np.ndarray  # (T, 21, 3) float32
    face: np.ndarray        # (T, N_face, 3) float32
    pose_conf: np.ndarray   # (T, 33) float32
    left_conf: np.ndarray   # (T, 21) float32
    right_conf: np.ndarray  # (T, 21) float32


def _component_slice(pose_obj: Pose, component_name: str) -> slice | None:
    offset = 0
    for comp in pose_obj.header.components:
        count = len(comp.points)
        if comp.name == component_name:
            return slice(offset, offset + count)
        offset += count
    return None


def read_mediapipe_pose_bytes(raw: bytes) -> HolisticSequence:
    """Decode a `.pose-mediapipe.pose` blob into [0, 1] image-normalized landmark arrays."""
    pose_obj = Pose.read(raw)
    data = pose_obj.body.data.filled(0.0) if np.ma.isMaskedArray(pose_obj.body.data) else np.asarray(pose_obj.body.data)
    conf = pose_obj.body.confidence.filled(0.0) if np.ma.isMaskedArray(pose_obj.body.confidence) else np.asarray(pose_obj.body.confidence)

    # pose-format shape: (T, People, Points, Dims) -> take primary person index 0
    coords = data[:, 0, :, :3].astype(np.float32, copy=True)
    confs = conf[:, 0, :].astype(np.float32, copy=True)

    width = max(int(pose_obj.header.dimensions.width or 1), 1)
    height = max(int(pose_obj.header.dimensions.height or 1), 1)
    # Normalize pixel space [0..width, 0..height] into [0..1] to match MediaPipe Web Landmarker.
    if np.nanmax(np.abs(coords[..., 0])) > 2.0:
        coords[..., 0] /= float(width)
        coords[..., 1] /= float(height)
        coords[..., 2] /= float(width)

    t_steps = coords.shape[0]
    pose_sl = _component_slice(pose_obj, "POSE_LANDMARKS")
    lh_sl = _component_slice(pose_obj, "LEFT_HAND_LANDMARKS")
    rh_sl = _component_slice(pose_obj, "RIGHT_HAND_LANDMARKS")
    face_sl = _component_slice(pose_obj, "FACE_LANDMARKS")

    pose_arr = coords[:, pose_sl, :] if pose_sl is not None else np.zeros((t_steps, 33, 3), dtype=np.float32)
    lh_arr = coords[:, lh_sl, :] if lh_sl is not None else np.zeros((t_steps, 21, 3), dtype=np.float32)
    rh_arr = coords[:, rh_sl, :] if rh_sl is not None else np.zeros((t_steps, 21, 3), dtype=np.float32)
    face_arr = coords[:, face_sl, :] if face_sl is not None else np.zeros((t_steps, 0, 3), dtype=np.float32)

    pose_c = confs[:, pose_sl] if pose_sl is not None else np.zeros((t_steps, 33), dtype=np.float32)
    lh_c = confs[:, lh_sl] if lh_sl is not None else np.zeros((t_steps, 21), dtype=np.float32)
    rh_c = confs[:, rh_sl] if rh_sl is not None else np.zeros((t_steps, 21), dtype=np.float32)

    return HolisticSequence(
        fps=float(pose_obj.body.fps or 30.0),
        width=width,
        height=height,
        pose=pose_arr,
        left_hand=lh_arr,
        right_hand=rh_arr,
        face=face_arr,
        pose_conf=pose_c,
        left_conf=lh_c,
        right_conf=rh_c,
    )


def summarize_components(raw: bytes) -> list[tuple[str, int]]:
    """Return component names and joint counts stored in a pose-format header."""
    pose_obj = Pose.read(BytesIO(raw).read())
    return [(comp.name, len(comp.points)) for comp in pose_obj.header.components]


def read_mediapipe_pose_file(path: Path) -> HolisticSequence:
    """Load and parse a `.pose-mediapipe.pose` file from disk."""
    return read_mediapipe_pose_bytes(path.read_bytes())


def list_component_points(raw: bytes, names: Sequence[str]) -> dict[str, list[str]]:
    pose_obj = Pose.read(raw)
    name_set = set(names)
    return {comp.name: list(comp.points) for comp in pose_obj.header.components if comp.name in name_set}

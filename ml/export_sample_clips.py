"""Export real held-out validation Holistic clips to JSON for camera-free browser verification."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def _arr_to_points(arr: np.ndarray) -> list[dict[str, float]]:
    if arr.size == 0 or np.allclose(arr, 0.0):
        return []
    return [
        {"x": round(float(p[0]), 4), "y": round(float(p[1]), 4), "z": round(float(p[2]), 4)}
        for p in arr
    ]


def export_samples(data_dir: Path, meta_path: Path, out_path: Path, max_samples: int = 5) -> None:
    manifest = {r["clip_id"]: r for r in json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))}
    core_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    val_ids = list(core_meta.get("val_clip_ids", []))
    classes = set(core_meta.get("classes", []))

    # Prefer familiar everyday words first among strict held-out validation clips
    priority = ["help", "good", "hear", "happy", "water", "love", "home", "friend", "work", "she"]
    chosen: list[tuple[str, dict]] = []
    used_lemmas: set[str] = set()

    for target in priority:
        for cid in val_ids:
            rec = manifest.get(cid)
            if rec and rec["lemma"] == target and rec["lemma"] not in used_lemmas:
                chosen.append((cid, rec))
                used_lemmas.add(rec["lemma"])
                break
        if len(chosen) >= max_samples:
            break

    if len(chosen) < max_samples:
        for cid in val_ids:
            rec = manifest.get(cid)
            if rec and rec["lemma"] in classes and rec["lemma"] not in used_lemmas:
                chosen.append((cid, rec))
                used_lemmas.add(rec["lemma"])
                if len(chosen) >= max_samples:
                    break

    payload = []
    for cid, rec in chosen:
        npz = np.load(data_dir / "clips" / f"{cid}.npz")
        pose = npz["pose"].astype(np.float32)
        lh = npz["left_hand"].astype(np.float32)
        rh = npz["right_hand"].astype(np.float32)
        frames = []
        step = max(1, pose.shape[0] // 40)
        for idx, t in enumerate(range(0, pose.shape[0], step)):
            frames.append({
                "timestampMs": round(idx * 33.3, 1),
                "pose": _arr_to_points(pose[t]),
                "leftHand": _arr_to_points(lh[t]),
                "rightHand": _arr_to_points(rh[t]),
                "face": [],
            })
        payload.append({
            "id": cid,
            "label": rec["lemma"],
            "language": "ISL",
            "description": f"Held-out bridgeconn ISL clip '{rec['transcript']}' ({pose.shape[0]} frames)",
            "frames": frames,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Exported {len(payload)} real validation clips -> {out_path}")


if __name__ == "__main__":
    export_samples(
        Path("ml/data/bridgeconn_isl"),
        Path("ml/artifacts/signbridge_core_meta.json"),
        Path("web/public/samples/real_isl_samples.json"),
    )

"""Export bonus 1-2 clip everyday ISL entries as a ready-to-import .signpack.json template library."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

BONUS_STARTER_WORDS = [
    ("water", "I need water."),
    ("food", "Food"),
    ("mother", "Mother"),
    ("brother", "Brother"),
    ("sister", "Sister"),
    ("love", "Love"),
    ("please", "Please"),
    ("thank", "Thank you"),
    ("yes", "Yes"),
    ("wait", "Please wait."),
    ("stop", "Please stop."),
    ("go", "Go"),
    ("give", "Give"),
    ("who", "Who?"),
    ("what", "What?"),
    ("where", "Where?"),
]


def export_starter_pack(data_dir: Path, out_path: Path) -> None:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    by_lemma: dict[str, list[dict]] = {}
    for rec in manifest:
        by_lemma.setdefault(rec["lemma"], []).append(rec)

    signs = []
    now_ms = int(time.time() * 1000)
    for idx, (lemma, phrase) in enumerate(BONUS_STARTER_WORDS):
        recs = by_lemma.get(lemma, [])
        if not recs:
            continue
        samples = []
        for rec in recs[:3]:
            npz = np.load(data_dir / "clips" / f"{rec['clip_id']}.npz")
            arr = np.round(npz["features"].astype(np.float32), 4).tolist()
            samples.append(arr)
        mean_seq = np.round(
            np.mean(np.array(samples, dtype=np.float32), axis=0),
            4,
        ).tolist()
        signs.append({
            "id": f"starter_isl_{lemma}_{idx}",
            "label": lemma.capitalize(),
            "spokenPhrase": phrase,
            "samples": samples,
            "meanSequence": mean_seq,
            "threshold": 0.21,
            "createdAt": now_ms,
            "updatedAt": now_ms,
        })

    pack = {
        "format": "signbridge.signpack.v1",
        "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "signs": signs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pack), encoding="utf-8")
    print(f"Exported {len(signs)} starter custom ISL signs -> {out_path}")


if __name__ == "__main__":
    export_starter_pack(
        Path("ml/data/bridgeconn_isl"),
        Path("web/public/samples/starter_isl.signpack.json"),
    )

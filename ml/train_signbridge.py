"""Train SignBridgeNet on curated multi-clip MediaPipe Holistic ISL dataset and export ONNX."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ml.features import FEATURE_DIM, SEQ_LEN, resample_sequence
from ml.model import SignBridgeNet


def _augment_feature_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic camera-jitter, temporal-warp, and joint-dropout augmentations (train split only)."""
    out = seq.copy()

    # 1. Temporal speed warp / slight crop
    speed = rng.uniform(0.84, 1.18)
    new_len = max(14, min(60, int(round(out.shape[0] * speed))))
    resampled = resample_sequence(out, target_len=new_len)
    out = resample_sequence(resampled, target_len=SEQ_LEN)

    # 2. Proportional noise over active coordinates (preserve exact zeros for absent hands)
    active_mask = np.abs(out) > 1e-6
    noise = rng.normal(0.0, 0.018, size=out.shape).astype(np.float32)
    out = np.where(active_mask, out + noise, out)

    # 3. Slight global scale modulation on wrist-relative channels (0..149)
    scale_jit = rng.uniform(0.93, 1.07)
    out[:, :150] *= scale_jit

    # 4. Random brief frame occlusion (~4% frames)
    drop_idx = rng.random(out.shape[0]) < 0.04
    if np.any(drop_idx) and not np.all(drop_idx):
        out[drop_idx] *= 0.25

    return out.astype(np.float32)


def load_curated_splits(
    data_dir: Path,
    min_clips_per_class: int = 3,
    val_ratio: float = 0.22,
    seed: int = 42,
) -> tuple[
    list[str],
    list[tuple[np.ndarray, int, str]],
    list[tuple[np.ndarray, int, str]],
]:
    """Load real harvested clips and split strictly by source clip ID (no leakage)."""
    manifest: list[dict[str, Any]] = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    counts = Counter(r["lemma"] for r in manifest)
    eligible_classes = sorted(lbl for lbl, cnt in counts.items() if cnt >= min_clips_per_class)
    label_to_id = {lbl: i for i, lbl in enumerate(eligible_classes)}

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in manifest:
        if rec["lemma"] in label_to_id:
            by_class[rec["lemma"]].append(rec)

    rng = random.Random(seed)
    train_items: list[tuple[np.ndarray, int, str]] = []
    val_items: list[tuple[np.ndarray, int, str]] = []

    for lbl in eligible_classes:
        items = list(by_class[lbl])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio)))
        # Ensure at least 2 training items whenever len >= 3
        n_val = min(n_val, len(items) - 2) if len(items) >= 3 else 1
        val_part = items[:n_val]
        train_part = items[n_val:]

        cid = label_to_id[lbl]
        for rec in train_part:
            npz = np.load(data_dir / "clips" / f"{rec['clip_id']}.npz")
            train_items.append((npz["features"].astype(np.float32), cid, rec["clip_id"]))
        for rec in val_part:
            npz = np.load(data_dir / "clips" / f"{rec['clip_id']}.npz")
            val_items.append((npz["features"].astype(np.float32), cid, rec["clip_id"]))

    return eligible_classes, train_items, val_items


def train_and_export(
    data_dir: Path,
    onnx_out: Path,
    meta_out: Path,
    min_clips: int = 3,
    epochs: int = 45,
    aug_factor: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    classes, train_raw, val_raw = load_curated_splits(
        data_dir=data_dir,
        min_clips_per_class=min_clips,
        seed=seed,
    )
    if len(classes) < 5:
        raise RuntimeError(f"Too few eligible classes ({len(classes)}) with >= {min_clips} clips.")

    # Verify zero clip-id overlap between splits
    train_ids = {cid for _, _, cid in train_raw}
    val_ids = {cid for _, _, cid in val_raw}
    assert train_ids.isdisjoint(val_ids), "Train/val clip leakage detected!"

    # Inverse-sqrt class weights to prevent frequent words from drowning rarer everyday words
    cls_counts = Counter(y for _, y, _ in train_raw)
    max_c = max(cls_counts.values())
    weight_arr = np.array(
        [np.sqrt(max_c / max(cls_counts[i], 1)) for i in range(len(classes))],
        dtype=np.float32,
    )
    class_weights = torch.from_numpy(weight_arr / np.mean(weight_arr))

    x_train_list: list[np.ndarray] = []
    y_train_list: list[int] = []
    for feat, y, _ in train_raw:
        x_train_list.append(feat)
        y_train_list.append(y)
        # Mild oversampling for sparser classes + uniform augmentation
        n_augs = aug_factor + (4 if cls_counts[y] <= 3 else 0)
        for _ in range(n_augs):
            x_train_list.append(_augment_feature_sequence(feat, np_rng))
            y_train_list.append(y)

    x_train = torch.from_numpy(np.stack(x_train_list, axis=0))
    y_train = torch.tensor(y_train_list, dtype=torch.long)

    x_val = torch.from_numpy(np.stack([f for f, _, _ in val_raw], axis=0))
    y_val = np.array([y for _, y, _ in val_raw], dtype=np.int64)

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)

    model = SignBridgeNet(num_classes=len(classes), feature_dim=FEATURE_DIM, model_dim=192, dropout=0.28)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    best_val_acc = -1.0
    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            logits, _emb = model(bx)
            loss = F.cross_entropy(logits, by, weight=class_weights, label_smoothing=0.08)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            total_loss += float(loss.item()) * bx.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(x_val)
            preds = torch.argmax(val_logits, dim=-1).numpy()
            acc = float(accuracy_score(y_val, preds))
            macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))

        score = 0.65 * acc + 0.35 * macro_f1
        best_score = 0.65 * best_val_acc + 0.35 * best_val_f1
        if score > best_score:
            best_val_acc = acc
            best_val_f1 = macro_f1
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | train_loss={total_loss / len(x_train):.4f} "
                f"| val_acc={acc:.3f} | val_macro_f1={macro_f1:.3f}",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.eval()

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.zeros(1, SEQ_LEN, FEATURE_DIM, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_out),
        input_names=["features"],
        output_names=["logits", "embedding"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    probe = x_val[: min(8, len(x_val))].numpy()
    with torch.no_grad():
        pt_logits, pt_emb = model(torch.from_numpy(probe))
    ort_logits, ort_emb = sess.run(["logits", "embedding"], {"features": probe})
    max_diff = float(max(np.max(np.abs(pt_logits.numpy() - ort_logits)), np.max(np.abs(pt_emb.numpy() - ort_emb))))

    # Measure top-3 validation accuracy as well
    with torch.no_grad():
        val_logits_np = sess.run(["logits"], {"features": x_val.numpy()})[0]
    top3_idx = np.argsort(-val_logits_np, axis=1)[:, :3]
    top3_acc = float(np.mean([y_val[i] in top3_idx[i] for i in range(len(y_val))]))

    meta = {
        "model_id": "signbridge_core",
        "architecture": "SignBridgeNet (MultiScale TemporalConv + 2L-BiGRU + TransformerEncoder + AttentionPool)",
        "dataset": "bridgeconn/sign-dictionary-isl (MediaPipe Holistic landmarks)",
        "input_name": "features",
        "output_name": "logits",
        "embedding_output": "embedding",
        "seq_len": SEQ_LEN,
        "feature_dim": FEATURE_DIM,
        "num_classes": len(classes),
        "classes": classes,
        "train_clips_raw": len(train_raw),
        "val_clips_heldout": len(val_raw),
        "best_epoch": best_epoch,
        "val_top1_acc": round(best_val_acc, 4),
        "val_top3_acc": round(top3_acc, 4),
        "val_macro_f1": round(best_val_f1, 4),
        "max_onnx_parity_diff": max_diff,
        "onnx_bytes": onnx_out.stat().st_size,
        "val_clip_ids": sorted(val_ids),
    }
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"Training complete! Classes={len(classes)}, Held-out Val Top1={best_val_acc:.3f}, "
        f"Top3={top3_acc:.3f}, MacroF1={best_val_f1:.3f}, ONNX={meta['onnx_bytes'] / (1024 * 1024):.2f} MB, "
        f"parity diff={max_diff:.2e}"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom SignBridgeNet ISL classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("ml/data/bridgeconn_isl"))
    parser.add_argument("--onnx-out", type=Path, default=Path("ml/artifacts/signbridge_core.onnx"))
    parser.add_argument("--meta-out", type=Path, default=Path("ml/artifacts/signbridge_core_meta.json"))
    parser.add_argument("--min-clips", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()

    train_and_export(
        data_dir=args.data_dir,
        onnx_out=args.onnx_out,
        meta_out=args.meta_out,
        min_clips=args.min_clips,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()

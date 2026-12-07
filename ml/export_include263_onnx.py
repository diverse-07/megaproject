"""Export AI4Bharat INCLUDE-263 ISL Transformer checkpoint to ONNX and verify parity."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn


class PositionEmbedding(nn.Module):
    def __init__(self, max_pos: int = 256, hidden_size: int = 256, eps: float = 1e-12) -> None:
        super().__init__()
        self.position_embeddings = nn.Embedding(max_pos, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)
        self.dropout = nn.Dropout(0.1)
        self.register_buffer("position_ids", torch.arange(max_pos).expand((1, -1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_length = x.size(1)
        pos_ids = self.position_ids[:, :seq_length]
        embeddings = x + self.position_embeddings(pos_ids)
        embeddings = self.LayerNorm(embeddings)
        return self.dropout(embeddings)


class BertSelfAttention(nn.Module):
    def __init__(self, hidden_size: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        self.num_attention_heads = num_heads
        self.attention_head_size = hidden_size // num_heads
        self.all_head_size = num_heads * self.attention_head_size
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(0.1)

    def _transpose_scores(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.size()
        return x.view(b, t, self.num_attention_heads, self.attention_head_size).permute(0, 2, 1, 3)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q = self._transpose_scores(self.query(hidden_states))
        k = self._transpose_scores(self.key(hidden_states))
        v = self._transpose_scores(self.value(hidden_states))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        probs = self.dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(probs, v).permute(0, 2, 1, 3).contiguous()
        b, t, _, _ = context.size()
        return context.view(b, t, self.all_head_size)


class BertSelfOutput(nn.Module):
    def __init__(self, hidden_size: int = 256, eps: float = 1e-12) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)
        self.dropout = nn.Dropout(0.1)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dropout(self.dense(hidden_states))
        return self.LayerNorm(hidden_states + input_tensor)


class BertAttentionBlock(nn.Module):
    def __init__(self, hidden_size: int = 256, num_heads: int = 4, eps: float = 1e-12) -> None:
        super().__init__()
        self.self = BertSelfAttention(hidden_size, num_heads)
        self.output = BertSelfOutput(hidden_size, eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.output(self.self(hidden_states), hidden_states)


class BertIntermediate(nn.Module):
    def __init__(self, hidden_size: int = 256, intermediate_size: int = 3072) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, intermediate_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.dense(hidden_states))


class BertOutput(nn.Module):
    def __init__(self, intermediate_size: int = 3072, hidden_size: int = 256, eps: float = 1e-12) -> None:
        super().__init__()
        self.dense = nn.Linear(intermediate_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)
        self.dropout = nn.Dropout(0.1)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dropout(self.dense(hidden_states))
        return self.LayerNorm(hidden_states + input_tensor)


class BertEncoderLayer(nn.Module):
    """Exact tensor-key match to transformers.BertLayer inside AI4Bharat INCLUDE checkpoints."""

    def __init__(self, hidden_size: int = 256, num_heads: int = 4, intermediate_size: int = 3072) -> None:
        super().__init__()
        self.attention = BertAttentionBlock(hidden_size, num_heads)
        self.intermediate = BertIntermediate(hidden_size, intermediate_size)
        self.output = BertOutput(intermediate_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        attn_out = self.attention(hidden_states)
        inter_out = self.intermediate(attn_out)
        return self.output(inter_out, attn_out)


class IncludeTransformer(nn.Module):
    def __init__(self, input_size: int = 134, hidden_size: int = 256, num_layers: int = 2, num_classes: int = 263) -> None:
        super().__init__()
        self.l1 = nn.Linear(input_size, hidden_size)
        self.embedding = PositionEmbedding(max_pos=256, hidden_size=hidden_size)
        self.layers = nn.ModuleList([BertEncoderLayer(hidden_size=hidden_size) for _ in range(num_layers)])
        self.l2 = nn.Linear(hidden_size, num_classes)

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        x = self.l1(keypoints)
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        pooled = torch.max(x, dim=1).values
        return self.l2(pooled)


def _load_include_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    scalar_fn = getattr(getattr(np, "_core", np.core).multiarray, "scalar")
    safe_list: list[Any] = [(scalar_fn, "numpy.core.multiarray.scalar"), np.dtype]
    float64_dtype = getattr(getattr(np, "dtypes", None), "Float64DType", None)
    if float64_dtype is not None:
        safe_list.append(float64_dtype)
    with torch.serialization.safe_globals(safe_list):
        return torch.load(checkpoint_path, map_location="cpu", weights_only=True)


def export_and_verify(
    checkpoint_path: Path,
    label_map_path: Path,
    onnx_out_path: Path,
    meta_out_path: Path,
    seq_len: int = 60,
) -> dict[str, Any]:
    ckpt = _load_include_checkpoint(checkpoint_path)
    label_map: dict[str, int] = json.loads(label_map_path.read_text(encoding="utf-8"))
    idx_to_label = [label for label, _idx in sorted(label_map.items(), key=lambda kv: kv[1])]

    model = IncludeTransformer(num_classes=len(idx_to_label))
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.zeros(1, seq_len, 134, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_out_path),
        input_names=["keypoints"],
        output_names=["logits"],
        dynamic_axes={"keypoints": {0: "batch", 1: "seq_len"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    session = ort.InferenceSession(str(onnx_out_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    max_abs_diff = 0.0
    for test_len in (30, seq_len, 120):
        probe = rng.uniform(0.0, 1080.0, size=(1, test_len, 134)).astype(np.float32)
        with torch.no_grad():
            pt_logits = model(torch.from_numpy(probe)).numpy()
        ort_logits = session.run(["logits"], {"keypoints": probe})[0]
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(pt_logits - ort_logits))))

    meta = {
        "model_id": "isl_include263",
        "source": "AI4Bharat/INCLUDE",
        "reported_val_acc": float(ckpt.get("score", 0.0)),
        "input_name": "keypoints",
        "output_name": "logits",
        "default_seq_len": seq_len,
        "feature_dim": 134,
        "reference_canvas": {"width": 1920, "height": 1080},
        "num_classes": len(idx_to_label),
        "classes": idx_to_label,
        "max_onnx_parity_diff": max_abs_diff,
        "onnx_bytes": onnx_out_path.stat().st_size,
    }
    meta_out_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export INCLUDE-263 ISL model to ONNX.")
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/downloads/include263_transformer.pth"))
    parser.add_argument("--label-map", type=Path, default=Path("ml/downloads/include_263_label_map.json"))
    parser.add_argument("--onnx-out", type=Path, default=Path("ml/artifacts/isl_include263.onnx"))
    parser.add_argument("--meta-out", type=Path, default=Path("ml/artifacts/isl_include263_meta.json"))
    args = parser.parse_args()

    meta = export_and_verify(args.checkpoint, args.label_map, args.onnx_out, args.meta_out)
    print(
        f"Exported {meta['model_id']} ({meta['num_classes']} classes, "
        f"{meta['onnx_bytes'] / (1024 * 1024):.2f} MB), "
        f"reported_val_acc={meta['reported_val_acc']:.4f}, "
        f"max PyTorch<->ONNX diff = {meta['max_onnx_parity_diff']:.2e}"
    )


if __name__ == "__main__":
    main()

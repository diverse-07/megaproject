"""Export the pretrained 77-class ASL PyTorch checkpoint to ONNX and verify parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from torch import nn


class ImprovedASLModel(nn.Module):
    """Exact PyTorch module layout matching namratha2412/asl-improved-recognition."""

    def __init__(self, input_dim: int = 126, hidden_dim: int = 256, num_classes: int = 77) -> None:
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        # landmarks: (batch, seq_len, 126) -> conv1d expects (batch, channels, seq_len)
        x = landmarks.transpose(1, 2)
        x = self.conv_layers(x)
        x = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(lstm_out * attn_weights, dim=1)
        return self.classifier(context)


def export_and_verify(
    checkpoint_path: Path,
    classes_path: Path,
    onnx_out_path: Path,
    meta_out_path: Path,
    seq_len: int = 30,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint["model_state_dict"]
    classes = np.load(classes_path, allow_pickle=False).tolist()

    model = ImprovedASLModel(num_classes=len(classes))
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, seq_len, 126, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy_input,),
        str(onnx_out_path),
        input_names=["landmarks"],
        output_names=["logits"],
        dynamic_axes={"landmarks": {0: "batch", 1: "seq_len"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Verify numerical parity across fixed-length and variable-length random probes.
    session = ort.InferenceSession(str(onnx_out_path), providers=["CPUExecutionProvider"])
    max_abs_diff = 0.0
    rng = np.random.default_rng(42)
    for test_len in (seq_len, 24, 45):
        probe = rng.normal(0.0, 0.25, size=(2, test_len, 126)).astype(np.float32)
        with torch.no_grad():
            pt_logits = model(torch.from_numpy(probe)).numpy()
        ort_logits = session.run(["logits"], {"landmarks": probe})[0]
        diff = float(np.max(np.abs(pt_logits - ort_logits)))
        max_abs_diff = max(max_abs_diff, diff)

    metadata = {
        "model_id": "asl_77",
        "source": "namratha2412/asl-improved-recognition",
        "license": "MIT",
        "input_name": "landmarks",
        "output_name": "logits",
        "seq_len": seq_len,
        "feature_dim": 126,
        "num_classes": len(classes),
        "classes": classes,
        "max_onnx_parity_diff": max_abs_diff,
        "onnx_bytes": onnx_out_path.stat().st_size,
    }
    meta_out_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pretrained ASL model to ONNX.")
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/downloads/asl_best_model.pth"))
    parser.add_argument("--classes", type=Path, default=Path("ml/downloads/asl_label_encoder_classes.npy"))
    parser.add_argument("--onnx-out", type=Path, default=Path("ml/artifacts/asl_77.onnx"))
    parser.add_argument("--meta-out", type=Path, default=Path("ml/artifacts/asl_77_meta.json"))
    args = parser.parse_args()

    meta = export_and_verify(args.checkpoint, args.classes, args.onnx_out, args.meta_out)
    print(
        f"Exported {meta['model_id']} ({meta['num_classes']} classes, "
        f"{meta['onnx_bytes'] / (1024 * 1024):.2f} MB), "
        f"max PyTorch<->ONNX diff = {meta['max_onnx_parity_diff']:.2e}"
    )


if __name__ == "__main__":
    main()

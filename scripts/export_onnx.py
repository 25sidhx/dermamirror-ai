"""Export the fastai ResNet-50 learner (export.pkl) to portable ONNX + labels.json."""

from __future__ import annotations

import json
import pathlib
import platform
import sys
import types
from pathlib import Path

if platform.system() == "Windows":
    pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc]
    if "fcntl" not in sys.modules:
        sys.modules["fcntl"] = types.ModuleType("fcntl")

import torch
from fastai.vision.all import load_learner


def export_model(
    pkl_path: Path = Path("export.pkl"),
    out_onnx: Path = Path("models/skin_classifier.onnx"),
    out_labels: Path = Path("models/labels.json"),
) -> None:
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    print(f"Loading fastai learner from {pkl_path}...")
    learn = load_learner(pkl_path, cpu=True)
    labels = [str(x) for x in learn.dls.vocab]

    model = learn.model.eval().cpu()
    dummy = torch.randn(1, 3, 224, 224)

    print(f"Exporting ONNX model to {out_onnx}...")
    torch.onnx.export(
        model,
        dummy,
        str(out_onnx),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )

    out_labels.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"Saved {len(labels)} labels to {out_labels}")


if __name__ == "__main__":
    export_model()

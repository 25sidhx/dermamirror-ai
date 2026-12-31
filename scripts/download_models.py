"""Download optional third-party ONNX model weights for DermaMirror AI.

Currently fetches:
  - models/segformer_b0_face_parsing.onnx (from yakhyo/face-parsing releases)

NOTE ON LICENSING:
  `segformer_b0.onnx` is trained on CelebAMask-HQ (non-commercial research only)
  and NVIDIA MiT weights (NVIDIA Source Code License — non-commercial only).
  Those weights are NOT covered by this repository's Apache-2.0 source license.

`models/skin_multilabel.onnx` is NOT downloaded automatically by this script.
Obtain it from this repository's GitHub Releases (once uploaded by the author)
or train it via `notebooks/train_dermamirror_multilabel_colab.ipynb`.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

SEGFORMER_URL = (
    "https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b0.onnx"
)
SEGFORMER_EXPECTED_BYTES = 15_708_210
SEGFORMER_DEST = MODELS_DIR / "segformer_b0_face_parsing.onnx"
MULTILABEL_DEST = MODELS_DIR / "skin_multilabel.onnx"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_segformer(dest: Path = SEGFORMER_DEST) -> None:
    print(
        "Third-party license notice for segformer_b0.onnx:\n"
        "  Trained on CelebAMask-HQ and NVIDIA MiT weights — NON-COMMERCIAL RESEARCH ONLY.\n"
        "  Source: https://github.com/yakhyo/face-parsing/releases/tag/weights\n"
    )
    if dest.exists() and dest.stat().st_size == SEGFORMER_EXPECTED_BYTES:
        print(f"[skip] {dest} already exists ({SEGFORMER_EXPECTED_BYTES:,} bytes).")
        print(f"       SHA-256: {_sha256(dest)}")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[download] {SEGFORMER_URL}\n        -> {dest}")
    req = urllib.request.Request(SEGFORMER_URL, headers={"User-Agent": "DermaMirrorAI/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)

    actual_bytes = tmp.stat().st_size
    if actual_bytes != SEGFORMER_EXPECTED_BYTES:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Unexpected file size for segformer_b0.onnx: got {actual_bytes:,} bytes, "
            f"expected {SEGFORMER_EXPECTED_BYTES:,} bytes."
        )

    tmp.replace(dest)
    print(f"[done] Saved {dest} ({actual_bytes:,} bytes)")
    print(f"       SHA-256: {_sha256(dest)}")


def main() -> int:
    try:
        download_segformer()
    except Exception as exc:
        print(f"[error] Failed to download segformer_b0.onnx: {exc}", file=sys.stderr)
        return 1

    print()
    if MULTILABEL_DEST.exists():
        print(f"[ok] Found {MULTILABEL_DEST} ({MULTILABEL_DEST.stat().st_size:,} bytes).")
    else:
        print(
            "[missing] models/skin_multilabel.onnx is not present.\n"
            "          Download it from GitHub Releases (when published) or train it with:\n"
            "          notebooks/train_dermamirror_multilabel_colab.ipynb"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

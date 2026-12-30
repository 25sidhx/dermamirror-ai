"""Download and prepare clean, deduplicated multi-label facial skin datasets.

Sources (all public, non-gated Hugging Face datasets):
  1. Neperl/skin-disease-acne-rosacea-normal  (Acne, Rosacea/Redness, Normal/Healthy)
  2. Prajantha/skintype2                      (oily, dry, combination -> multi-label)

Strictly preserves official train/val/test splits where available and
deduplicates across splits by SHA-256 hash to prevent data leakage.
"""

from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import urllib.request
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "multilabel"
IMG_DIR = DATA_DIR / "images"

# Canonical multi-label target order (aligned with DermaMirror AI recommender)
LABELS = [
    "HEALTHY SKIN",
    "HORMONAL ACNE",
    "FACE REDNESS",
    "OILY SKIN",
    "DRY SKIN",
]

# Mapping from (dataset_folder) -> multi-label binary vector [healthy, acne, redness, oily, dry]
NEPERL_MAP: Dict[str, List[int]] = {
    "Normal": [1, 0, 0, 0, 0],
    "Acne": [0, 1, 0, 0, 0],
    "Rosacea": [0, 0, 1, 0, 0],
}

SKINTYPE_MAP: Dict[str, List[int]] = {
    "oily": [0, 0, 0, 1, 0],
    "dry": [0, 0, 0, 0, 1],
    "combination": [0, 0, 0, 1, 1],
}

# Only mark valid observed labels in mask so BCE loss doesn't falsely treat
# an unannotated attribute as negative (e.g., an acne photo might ALSO be oily!).
NEPERL_MASK = [1, 1, 1, 0, 0]     # annotated for healthy, acne, redness
SKINTYPE_MASK = [0, 0, 0, 1, 1]   # annotated for oily, dry

SPLIT_NORMALIZE = {"train": "train", "val": "val", "valid": "val", "test": "test"}


def _list_repo_files(repo_id: str) -> List[str]:
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    data = json.loads(urllib.request.urlopen(url, timeout=20).read())
    return [s["rfilename"] for s in data.get("siblings", [])]


def _download_one(args: Tuple[str, str, str, List[int], List[int], str]) -> dict | None:
    repo_id, rfilename, split, targets, mask, source_tag = args
    safe_name = f"{source_tag}_{hashlib.md5(rfilename.encode('utf-8')).hexdigest()[:12]}.jpg"
    out_path = IMG_DIR / split / safe_name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.request.quote(rfilename, safe='/')}"
    try:
        if not out_path.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "DermaMirrorAI/1.0"})
            raw = urllib.request.urlopen(req, timeout=25).read()
            tmp = out_path.with_suffix(".tmp")
            tmp.write_bytes(raw)
            with Image.open(tmp) as im:
                im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR).save(
                    out_path, format="JPEG", quality=92
                )
            tmp.unlink(missing_ok=True)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
        return {
            "path": str(out_path.relative_to(BASE_DIR)).replace("\\", "/"),
            "split": split,
            "source": source_tag,
            "sha": sha,
            "targets": targets,
            "mask": mask,
        }
    except Exception:
        return None


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[str, str, str, List[int], List[int], str]] = []

    print("Listing Neperl/skin-disease-acne-rosacea-normal...")
    for rf in _list_repo_files("Neperl/skin-disease-acne-rosacea-normal"):
        parts = rf.split("/")
        if len(parts) < 3:
            continue
        sp = SPLIT_NORMALIZE.get(parts[0].lower())
        cls = parts[1]
        if sp and cls in NEPERL_MAP and rf.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            jobs.append((
                "Neperl/skin-disease-acne-rosacea-normal",
                rf,
                sp,
                NEPERL_MAP[cls],
                NEPERL_MASK,
                "neperl",
            ))

    print("Listing Prajantha/skintype2...")
    for rf in _list_repo_files("Prajantha/skintype2"):
        parts = rf.split("/")
        if len(parts) < 3:
            continue
        sp = SPLIT_NORMALIZE.get(parts[0].lower())
        cls = parts[1].lower()
        if sp and cls in SKINTYPE_MAP and rf.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            jobs.append((
                "Prajantha/skintype2",
                rf,
                sp,
                SKINTYPE_MAP[cls],
                SKINTYPE_MASK,
                "skintype2",
            ))

    print(f"Downloading & standardizing {len(jobs)} images (256x256 RGB) with 12 workers...")
    rows: List[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_download_one, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res is not None:
                rows.append(res)
            if done % 400 == 0 or done == len(jobs):
                print(f"  progress: {done}/{len(jobs)} (ok={len(rows)})")

    # Deduplicate across splits prioritizing test > val > train to prevent leakage
    priority = {"test": 0, "val": 1, "train": 2}
    rows.sort(key=lambda r: priority[r["split"]])
    seen_sha = set()
    clean_rows: List[dict] = []
    dups = 0
    for r in rows:
        if r["sha"] in seen_sha:
            dups += 1
            continue
        seen_sha.add(r["sha"])
        clean_rows.append(r)

    print(f"Deduplicated: kept={len(clean_rows)}, removed_dups={dups}")

    for sp in ("train", "val", "test"):
        sp_rows = [r for r in clean_rows if r["split"] == sp]
        out_csv = DATA_DIR / f"{sp}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["path", "source"]
                + [f"y_{i}" for i in range(len(LABELS))]
                + [f"m_{i}" for i in range(len(LABELS))]
            )
            for r in sp_rows:
                writer.writerow([r["path"], r["source"]] + r["targets"] + r["mask"])
        pos_counts = [sum(r["targets"][i] for r in sp_rows) for i in range(len(LABELS))]
        obs_counts = [sum(r["mask"][i] for r in sp_rows) for i in range(len(LABELS))]
        print(f"  {sp}: n={len(sp_rows)} | pos={dict(zip(LABELS, pos_counts))} | obs={dict(zip(LABELS, obs_counts))}")

    (DATA_DIR / "labels.json").write_text(json.dumps(LABELS, indent=2), encoding="utf-8")
    print(f"Saved manifests to {DATA_DIR}")


if __name__ == "__main__":
    main()

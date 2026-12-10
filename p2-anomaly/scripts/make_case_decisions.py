"""Supplementary five-case comparison; requires locally provided VisA images and masks.

Scores for DINOv2 and CLIP are the archived 1-shot/seed-0 image-level predictions.
Only the template baseline is recomputed; no DINOv2 or CLIP heatmaps are fabricated.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_part1_template import score_one  # noqa: E402
from src.p2common import load_rgb, prep_square, top1p_mean  # noqa: E402

CASES = [
    ("good/0011", "Normal: both correct"),
    ("bad/001", "Defect: both correct"),
    ("bad/015", "Defect: only DINOv2 correct"),
    ("bad/000", "Defect: only CLIP correct"),
    ("good/0306", "Normal: both false alarms"),
]


def cropped_mask(path, shape):
    if path is None:
        return np.zeros((448, 448), dtype=np.uint8)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None or m.shape != shape:
        raise ValueError(f"Mask missing or size mismatch: {path}")
    h, w = m.shape
    scale = 448 / min(h, w)
    nw, nh = round(w * scale), round(h * scale)
    m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
    x, y = (nw - 448) // 2, (nh - 448) // 2
    return (m[y:y + 448, x:x + 448] > 127).astype(np.uint8)


def prediction(dump, rel):
    category = dump["categories"]["candle"]
    idx = category["paths"].index(rel)
    return float(category["scores"][idx]), int(category["labels"][idx]), float(dump["threshold"]["candle"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True, help="VisA 1cls root")
    parser.add_argument("--out", type=Path, required=True, help="Output PNG")
    args = parser.parse_args()
    root = args.data_root
    scores = ROOT / "results/part3/scores"
    dino = json.loads((scores / "e1_dino448_nomask.json").read_text())
    clip = json.loads((scores / "e1_clip448_L9_nomask.json").read_text())
    baseline = json.loads((ROOT / "results/part1_template/summary.json").read_text())
    base_thr = float(baseline["threshold"]["1-shot"]["candle"]["0"])
    ref = prep_square(load_rgb(str(root / "candle/train/good/0023.JPG")))
    fig, axes = plt.subplots(len(CASES), 4, figsize=(12, 14),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.3]})
    metadata = []
    for row, (case, title) in enumerate(CASES):
        split, stem = case.split("/")
        rel = f"candle/test/{split}/{stem}.JPG"
        raw = load_rgb(str(root / rel))
        image = prep_square(raw)
        mpath = root / f"candle/ground_truth/bad/{stem}.png" if split == "bad" else None
        mask = cropped_mask(mpath, raw.shape[:2])
        bmap = score_one(image, [ref], None, False, False)
        bscore = top1p_mean(bmap)
        ds, dy, dt = prediction(dino, rel)
        cs, cy, ct = prediction(clip, rel)
        if dy != cy or dy != int(split == "bad"):
            raise ValueError(f"Archived labels disagree for {rel}")
        verdict = lambda score, threshold: "NG" if score > threshold else "OK"
        bv, dv, cv = verdict(bscore, base_thr), verdict(ds, dt), verdict(cs, ct)
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"{case}\n{title}", fontsize=9)
        axes[row, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title("Ground-truth mask", fontsize=9)
        axes[row, 2].imshow(bmap, cmap="magma", vmin=0, vmax=1)
        axes[row, 2].set_title(f"Template map (fixed 0–1)\n{bv}: {bscore:.3f} / {base_thr:.3f}", fontsize=9)
        axes[row, 3].axis("off")
        axes[row, 3].text(0.03, 0.7, f"DINOv2  {dv}\nscore {ds:.3f} / thr {dt:.3f}\n\nCLIP  {cv}\nscore {cs:.3f} / thr {ct:.3f}",
                          transform=axes[row, 3].transAxes, fontsize=10, va="center")
        for ax in axes[row, :3]:
            ax.set_xticks([])
            ax.set_yticks([])
        metadata.append({"path": rel, "label": dy, "baseline_score": bscore, "baseline_threshold": base_thr,
                         "dino_score": ds, "dino_threshold": dt, "clip_score": cs, "clip_threshold": ct})
    fig.suptitle("Candle, 1-shot / seed 0: selected decision outcomes", fontsize=14)
    fig.text(0.5, 0.012, "Template uses a center crop; DINOv2/CLIP scores use their archived full-frame protocol. "
             "Values are image-level scores / thresholds, not probabilities.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.975))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"wrote {args.out} and {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()

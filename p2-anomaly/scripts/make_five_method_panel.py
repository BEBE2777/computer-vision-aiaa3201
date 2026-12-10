"""Render a five-case, same-image comparison for three anomaly methods.

The DINOv2 and CLIP maps must be rebuilt from the archived feature caches and
pass the score check in rebuild_case_maps_from_cache.py. This script only
visualizes those maps; it does not infer or alter model predictions.
"""
import argparse
import json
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

CASES = ["good/0011", "bad/001", "bad/015", "bad/000", "good/0306"]


def prediction(dump, rel):
    cat = dump["categories"]["candle"]
    i = cat["paths"].index(rel)
    return float(cat["scores"][i]), int(cat["labels"][i]), float(dump["threshold"]["candle"])


def resized_mask(path):
    if path is None:
        return np.zeros((448, 448), dtype=np.uint8)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return cv2.resize(mask, (448, 448), interpolation=cv2.INTER_NEAREST) > 127


def overlay(ax, image, heatmap):
    # Per-map percentile scaling is for visibility only; the colors are not
    # comparable across methods or images. Scores and thresholds are printed.
    lo, hi = np.percentile(heatmap, [2, 99])
    if hi <= lo:
        hi = lo + 1e-8
    ax.imshow(image)
    ax.imshow(heatmap, cmap="magma", alpha=0.56, vmin=lo, vmax=hi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True, help="VisA 1cls root")
    parser.add_argument("--maps", type=Path, required=True, help="Verified DINOv2/CLIP NPY directory")
    parser.add_argument("--out", type=Path, required=True, help="Output PNG")
    args = parser.parse_args()
    scores_dir = ROOT / "results/part3/scores"
    dino = json.loads((scores_dir / "e1_dino448_nomask.json").read_text())
    clip = json.loads((scores_dir / "e1_clip448_L9_nomask.json").read_text())
    base = json.loads((ROOT / "results/part1_template/summary.json").read_text())
    map_meta = json.loads((args.maps / "metadata.json").read_text())
    verified = {item["file"]: item for item in map_meta}
    bthr = float(base["threshold"]["1-shot"]["candle"]["0"])
    ref = prep_square(load_rgb(str(args.data_root / "candle/train/good/0023.JPG")))

    fig, axes = plt.subplots(5, 5, figsize=(16, 17.5), constrained_layout=True)
    columns = ["Input", "Ground truth", "Template (center crop)", "AnomalyDINO", "CLIP"]
    for ax, title in zip(axes[0], columns):
        ax.set_title(title, fontsize=12, fontweight="bold")
    metadata = []
    for row, case in enumerate(CASES):
        split, stem = case.split("/")
        rel = f"candle/test/{split}/{stem}.JPG"
        raw = load_rgb(str(args.data_root / rel))
        full = cv2.resize(raw, (448, 448), interpolation=cv2.INTER_AREA)
        mask_path = args.data_root / f"candle/ground_truth/bad/{stem}.png" if split == "bad" else None
        mask = resized_mask(mask_path)
        crop = prep_square(raw)

        bmap = score_one(crop, [ref], None, False, False)
        bscore = top1p_mean(bmap)
        ds, dy, dt = prediction(dino, rel)
        cs, cy, ct = prediction(clip, rel)
        truth = int(split == "bad")
        if dy != cy or dy != truth:
            raise ValueError(f"Archived labels disagree for {rel}")
        if bmap.shape != (448, 448):
            raise ValueError(f"Unexpected template map shape for {rel}: {bmap.shape}")
        dmap = np.load(args.maps / f"dinov2__{split}_{stem}.npy", allow_pickle=False)
        cmap = np.load(args.maps / f"clip__{split}_{stem}.npy", allow_pickle=False)
        for name, value in (("DINOv2", dmap), ("CLIP", cmap)):
            if value.shape != (448, 448) or not np.isfinite(value).all():
                raise ValueError(f"Invalid {name} map for {rel}: {value.shape}")
        for arm, expected in (("dinov2", ds), ("clip", cs)):
            filename = f"{arm}__{split}_{stem}.npy"
            if filename not in verified:
                raise ValueError(f"Map lacks score-verification metadata: {filename}")
            proof = verified[filename]
            if (abs(float(proof["archived_score"]) - expected) > 1e-8
                    or abs(float(proof["reconstructed_score"]) - expected) > 1e-5):
                raise ValueError(f"Map score verification does not match archived prediction: {filename}")

        verdict = lambda score, threshold: "NG" if score > threshold else "OK"
        cells = [
            (full, "image"), (mask, "mask"), (bmap, "template"),
            (dmap, "dino"), (cmap, "clip"),
        ]
        for col, (value, kind) in enumerate(cells):
            ax = axes[row, col]
            if kind == "image":
                ax.imshow(value)
            elif kind == "mask":
                ax.imshow(value, cmap="gray", vmin=0, vmax=1)
            elif kind == "template":
                overlay(ax, crop, value)
            elif kind == "dino":
                overlay(ax, full, value)
            else:
                overlay(ax, full, value)
            if row == 0:
                continue
        axes[row, 0].set_ylabel(f"{case}\nGT {'defect' if truth else 'normal'}", fontsize=10)
        axes[row, 2].set_xlabel(f"{verdict(bscore, bthr)}  {bscore:.3f} / {bthr:.3f}", fontsize=9)
        axes[row, 3].set_xlabel(f"{verdict(ds, dt)}  {ds:.3f} / {dt:.3f}", fontsize=9)
        axes[row, 4].set_xlabel(f"{verdict(cs, ct)}  {cs:.3f} / {ct:.3f}", fontsize=9)
        metadata.append({
            "path": rel, "ground_truth": truth,
            "template": {"score": bscore, "threshold": bthr, "decision": verdict(bscore, bthr)},
            "dinov2": {"score": ds, "threshold": dt, "decision": verdict(ds, dt)},
            "clip": {"score": cs, "threshold": ct, "decision": verdict(cs, ct)},
        })

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Same-image comparison: Template, AnomalyDINO and CLIP\n"
                 "Candle · 1-shot · seed 0", fontsize=15)
    fig.text(0.5, -0.005,
             "Template uses a center crop; AnomalyDINO/CLIP use full-frame maps. "
             "Each map is contrast-scaled independently for display; scores / thresholds are image-level, not probabilities.",
             ha="center", fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {args.out} and sidecar JSON")


if __name__ == "__main__":
    main()

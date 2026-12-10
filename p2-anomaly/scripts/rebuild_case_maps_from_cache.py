"""Rebuild five no-mask maps per visual arm from cached features, without a GPU.

This reads the original feature cache and archived score dumps. It writes only into a
new output directory and refuses to emit maps if any reconstructed score differs from
the corresponding archived prediction. It never writes to the source cache.
"""
import argparse
import json
from pathlib import Path

import cv2
import faiss
import numpy as np
from scipy.ndimage import gaussian_filter

CASES = ["good/0011", "bad/001", "bad/015", "bad/000", "good/0306"]
ARMS = {
    "dinov2": ("dinov2448_std_L12", "e1_dino448_nomask.json"),
    "clip": ("clip448_short_edge_L9", "e1_clip448_L9_nomask.json"),
}


def load_features(path, views):
    with np.load(path, allow_pickle=False) as saved:
        features = saved["feats"].astype(np.float32)
        grid = tuple(int(x) for x in saved["grid"])
    if features.ndim != 4 or features.shape[0] != views or features.shape[1] != 1:
        raise ValueError(f"Unexpected feature dimensions in {path}: {features.shape}")
    if features.shape[2] != grid[0] * grid[1]:
        raise ValueError(f"Patch grid mismatch in {path}")
    return features, grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.out}")
    faiss.omp_set_num_threads(1)
    generated = []
    for arm, (tag, dump_name) in ARMS.items():
        cache = args.cache / tag / "candle"
        dump = json.loads((args.scores / dump_name).read_text())
        if dump["shot"] != 1 or dump["seed"] != 0 or dump["use_mask"]:
            raise ValueError(f"Unexpected archived protocol in {dump_name}")
        rec = dump["categories"]["candle"]
        ref, _ = load_features(cache / "good_0023.JPG__v8.npz", 8)
        bank = np.ascontiguousarray(ref[:, 0].reshape(-1, ref.shape[-1]))
        faiss.normalize_L2(bank)
        index = faiss.IndexFlatL2(bank.shape[1])
        index.add(bank)
        for case in CASES:
            split, stem = case.split("/")
            rel = f"candle/test/{split}/{stem}.JPG"
            saved_score = float(rec["scores"][rec["paths"].index(rel)])
            query, grid = load_features(cache / f"{split}_{stem}.JPG__v1.npz", 1)
            q = np.ascontiguousarray(query[0, 0])
            faiss.normalize_L2(q)
            distances, _ = index.search(q, 1)
            dist = distances.reshape(-1).astype(np.float64) / 2.0
            k = max(1, int(len(dist) * 0.01))
            reconstructed = float(np.mean(np.sort(dist)[-k:]))
            if abs(reconstructed - saved_score) > 1e-5:
                raise ValueError(f"Score mismatch {arm} {case}: {reconstructed} vs {saved_score}")
            image = cv2.resize(dist.reshape(grid).astype(np.float32), (448, 448),
                               interpolation=cv2.INTER_LINEAR)
            image = gaussian_filter(image, sigma=4).astype(np.float32)
            generated.append((arm, split, stem, image, saved_score, reconstructed))
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = []
    for arm, split, stem, image, expected, actual in generated:
        name = f"{arm}__{split}_{stem}.npy"
        np.save(args.out / name, image, allow_pickle=False)
        metadata.append({"file": name, "archived_score": expected, "reconstructed_score": actual})
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(metadata)} score-verified maps to {args.out}")


if __name__ == "__main__":
    main()

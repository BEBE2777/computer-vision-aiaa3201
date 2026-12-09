"""Post-hoc sensitivity analysis excluding the two CLIP pilot categories."""
import json
from pathlib import Path

import numpy as np

from fuse_sweep import collect
from score_fusion import align, fuse_cells, load_dump

ROOT = Path(__file__).resolve().parents[1]
KEEP = {"cashew", "chewinggum", "fryum", "pipe_fryum"}


def main():
    records = []
    scores = ROOT / "results/part3/scores"
    for shot, seed, dino, clip in collect(str(scores), [1, 2, 4], [0, 1, 2]):
        common, _ = align(load_dump(dino), load_dump(clip), require_exact=True)
        subset = {key: value for key, value in common.items() if key in KEEP}
        if set(subset) != KEEP:
            raise ValueError("Missing a sensitivity-analysis category")
        rows, _, _, _, _ = fuse_cells(subset, [0.0, 0.5, 1.0], 0.5)
        records.append({"shot": shot, "seed": seed,
                        "images": sum(len(v["labels"]) for v in subset.values()),
                        "auroc": {str(row["alpha"]): row["macro"] for row in rows}})
    if len(records) != 9:
        raise ValueError(f"Expected nine distinct cells, found {len(records)}")
    for alpha in ("0.0", "0.5", "1.0"):
        values = np.array([r["auroc"][alpha] for r in records]) * 100
        print(f"alpha={alpha}: mean={values.mean():.3f}, sample_sd={values.std(ddof=1):.3f}")
    print("cells", len(records), "images per cell", sorted({r["images"] for r in records}))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()

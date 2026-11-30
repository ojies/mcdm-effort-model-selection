"""Pooled accuracy tables from the per-split run (results/cv_folds.json).

Writes the two files the MCDM stage reads:
  results/ml_results.json  Desharnais, Maxwell  (5 x 10-fold, 50 splits)
  results/ml_extra.json    Kitchenham, China    (3 x 10-fold, 30 splits)
Each entry holds the metrics pooled over all held-out predictions and the
per-split standard deviation of RMSE, MAE and R2 (used for the standard-error
indifference thresholds); ml_extra.json also holds the per-split MAE.

    python src/pooled_metrics.py
"""
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    cv = json.loads((RESULTS / "cv_folds.json").read_text())
    groups = {"ml_results.json": ("Desharnais", "Maxwell"),
              "ml_extra.json": ("Kitchenham", "China")}
    for fname, names in groups.items():
        out = {}
        for ds in names:
            r = cv[ds]
            metrics = {}
            for m, agg in r["aggregate"].items():
                entry = {k: agg[k] for k in ("RMSE", "MAE", "R2", "MMRE", "PRED25")}
                entry["std"] = {c: float(np.std(r["fold"][m][c]))
                                for c in ("RMSE", "MAE", "R2")}
                metrics[m] = entry
            out[ds] = {"n": r["n"], "d": r["d"], "metrics": metrics}
            if fname == "ml_extra.json":
                out[ds]["fold_mae"] = {m: r["fold"][m]["MAE"] for m in r["fold"]}
        (RESULTS / fname).write_text(json.dumps(out, indent=2))
        print("wrote", RESULTS / fname)


if __name__ == "__main__":
    main()

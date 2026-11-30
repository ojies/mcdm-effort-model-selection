"""Per-split cross-validation metrics for all four datasets.

10-fold cross-validation repeated 5 times (Desharnais, Maxwell; 50 splits) or 3
times (Kitchenham, China; 30 splits), with seeds 1000 + repeat. Every per-split
metric is stored, so that the significance tests, standard errors, medians/IQRs
and fold-level CRITIC all rest on the same splits as the reported means.

Each (dataset, repeat) is an independent job with its own seed, so repeats run
in parallel; the merge step concatenates them in repeat order.

    python src/cv_folds.py [dataset ...]

Writes results/cv_folds.json (raw predictions per repeat in results/cv_folds_parts/).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ml_evaluation import load_desharnais, load_maxwell, kfold_indices, metrics
from ensemble_models import MODELS
from datasets_extra import load_china, load_kitchenham

HERE = Path(__file__).resolve().parents[1] / "results"
OUT = HERE / "cv_folds.json"
PARTS = HERE / "cv_folds_parts"
K = 10
PLAN = {"Desharnais": (load_desharnais, 5), "Maxwell": (load_maxwell, 5),
        "Kitchenham": (load_kitchenham, 3), "China": (load_china, 3)}


def run_repeat(job):
    """All K folds of one repeat of one dataset; saves raw predictions."""
    ds, rep = job
    part = PARTS / f"{ds}_{rep}.json"
    if part.exists():
        return job
    X, y = PLAN[ds][0]()
    pred = {m: [] for m in MODELS}
    rng = np.random.default_rng(1000 + rep)
    for te in kfold_indices(len(y), K, rng):
        tr = np.setdiff1d(np.arange(len(y)), te)
        ylog = np.log(y[tr])
        for name, factory in MODELS.items():
            model = factory(seed=rep)
            model.fit(X[tr], ylog)
            yhat = np.clip(np.exp(model.predict(X[te])), 1.0, None)
            pred[name].append([y[te].tolist(), yhat.tolist()])
    PARTS.mkdir(exist_ok=True)
    part.write_text(json.dumps({"n": int(len(y)), "d": int(X.shape[1]), "pred": pred}))
    print(f"  {ds}: repeat {rep + 1}/{PLAN[ds][1]} done", flush=True)
    return job


def merge(ds):
    repeats = PLAN[ds][1]
    parts = [json.loads((PARTS / f"{ds}_{r}.json").read_text()) for r in range(repeats)]
    fold = {m: {"MAE": [], "RMSE": [], "R2": [], "MdAE": []} for m in MODELS}
    agg = {}
    for m in MODELS:
        ys, yh = [], []
        for p in parts:
            for yt, yp in p["pred"][m]:
                yt, yp = np.array(yt), np.array(yp)
                mm = metrics(yt, yp)
                for c in ("MAE", "RMSE", "R2"):
                    fold[m][c].append(mm[c])
                fold[m]["MdAE"].append(float(np.median(np.abs(yp - yt))))
                ys.append(yt); yh.append(yp)
        ys, yh = np.concatenate(ys), np.concatenate(yh)
        agg[m] = metrics(ys, yh)
        agg[m]["MdAE"] = float(np.median(np.abs(yh - ys)))
    return {"n": parts[0]["n"], "d": parts[0]["d"], "k": K, "repeats": repeats,
            "n_splits": K * repeats, "aggregate": agg, "fold": fold}


def main():
    names = sys.argv[1:] or list(PLAN)
    jobs = [(ds, r) for ds in names for r in range(PLAN[ds][1])]
    with Pool(min(len(jobs), 7)) as pool:
        for _ in pool.imap_unordered(run_repeat, jobs):
            pass
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for ds in names:
        res[ds] = merge(ds)
        print(f"merged {ds}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

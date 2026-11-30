"""Retransformation-bias check: Duan's smearing estimator.

The main pipeline trains on log(effort) and back-transforms by exp(.), which is
biased low (Jensen). Duan's smearing multiplies the back-transformed prediction
by S = mean(exp(training residuals)), an unbiased correction. This script
recomputes the accuracy metrics with smearing for all four datasets (3 repeats,
uniform) and stores per-fold MAE, so we can check whether the correction changes
the rankings the framework depends on.

Run:  python src/eval_smearing.py
"""
import json
from pathlib import Path
import numpy as np

from ml_evaluation import load_desharnais, load_maxwell, kfold_indices, metrics
from ensemble_models import MODELS
from datasets_extra import load_china, load_kitchenham

OUT = Path(__file__).resolve().parents[1] / "results" / "ml_smearing.json"
K, REPEATS = 10, 3
DATA = {"Desharnais": load_desharnais, "Maxwell": load_maxwell,
        "Kitchenham": load_kitchenham, "China": load_china}


def evaluate(X, y):
    per = {m: [] for m in MODELS}
    fold_mae = {m: [] for m in MODELS}
    for rep in range(REPEATS):
        rng = np.random.default_rng(1000 + rep)
        for te in kfold_indices(len(y), K, rng):
            tr = np.setdiff1d(np.arange(len(y)), te)
            ylog = np.log(y[tr])
            for name, factory in MODELS.items():
                model = factory(seed=rep)
                model.fit(X[tr], ylog)
                # Duan smearing factor from training residuals
                resid = ylog - model.predict(X[tr])
                S = float(np.mean(np.exp(resid)))
                yhat = np.clip(S * np.exp(model.predict(X[te])), 1.0, None)
                per[name].append((y[te], yhat))
                fold_mae[name].append(float(np.abs(yhat - y[te]).mean()))
    out = {}
    for name, pairs in per.items():
        ys = np.concatenate([p[0] for p in pairs])
        yh = np.concatenate([p[1] for p in pairs])
        out[name] = metrics(ys, yh)
    return out, fold_mae


def main():
    results = {}
    for name, load in DATA.items():
        X, y = load()
        print(f"smearing eval {name} n={len(y)} ...", flush=True)
        m, fm = evaluate(X, y)
        results[name] = {"n": int(len(y)), "metrics": m, "fold_mae": fm}
        OUT.write_text(json.dumps(results, indent=2))
        for mm, v in m.items():
            print(f"   {mm:9s} RMSE={v['RMSE']:.0f} MAE={v['MAE']:.0f} "
                  f"R2={v['R2']:.3f}", flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

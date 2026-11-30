"""
Empirical evaluation of the three ensemble cost-estimation models on the
Desharnais (primary case study) and Maxwell datasets.

Protocol (kept to accepted software-effort-estimation standards):
  * categorical predictors one-hot encoded, numeric predictors kept as-is;
  * target log-transformed for training, predictions back-transformed to the
    original person-hour scale before scoring (handles strong right-skew);
  * 10-fold cross-validation repeated 5 times with distinct seeds, so every
    reported figure is a mean over 50 held-out folds;
  * criteria = RMSE, MAE, R^2 (as in the manuscript), with MMRE and PRED(0.25)
    reported for completeness.

Outputs ml_results.json for the ANP-PROMETHEE stage and the paper build.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
from ensemble_models import MODELS

N_SPLITS, N_REPEATS = 10, 5


def load_desharnais():
    df = pd.read_csv(DATA / "desharnais.csv")
    feats = ["TeamExp", "ManagerExp", "Length", "Transactions", "Entities",
             "PointsAdjust", "Envergure", "PointsNonAjust", "Language"]
    df = df[feats + ["Effort"]].apply(pd.to_numeric, errors="coerce").dropna()
    df = df[df["Effort"] > 0]
    return df[feats].to_numpy(float), df["Effort"].to_numpy(float)


def load_maxwell():
    df = pd.read_csv(DATA / "maxwell.csv")
    cat = ["app", "har", "dba", "ifc", "source", "telonuse"]
    num = ["size_D", "duration_D", "nlan"] + [f"t{ i:02d}" for i in range(1, 16)]
    y = pd.to_numeric(df["effort_D"], errors="coerce")
    Xnum = df[num].apply(pd.to_numeric, errors="coerce")
    Xcat = pd.get_dummies(df[cat].astype(str), drop_first=True)
    X = pd.concat([Xnum, Xcat], axis=1)
    keep = X.notna().all(1) & y.notna() & (y > 0)
    return X[keep].to_numpy(float), y[keep].to_numpy(float)


def metrics(y, yhat):
    err = yhat - y
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    r2 = float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum())
    mre = np.abs(err) / y
    return {"RMSE": rmse, "MAE": mae, "R2": r2,
            "MMRE": float(mre.mean()), "PRED25": float((mre <= 0.25).mean())}


def kfold_indices(n, k, rng):
    return np.array_split(rng.permutation(n), k)


def evaluate(name, X, y):
    per_model = {m: [] for m in MODELS}
    for rep in range(N_REPEATS):
        rng = np.random.default_rng(1000 + rep)
        folds = kfold_indices(len(y), N_SPLITS, rng)
        for te in folds:
            tr = np.setdiff1d(np.arange(len(y)), te)
            ylog = np.log(y[tr])
            for mname, factory in MODELS.items():
                model = factory(seed=rep)
                model.fit(X[tr], ylog)
                yhat = np.exp(model.predict(X[te]))
                yhat = np.clip(yhat, 1.0, None)
                per_model[mname].append((y[te], yhat))
    out = {}
    for mname, pairs in per_model.items():
        ys = np.concatenate([p[0] for p in pairs])
        yh = np.concatenate([p[1] for p in pairs])
        agg = metrics(ys, yh)
        # fold-wise mean +/- std for the three headline criteria
        fold_scores = {k: [] for k in ("RMSE", "MAE", "R2")}
        for yt, yp in pairs:
            if len(yt) >= 2:
                mm = metrics(yt, yp)
                for k in fold_scores:
                    fold_scores[k].append(mm[k])
        agg["std"] = {k: float(np.std(v)) for k, v in fold_scores.items()}
        out[mname] = agg
    return {"n": int(len(y)), "d": int(X.shape[1]), "metrics": out}


def main():
    datasets = {"Desharnais": load_desharnais(), "Maxwell": load_maxwell()}
    results = {}
    for name, (X, y) in datasets.items():
        print(f"Evaluating {name}: n={len(y)}, d={X.shape[1]} ...", flush=True)
        results[name] = evaluate(name, X, y)
        for m, v in results[name]["metrics"].items():
            print(f"   {m:9s} RMSE={v['RMSE']:.1f} MAE={v['MAE']:.1f} "
                  f"R2={v['R2']:.3f} MMRE={v['MMRE']:.3f} "
                  f"PRED25={v['PRED25']:.3f}", flush=True)
    json.dump(results, open(RESULTS / "ml_results.json", "w"), indent=2)
    print("wrote", RESULTS / "ml_results.json")


if __name__ == "__main__":
    main()

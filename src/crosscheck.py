"""Cross-checks: alternative MCDM back-ends (TOPSIS, VIKOR) and trivial baselines.

Two robustness checks:
  1. Is the ranking an artefact of PROMETHEE? -> run TOPSIS and VIKOR with the
     same CRITIC + Fuzzy-AHP weights and compare.
  2. Does the MCDM machinery beat a one-line rule? -> compare the framework's
     pick to (a) pick-lowest-MAE and (b) a noise-aware simple rule: pick lowest
     MAE if the best-vs-second gap exceeds one standard error, else pick the most
     interpretable model.

Uses analysis_all.json (weights, PROMETHEE ranking, q thresholds) and the raw
metrics. Writes crosscheck.json.
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

from anp_promethee_ext import ACC, USE, CRIT, ALTS, COST, EXPERT

HERE = Path(__file__).resolve().parents[1] / "results"
A = json.loads((HERE / "analysis_all.json").read_text())
ml = json.loads((HERE / "ml_results.json").read_text())
ex = json.loads((HERE / "ml_extra.json").read_text())
M = {**{k: ml[k]["metrics"] for k in ml}, **{k: ex[k]["metrics"] for k in ex}}
DS = ["Desharnais", "Maxwell", "Kitchenham", "China"]
# Qualitative scores: the authors' anchored judgements (EXPERT in
# anp_promethee_ext.py).


def decision_matrix(metrics):
    """alternatives x criteria, benefit-oriented (higher = better)."""
    rows = []
    for a in ALTS:
        row = []
        for c in CRIT:
            if c in ACC:
                v = metrics[a][c]
                row.append(v if c == "R2" else -v)      # orient
            else:
                row.append(EXPERT[c][a])
        rows.append(row)
    return np.array(rows, float)


def weights_vec(ds):
    w = A[ds]["weights_critic"]
    return np.array([w[c] for c in CRIT])


def topsis(metrics, w):
    X = decision_matrix(metrics)
    # shift to positive then vector-normalise
    Xp = X - X.min(0) + 1e-9
    N = Xp / np.sqrt((Xp ** 2).sum(0))
    V = N * w
    ideal, anti = V.max(0), V.min(0)
    dp = np.sqrt(((V - ideal) ** 2).sum(1))
    dm = np.sqrt(((V - anti) ** 2).sum(1))
    C = dm / (dp + dm)
    order = list(np.argsort(-C))
    return [ALTS[i] for i in order]


def vikor(metrics, w, v=0.5):
    X = decision_matrix(metrics)
    fstar, fminus = X.max(0), X.min(0)
    rng = np.where(fstar - fminus == 0, 1.0, fstar - fminus)
    norm = (fstar - X) / rng
    S = (w * norm).sum(1)
    R = (w * norm).max(1)
    def q(z):
        zr = z.max() - z.min()
        return (z - z.min()) / (zr if zr else 1.0)
    Q = v * q(S) + (1 - v) * q(R)
    order = list(np.argsort(Q))
    return [ALTS[i] for i in order]


def kendall(r1, r2):
    a = [r1.index(x) for x in ALTS]; b = [r2.index(x) for x in ALTS]
    t, _ = stats.kendalltau(a, b)
    return float(t)


def simple_rules(ds, metrics):
    q_mae = A[ds]["promethee_q_critic"]["q"]["MAE"]
    mae = {a: metrics[a]["MAE"] for a in ALTS}
    order = sorted(ALTS, key=lambda a: mae[a])
    lowest_mae = order[0]
    gap = mae[order[1]] - mae[order[0]]
    # noise-aware simple rule
    if gap > q_mae:
        rule = lowest_mae
    else:
        rule = max(ALTS, key=lambda a: EXPERT["Interpretability"][a])
    return {"pick_lowest_MAE": lowest_mae, "mae_gap": float(gap),
            "q_MAE": float(q_mae), "noise_aware_rule": rule}


def main():
    out = {}
    for ds in DS:
        m = M[ds]; w = weights_vec(ds)
        prom = A[ds]["promethee_q_critic"]["ranking"]
        t = topsis(m, w); v = vikor(m, w)
        out[ds] = {
            "promethee_q": prom,
            "topsis": t, "vikor": v,
            "kendall_topsis_vs_promethee": kendall(t, prom),
            "kendall_vikor_vs_promethee": kendall(v, prom),
            "baselines": simple_rules(ds, m),
        }
        b = out[ds]["baselines"]
        print(f"\n== {ds} ==")
        print(f"  PROMETHEE(q): {' > '.join(prom)}")
        print(f"  TOPSIS      : {' > '.join(t)}  (tau {out[ds]['kendall_topsis_vs_promethee']:+.2f})")
        print(f"  VIKOR       : {' > '.join(v)}  (tau {out[ds]['kendall_vikor_vs_promethee']:+.2f})")
        print(f"  lowest-MAE  : {b['pick_lowest_MAE']}   noise-aware rule: {b['noise_aware_rule']}"
              f"  (gap {b['mae_gap']:.0f} vs q {b['q_MAE']:.0f})")
    (HERE / "crosscheck.json").write_text(json.dumps(out, indent=2))
    print("\nwrote crosscheck.json")


if __name__ == "__main__":
    main()

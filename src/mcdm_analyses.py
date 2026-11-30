"""MCDM analyses that need no retraining.

  (a) exact decomposition of each PROMETHEE II net flow into its accuracy-cluster
      and usability-cluster parts, and per criterion;
  (b) the limiting vector of the correlation-populated ANP supermatrix on all
      four datasets, and its distance from equal weights (Proposition 1);
  (c) a sweep of the total usability weight u in [0, 1] with exact crossovers;
  (d) CRITIC's sensitivity to the size of the criterion gaps;
  (e) winner robustness to random usability scores that keep their ordering.

    python src/mcdm_analyses.py

Writes results/mcdm_analyses.json.
"""
import json
from pathlib import Path

import numpy as np

import analyze_all as A
from anp_promethee_ext import ACC, USE, CRIT, ALTS, USE_W

HERE = Path(__file__).resolve().parents[1] / "results"
OUT = HERE / "mcdm_analyses.json"
U0 = sum(USE_W.values())                       # elicited usability weight 0.207
RATIO = USE_W["Interpretability"] / U0


def weights_at(u, acc_w):
    w = {c: float(acc_w[i] * (1 - u)) for i, c in enumerate(ACC)}
    w["Interpretability"] = u * RATIO
    w["EaseOfUse"] = u * (1 - RATIO)
    return w


def decompose(metrics, weights, ds):
    """Net flow split by cluster: run PROMETHEE with the other cluster zeroed."""
    full = A.promethee_q(metrics, weights, ds)
    acc_only = A.promethee_q(metrics, {c: (weights[c] if c in ACC else 0.0) for c in CRIT}, ds)
    use_only = A.promethee_q(metrics, {c: (weights[c] if c in USE else 0.0) for c in CRIT}, ds)
    per_crit = {}
    for c in CRIT:
        r = A.promethee_q(metrics, {k: (weights[k] if k == c else 0.0) for k in CRIT}, ds)
        per_crit[c] = r["net"]
    return {"full": full["net"], "accuracy_part": acc_only["net"],
            "usability_part": use_only["net"], "per_criterion": per_crit,
            "q": full["q"]}


def winner(metrics, acc_w, u, ds):
    net = A.promethee_q(metrics, weights_at(u, acc_w), ds)["net"]
    return max(net, key=net.get), net


def sweep(metrics, acc_w, ds, grid=np.linspace(0, 1, 201)):
    rows, crossings = [], []
    prev = None
    for u in grid:
        w, net = winner(metrics, acc_w, float(u), ds)
        rows.append({"u": float(u), **net, "winner": w})
        if prev is not None and w != prev[1]:
            lo, hi = prev[0], float(u)              # bisection for the exact point
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if winner(metrics, acc_w, mid, ds)[0] == prev[1]:
                    lo = mid
                else:
                    hi = mid
            crossings.append({"u": 0.5 * (lo + hi), "from": prev[1], "to": w})
        prev = (float(u), w)
    return rows, crossings


def critic_gap_sensitivity(metrics):
    """Rescale the RMSE and R2 gaps around their mean and re-run CRITIC."""
    out = {}
    for f in (0.1, 1.0, 3.0, 10.0):
        m = {a: dict(metrics[a]) for a in ALTS}
        for c in ("RMSE", "R2"):
            mu = np.mean([metrics[a][c] for a in ALTS])
            for a in ALTS:
                m[a][c] = mu + f * (metrics[a][c] - mu)
        out[str(f)] = [float(x) for x in A.critic_weights(m)]
    return out


def score_robustness(metrics, acc_w, ds, n=5000, seed=0):
    """Random usability scores on 1-9 that keep the ordering Bagging > Boosting
    > Stacking on both criteria; share of draws that keep the winner."""
    import anp_promethee_ext as X
    rng = np.random.default_rng(seed)
    base = winner(metrics, acc_w, U0, ds)[0]
    saved = {c: dict(A.EXPERT[c]) for c in USE}
    keep = 0
    try:
        for _ in range(n):
            for c in USE:
                v = np.sort(rng.uniform(1, 9, 3))[::-1]
                A.EXPERT[c].update(dict(zip(ALTS, v)))
            keep += winner(metrics, acc_w, U0, ds)[0] == base
    finally:
        for c in USE:
            A.EXPERT[c].update(saved[c])
    return keep / n


def main():
    M = A.all_metrics()
    res = {"u_elicited": U0, "datasets": {}}
    for ds, metrics in M.items():
        acc_w = A.critic_weights(metrics)
        w = A.scale(acc_w)
        anp = A.anp_old_weights(metrics)
        rows, cross = sweep(metrics, acc_w, ds)
        res["datasets"][ds] = {
            "critic_within": [float(x) for x in acc_w],
            "decomposition": decompose(metrics, w, ds),
            "anp_limiting": [float(x) for x in anp],
            "anp_max_dev_from_uniform": float(np.abs(anp - 1 / 3).max()),
            "sweep": rows, "crossovers": cross,
            "critic_gap_sensitivity": critic_gap_sensitivity(metrics),
            "score_robustness": score_robustness(metrics, acc_w, ds),
        }
        d = res["datasets"][ds]["decomposition"]
        print(f"\n== {ds}")
        print("  full     ", {k: round(v, 3) for k, v in d["full"].items()})
        print("  accuracy ", {k: round(v, 3) for k, v in d["accuracy_part"].items()})
        print("  usability", {k: round(v, 3) for k, v in d["usability_part"].items()})
        print("  q (SE)   ", {k: round(v, 4) for k, v in d["q"].items() if k in ACC})
        print("  ANP limit", np.round(anp, 3), " max|w-1/3| =", round(res['datasets'][ds]['anp_max_dev_from_uniform'], 4))
        print("  ordering-preserving score draws keeping the winner:", res["datasets"][ds]["score_robustness"])
        print("  crossovers", [(round(c['u'], 3), c['from'], c['to']) for c in cross])
        print("  CRITIC gap x0.1/x1/x3", {k: np.round(v, 3).tolist() for k, v in res['datasets'][ds]['critic_gap_sensitivity'].items()})
    OUT.write_text(json.dumps(res, indent=1))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()

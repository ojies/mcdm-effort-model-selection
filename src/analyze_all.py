"""Weights and noise-aware PROMETHEE II ranking for all four datasets.

 (a) CRITIC weighting for the accuracy cluster (Diakoulaki et al., 1995):
     w_j proportional to the criterion's contrast (std) times its conflict with
     the others, sum_k (1 - r_jk), so correlated (redundant) criteria receive
     lower weight. Entropy weights, equal (AHP) weights and the
     correlation-populated supermatrix weights are computed for comparison.
 (b) PROMETHEE II with an indifference threshold q equal to the criterion's
     cross-validation standard error, so differences within sampling noise
     yield zero preference, and a preference threshold p at the observed range.
 (c) Standardized Accuracy against a random-guessing baseline.

Reads results/ml_results.json and results/ml_extra.json (pooled_metrics.py);
writes results/analysis_all.json. Significance tests are in fold_stats.py.

    python src/analyze_all.py
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

from anp_promethee_ext import (
    ACC, USE, CRIT, ALTS, COST, EXPERT, USE_W, ACC_CLUSTER,
    accuracy_inner_dependence, _benefit,
)

HERE = Path(__file__).resolve().parents[1] / "results"
ml = json.loads((HERE / "ml_results.json").read_text())
extra = json.loads((HERE / "ml_extra.json").read_text()) if (HERE / "ml_extra.json").exists() else {}
sa_dm = json.loads((HERE / "sa_stats_results.json").read_text()) if (HERE / "sa_stats_results.json").exists() else {}

# Qualitative scores: the authors' anchored judgements (EXPERT in
# anp_promethee_ext.py).

N_FOLDS = {"Desharnais": 50, "Maxwell": 50, "Kitchenham": 30, "China": 30}


def all_metrics():
    out = {}
    for ds in ("Desharnais", "Maxwell"):
        out[ds] = ml[ds]["metrics"]
    for ds in ("Kitchenham", "China"):
        if ds in extra:
            out[ds] = extra[ds]["metrics"]
    return out


# ---------- weighting schemes (accuracy cluster) ----------
def _oriented_norm(metrics):
    """alternatives x accuracy criteria, benefit-oriented, min-max normalised."""
    S = np.array([[ (metrics[a][c] if c == "R2" else -metrics[a][c]) for c in ACC]
                  for a in ALTS], float)
    mn, mx = S.min(0), S.max(0)
    rng = np.where(mx - mn == 0, 1.0, mx - mn)
    return (S - mn) / rng


def critic_weights(metrics):
    N = _oriented_norm(metrics)
    sigma = N.std(0, ddof=1)
    R = np.corrcoef(N.T)
    R = np.nan_to_num(R, nan=0.0)
    conflict = (1 - R).sum(0)
    C = sigma * conflict
    w = C / C.sum() if C.sum() > 0 else np.ones(len(ACC)) / len(ACC)
    return w


def entropy_weights(metrics):
    S = np.array([[_benefit(metrics[a][c], c) for c in ACC] for a in ALTS], float)
    P = S / S.sum(0)
    m = len(ALTS)
    E = -(P * np.log(P + 1e-12)).sum(0) / np.log(m)
    d = 1 - E
    return d / d.sum() if d.sum() > 0 else np.ones(len(ACC)) / len(ACC)


def anp_old_weights(metrics):
    w, _, _ = accuracy_inner_dependence(metrics)
    return np.array(w)


def scale(acc_w):
    gw = {c: float(acc_w[i] * ACC_CLUSTER) for i, c in enumerate(ACC)}
    gw.update({c: USE_W[c] for c in USE})
    s = sum(gw.values())
    return {k: v / s for k, v in gw.items()}


# ---------- PROMETHEE II with indifference threshold ----------
def promethee_q(metrics, weights, ds):
    nfold = N_FOLDS.get(ds, 50)
    # oriented decision matrix (higher = better) and per-criterion q (indiff)
    oriented = np.zeros((len(ALTS), len(CRIT)))
    q = np.zeros(len(CRIT)); p = np.zeros(len(CRIT))
    for j, c in enumerate(CRIT):
        if c in ACC:
            vals = np.array([metrics[a][c] for a in ALTS], float)
            oriented[:, j] = vals if c == "R2" else -vals
            sd = ml.get(ds, {}).get("metrics", {}).get(ALTS[0], {}).get("std", {}) \
                 if ds in ml else extra.get(ds, {}).get("metrics", {}).get(ALTS[0], {}).get("std", {})
            # pooled fold SD across models -> standard error of the mean metric
            sds = []
            src = ml[ds]["metrics"] if ds in ml else extra[ds]["metrics"]
            for a in ALTS:
                sds.append(src[a]["std"][c])
            q[j] = float(np.mean(sds)) / np.sqrt(nfold)     # standard error
        else:
            oriented[:, j] = [EXPERT[c][a] for a in ALTS]
            q[j] = 0.0                                       # exact judgments
        rng = oriented[:, j].max() - oriented[:, j].min()
        p[j] = max(rng, q[j])                                # preference threshold
    n = len(ALTS); w = np.array([weights[c] for c in CRIT])
    pref = np.zeros((n, n))
    for j in range(len(CRIT)):
        col = oriented[:, j]
        denom = p[j] - q[j]
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                d = col[a] - col[b]
                if d <= q[j]:
                    P = 0.0
                elif d >= p[j] or denom <= 0:
                    P = 1.0 if d > q[j] else 0.0
                else:
                    P = (d - q[j]) / denom
                pref[a, b] += w[j] * P
    phi_plus = pref.sum(1) / (n - 1)
    phi_minus = pref.sum(0) / (n - 1)
    phi = phi_plus - phi_minus
    order = list(np.argsort(-phi))
    # ties: group alternatives whose phi are within 1e-9
    return {
        "net": {ALTS[i]: float(phi[i]) for i in range(n)},
        "ranking": [ALTS[i] for i in order],
        "q": {CRIT[j]: float(q[j]) for j in range(len(CRIT))},
    }


def ranking_no_q(metrics, weights):
    """Old range-threshold PROMETHEE (q=0) for comparison."""
    from anp_promethee_ext import promethee
    return promethee(metrics, weights)["ranking"]


# ---------- significance ----------
def significance(ds, metricsrc):
    if ds in ("Desharnais", "Maxwell") and ds in sa_dm and sa_dm[ds].get("significance"):
        return sa_dm[ds]["significance"]
    if ds in extra and "fold_mae" in extra[ds]:
        fm = extra[ds]["fold_mae"]
        arrs = [np.array(fm[m]) for m in ALTS]
        chi2, pfr = stats.friedmanchisquare(*arrs)
        best = ALTS[int(np.argmin([a.mean() for a in arrs]))]
        wil = {}
        for m in ALTS:
            if m == best:
                continue
            s, pw = stats.wilcoxon(np.array(fm[best]), np.array(fm[m]))
            wil[f"{best} vs {m}"] = {"p": float(pw)}
        return {"friedman": {"chi2": float(chi2), "p": float(pfr)},
                "wilcoxon_pairwise": wil}
    return None


def baseline_sa(ds, metrics):
    # SA needs the actual efforts; recompute baseline from the dataset
    import importlib
    if ds in ("Desharnais", "Maxwell"):
        from ml_evaluation import load_desharnais, load_maxwell
        y = (load_desharnais() if ds == "Desharnais" else load_maxwell())[1]
    else:
        from datasets_extra import load_china, load_kitchenham
        y = (load_china() if ds == "China" else load_kitchenham())[1]
    rng = np.random.default_rng(0)
    mars = np.array([np.abs(y - y[rng.integers(0, len(y), len(y))]).mean()
                     for _ in range(2000)])
    mar0, sd0 = float(mars.mean()), float(mars.std())
    sa = {m: 1 - metrics[m]["MAE"] / mar0 for m in ALTS}
    delta = {m: (mar0 - metrics[m]["MAE"]) / sd0 for m in ALTS}
    return {"baseline_MAR_p0": mar0, "SA": sa, "glass_delta": delta}


def kendall(r1, r2):
    pos = {a: i for i, a in enumerate(ALTS)}
    a = [r1.index(x) for x in ALTS]; b = [r2.index(x) for x in ALTS]
    t, _ = stats.kendalltau(a, b)
    return float(t)


def main():
    M = all_metrics()
    out = {}
    for ds, metrics in M.items():
        w_crit = scale(critic_weights(metrics))
        w_ent = scale(entropy_weights(metrics))
        w_ahp = scale(np.ones(len(ACC)) / len(ACC))
        w_anp = scale(anp_old_weights(metrics))
        prom = promethee_q(metrics, w_crit, ds)
        prom_ahp = promethee_q(metrics, w_ahp, ds)
        prom_anp = promethee_q(metrics, w_anp, ds)
        r_ahp = ranking_no_q(metrics, w_ahp)
        out[ds] = {
            "n_folds": N_FOLDS.get(ds),
            "weights_critic": w_crit,
            "weights_entropy": w_ent,
            "weights_ahp": w_ahp,
            "weights_anp_old": w_anp,
            "promethee_q_critic": prom,
            "ranking_ahp": prom_ahp["ranking"],
            "ranking_anp_supermatrix": prom_anp["ranking"],
            "ranking_critic": prom["ranking"],
            "ranking_ahp_noq": r_ahp,
            "kendall_critic_vs_ahp": kendall(prom["ranking"], prom_ahp["ranking"]),
            "kendall_anp_vs_ahp": kendall(prom_anp["ranking"], prom_ahp["ranking"]),
            "significance": significance(ds, metrics),
            "sa": baseline_sa(ds, metrics),
        }
    (HERE / "analysis_all.json").write_text(json.dumps(out, indent=2))
    for ds in out:
        o = out[ds]
        wc = o["weights_critic"]
        print(f"\n== {ds} (folds {o['n_folds']}) ==")
        print("  CRITIC w:", {k: round(v, 3) for k, v in wc.items()})
        print("  q (indiff):", {k: round(v, 2) for k, v in o['promethee_q_critic']['q'].items()})
        print("  net:", {k: round(v, 3) for k, v in o['promethee_q_critic']['net'].items()})
        print("  ranking (CRITIC+q):", " > ".join(o['promethee_q_critic']['ranking']))
        print("  tau CRITIC vs AHP:", round(o['kendall_critic_vs_ahp'], 3))
        sg = o["significance"]
        if sg:
            print("  Friedman p:", round(sg["friedman"]["p"], 3))
        sa = o["sa"]
        print("  SA:", {k: round(v * 100, 1) for k, v in sa["SA"].items()})
    print("\nwrote analysis_all.json")


if __name__ == "__main__":
    main()

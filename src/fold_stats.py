"""Significance tests and fold-level diagnostics from results/cv_folds.json.

Per dataset:
  * a check that the per-split run reproduces the pooled accuracy table;
  * Friedman test with mean ranks, and all pairwise Wilcoxon signed-rank tests
    with Holm's step-down correction (Demsar, 2006);
  * the Nadeau-Bengio corrected resampled t-test
        t = mean(d) / sqrt((1/n + n_test/n_train) * s_d^2),   df = n - 1,
    with n the total number of train/test splits (k x repeats) and
    n_test/n_train = 1/(k-1) (Nadeau & Bengio, 2003), Holm-corrected;
  * per-split MAE median, IQR and maximum, and the per-split rank distribution;
  * the cross-validation standard errors used as PROMETHEE indifference
    thresholds;
  * CRITIC computed across splits ((split, model) pairs as observations) and
    the PROMETHEE II ranking under those weights.

    python src/fold_stats.py

Writes results/fold_stats.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

import analyze_all as A
from anp_promethee_ext import ACC, ALTS

HERE = Path(__file__).resolve().parents[1] / "results"
CV = json.loads((HERE / "cv_folds.json").read_text())
OUT = HERE / "fold_stats.json"


def published(ds):
    src = A.ml if ds in A.ml else A.extra
    return src[ds]["metrics"]


def holm(pvals):
    """Holm step-down adjusted p-values, dict in -> dict out."""
    keys = sorted(pvals, key=pvals.get)
    m, run, adj = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        adj[k] = run
    return adj


def nadeau_bengio(a, b, k):
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    factor = 1.0 / n + 1.0 / (k - 1)
    s2 = d.var(ddof=1)
    t = d.mean() / np.sqrt(factor * s2)
    return {"t": float(t), "p": float(2 * stats.t.sf(abs(t), df=n - 1)),
            "n": n, "factor": factor,
            "t_uncorrected": float(d.mean() / np.sqrt(s2 / n))}


def fold_critic(fold):
    """CRITIC on fold-level observations: rows = (fold, alternative)."""
    rows = []
    for a in ALTS:
        for i in range(len(fold[a]["MAE"])):
            rows.append([-fold[a]["RMSE"][i], -fold[a]["MAE"][i], fold[a]["R2"][i]])
    S = np.array(rows)
    mn, mx = S.min(0), S.max(0)
    N = (S - mn) / np.where(mx - mn == 0, 1, mx - mn)
    out = {}
    for label, R in (("pearson", np.corrcoef(N.T)),
                     ("spearman", stats.spearmanr(S).correlation)):
        C = N.std(0, ddof=1) * (1 - R).sum(0)
        out[label] = {"weights": (C / C.sum()).tolist(),
                      "corr": np.asarray(R).tolist()}
    return out, len(rows)


def main():
    res = {}
    for ds in ("Desharnais", "Maxwell", "Kitchenham", "China"):
        if ds not in CV:
            print(f"{ds}: not in cv_folds.json yet")
            continue
        r = CV[ds]
        fold, k, n = r["fold"], r["k"], r["n_splits"]
        pub = published(ds)
        repro = {a: {c: [r["aggregate"][a][c], pub[a][c]] for c in ACC} for a in ALTS}
        max_rel = max(abs(x - y) / max(abs(y), 1e-9)
                      for a in ALTS for c in ACC for x, y in [repro[a][c]])

        mae = np.array([fold[a]["MAE"] for a in ALTS])          # 3 x n
        chi2, p_fr = stats.friedmanchisquare(*mae)
        ranks = np.apply_along_axis(stats.rankdata, 0, mae)     # rank 1 = best
        mean_rank = {a: float(ranks[i].mean()) for i, a in enumerate(ALTS)}
        rank_dist = {a: {str(j): int((ranks[i] == j).sum()) for j in (1, 2, 3)}
                     for i, a in enumerate(ALTS)}

        wil, nb = {}, {}
        for i in range(3):
            for j in range(i + 1, 3):
                key = f"{ALTS[i]} vs {ALTS[j]}"
                wil[key] = float(stats.wilcoxon(mae[i], mae[j]).pvalue)
                nb[key] = nadeau_bengio(mae[i], mae[j], k)
        wil_holm = holm(wil)
        nb_holm = holm({kk: v["p"] for kk, v in nb.items()})

        spread = {a: {"mean": float(np.mean(fold[a]["MAE"])),
                      "median": float(np.median(fold[a]["MAE"])),
                      "q1": float(np.percentile(fold[a]["MAE"], 25)),
                      "q3": float(np.percentile(fold[a]["MAE"], 75)),
                      "max": float(np.max(fold[a]["MAE"])),
                      "median_R2": float(np.median(fold[a]["R2"])),
                      "pooled_MdAE": r["aggregate"][a]["MdAE"]} for a in ALTS}

        se = {c: float(np.mean([np.std(fold[a][c]) for a in ALTS]) / np.sqrt(n))
              for c in ACC}

        fc, nobs = fold_critic(fold)
        prom = {}
        for label in ("pearson", "spearman"):
            w = A.scale(np.array(fc[label]["weights"]))
            prom[label] = A.promethee_q(pub, w, ds)

        res[ds] = {"n_splits": n, "repro_max_rel_diff": max_rel, "repro": repro,
                   "friedman": {"chi2": float(chi2), "p": float(p_fr), "mean_rank": mean_rank,
                                "rank_distribution": rank_dist},
                   "wilcoxon": {kk: {"p": wil[kk], "p_holm": wil_holm[kk]} for kk in wil},
                   "nadeau_bengio": {kk: {**nb[kk], "p_holm": nb_holm[kk]} for kk in nb},
                   "fold_mae_spread": spread, "se_thresholds": se,
                   "fold_critic": {"n_obs": nobs, **fc,
                                   "ranking": {l: prom[l]["ranking"] for l in prom},
                                   "net": {l: prom[l]["net"] for l in prom}}}

        print(f"\n== {ds}  (n = {n} splits; Table 4 reproduced to {max_rel:.2e} rel.)")
        print(f"  Friedman chi2={chi2:.2f} p={p_fr:.3f}  mean ranks",
              {a: round(v, 2) for a, v in mean_rank.items()})
        print("  rank dist (1st/2nd/3rd):", {a: list(v.values()) for a, v in rank_dist.items()})
        for kk in wil:
            print(f"  {kk:22s} Wilcoxon p={wil[kk]:.4f} Holm={wil_holm[kk]:.4f} | "
                  f"NB t={nb[kk]['t']:+.2f} p={nb[kk]['p']:.3f} Holm={nb_holm[kk]:.3f}")
        for a in ALTS:
            s = spread[a]
            print(f"  {a:9s} MAE mean={s['mean']:.0f} median={s['median']:.0f} "
                  f"IQR=[{s['q1']:.0f},{s['q3']:.0f}] max={s['max']:.0f} medR2={s['median_R2']:.2f} MdAE={s['pooled_MdAE']:.0f}")
        print("  SE thresholds", {c: round(v, 4) for c, v in se.items()})
        for l in ("pearson", "spearman"):
            print(f"  fold-CRITIC[{l}] w=", np.round(fc[l]['weights'], 3),
                  " ranking:", " > ".join(prom[l]["ranking"]))
    OUT.write_text(json.dumps(res, indent=1))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()

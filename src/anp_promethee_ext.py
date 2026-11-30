"""Shared decision structure, weights and PROMETHEE II helpers.

Five criteria in two clusters:
  * Accuracy cluster   {RMSE, MAE, R2}                 (data-driven, interdependent)
  * Usability cluster  {Interpretability, EaseOfUse}   (authors' anchored scores)

Cluster-level importance comes from a Fuzzy-AHP elicitation (consistency ratio
CR = 0.018): the usability criteria carry Interpretability 0.126 and EaseOfUse
0.081, and the accuracy cluster the remaining 0.793. Also provides the
correlation-populated ANP supermatrix (accuracy_inner_dependence), which the
paper examines as a baseline.
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"

ACC = ["RMSE", "MAE", "R2"]
COST = {"RMSE": True, "MAE": True, "R2": False}          # True = lower better
USE = ["Interpretability", "EaseOfUse"]
CRIT = ACC + USE
ALTS = ["Bagging", "Boosting", "Stacking"]

# Authors' anchored scores on Saaty's 1-9 scale (benefit; higher = better), constant
# across datasets because they describe the model type, not the data.
#   Interpretability: bagged trees expose feature importances and average a
#     single family of learners (most transparent); boosting is a sequential
#     additive model (less so); stacking adds a second meta-level over several
#     base learners (least transparent).
#   EaseOfUse: bagging has the fewest sensitive hyper-parameters; boosting
#     needs careful tuning of learning rate and stage count; stacking must
#     train several base learners plus a meta-learner with out-of-fold folds.
EXPERT = {
    "Interpretability": {"Bagging": 5.0, "Boosting": 3.0, "Stacking": 2.0},
    "EaseOfUse":        {"Bagging": 7.0, "Boosting": 5.0, "Stacking": 3.0},
}

# Usability cluster absolute weights from the Fuzzy-AHP elicitation (CR = 0.018).
USE_W = {"Interpretability": 0.126, "EaseOfUse": 0.081}
ACC_CLUSTER = 1.0 - sum(USE_W.values())                  # 0.793


def _benefit(value, crit):
    if COST.get(crit, False):
        return 1.0 / (1.0 + value if value > 0 else 1e-9)
    return max(value, 1e-6)


def accuracy_inner_dependence(metrics):
    """ANP limiting weights within the accuracy cluster (correlation-populated supermatrix)."""
    S = np.array([[_benefit(metrics[a][c], c) for c in ACC] for a in ALTS])
    Sn = S / S.sum(0)
    C = np.corrcoef(Sn.T)
    infl = np.abs(C)
    np.fill_diagonal(infl, 1.0)
    W22 = infl / infl.sum(0)
    w = np.ones(3) / 3
    for _ in range(500):
        nxt = W22 @ w
        nxt /= nxt.sum()
        if np.linalg.norm(nxt - w) < 1e-12:
            break
        w = nxt
    return w, W22, C


def global_weights(metrics):
    w_acc, W22, C = accuracy_inner_dependence(metrics)
    gw = {}
    for i, c in enumerate(ACC):
        gw[c] = float(w_acc[i] * ACC_CLUSTER)
    for c in USE:
        gw[c] = float(USE_W[c])
    # normalise defensively (should already sum to 1)
    s = sum(gw.values())
    gw = {k: v / s for k, v in gw.items()}
    return gw, W22.tolist(), C.tolist()


def decision_matrix(metrics):
    """Alternatives x 5 criteria, benefit-oriented raw values for PROMETHEE."""
    rows = {}
    for a in ALTS:
        row = {}
        for c in ACC:
            v = metrics[a][c]
            row[c] = -v if COST[c] else v                 # orient: higher better
        for c in USE:
            row[c] = EXPERT[c][a]
        rows[a] = row
    return rows


def promethee(metrics, weights):
    dm = decision_matrix(metrics)
    n = len(ALTS)
    oriented = np.array([[dm[a][c] for c in CRIT] for a in ALTS], float)
    w = np.array([weights[c] for c in CRIT])
    pref = np.zeros((n, n))
    for j in range(len(CRIT)):
        col = oriented[:, j]
        q = col.max() - col.min()
        q = q if q > 0 else 1.0
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                d = col[a] - col[b]
                pref[a, b] += w[j] * min(max(d, 0.0) / q, 1.0)
    phi_plus = pref.sum(1) / (n - 1)
    phi_minus = pref.sum(0) / (n - 1)
    phi = phi_plus - phi_minus
    order = list(np.argsort(-phi))
    return {
        "leaving": {ALTS[i]: float(phi_plus[i]) for i in range(n)},
        "entering": {ALTS[i]: float(phi_minus[i]) for i in range(n)},
        "net": {ALTS[i]: float(phi[i]) for i in range(n)},
        "ranking": [ALTS[i] for i in order],
    }


def anp_priorities(metrics, weights):
    S = np.array([[_benefit(metrics[a][c] if c in ACC else EXPERT[c][a], c)
                   for c in CRIT] for a in ALTS])
    Sn = S / S.sum(0)
    w = np.array([weights[c] for c in CRIT])
    p = Sn @ w
    p = p / p.sum()
    return {ALTS[i]: float(p[i]) for i in range(len(ALTS))}


def run(metrics):
    gw, W22, C = global_weights(metrics)
    return {
        "criteria": CRIT,
        "criteria_clusters": {"accuracy": ACC, "usability": USE},
        "cluster_weights": {"accuracy": ACC_CLUSTER, "usability": sum(USE_W.values())},
        "expert_scores": EXPERT,
        "global_weights": gw,
        "accuracy_inner_dependence_W22": W22,
        "accuracy_criteria_correlation": C,
        "promethee": promethee(metrics, gw),
        "anp_priorities": anp_priorities(metrics, gw),
    }


def main():
    ml = json.loads((HERE / "ml_results.json").read_text())
    out = {ds: run(ml[ds]["metrics"]) for ds in ml}
    (HERE / "anp_promethee5_results.json").write_text(json.dumps(out, indent=2))
    for ds in out:
        gw = out[ds]["global_weights"]
        net = out[ds]["promethee"]["net"]
        print(f"\n== {ds} ==")
        print("  weights:", {k: round(v, 3) for k, v in gw.items()})
        print("  net    :", {k: round(v, 3) for k, v in net.items()})
        print("  ranking:", " > ".join(out[ds]["promethee"]["ranking"]))
    print("\nwrote anp_promethee5_results.json")


if __name__ == "__main__":
    main()

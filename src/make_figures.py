"""Figures for the four-dataset CRITIC + PROMETHEE(q) revision.

Produces (into figures/):
  fig_weights_fix.png  three weighting schemes on Desharnais accuracy criteria
                       (equal/AHP, old |corr| supermatrix, CRITIC) -> the
                       redundancy-penalty story.
  fig_netflow4.png     PROMETHEE II net flows on all four datasets.
  fig_sa.png           Standardized Accuracy by model and dataset.
  fig_sweep.png        usability-weight sweep with crossover points.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1] / "results"
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
A = json.loads((HERE / "analysis_all.json").read_text())

ALTS = ["Bagging", "Boosting", "Stacking"]
COL = {"Bagging": "#2f6fb2", "Boosting": "#bd5320", "Stacking": "#2f855a"}
DS = ["Desharnais", "Maxwell", "Kitchenham", "China"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300})

# ---- Fig 1: weighting schemes on Desharnais accuracy criteria ----
ds = "Desharnais"
crit = ["RMSE", "MAE", "R2"]
schemes = [("Equal (AHP)", "weights_ahp", "#9aa4b5"),
           ("|corr| supermatrix", "weights_anp_old", "#c05621"),
           ("CRITIC", "weights_critic", "#3a54b4")]
fig, ax = plt.subplots(figsize=(7.4, 5.2))
x = np.arange(len(crit)); w = 0.26
for k, (lab, key, c) in enumerate(schemes):
    # renormalise the three accuracy weights to sum 1 for comparison
    vals = np.array([A[ds][key][cc] for cc in crit]); vals = vals / vals.sum()
    ax.bar(x + (k - 1) * w, vals, w, label=lab, color=c)
ax.set_xticks(x); ax.set_xticklabels(["RMSE", "MAE", "$R^2$"])
ax.set_ylabel("within-accuracy weight")
ax.set_title("CRITIC lifts the non-redundant criterion (MAE) and\n"
             "discounts the collinear RMSE and $R^2$ (Desharnais)", fontsize=10.5)
ax.legend(frameon=False, fontsize=8.5); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(FIG / "fig_weights_fix.png", bbox_inches="tight", dpi=300)
plt.close(fig)

# ---- Fig 2: net flows on all four datasets ----
# Fixed alternative order on every panel, so the panels compare.
fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.4))
for ax, ds in zip(axes.ravel(), DS):
    net = A[ds]["promethee_q_critic"]["net"]
    win = max(net, key=net.get)
    vals = [net[a] for a in ALTS]
    bars = ax.bar(ALTS, vals, color=[COL[a] for a in ALTS],
                  edgecolor=["black" if a == win else "none" for a in ALTS], linewidth=1.2)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_title(f"{ds}  (winner: {win})", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25); ax.set_ylim(-1.05, 1.05)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.11),
                f"{v:+.2f}", ha="center", fontsize=8.5)
axes[0, 0].set_ylabel("net flow $\\phi$"); axes[1, 0].set_ylabel("net flow $\\phi$")
fig.suptitle("PROMETHEE II (CRITIC weights, noise-aware thresholds)", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "fig_netflow4.png", bbox_inches="tight", dpi=300)
plt.close(fig)

# ---- Fig 3: Standardized Accuracy, broken axis for Kitchenham Stacking ----
fig, (ax, axb) = plt.subplots(2, 1, figsize=(8.0, 5.8), sharex=True,
                              gridspec_kw={"height_ratios": [5, 1.3], "hspace": 0.08})
x = np.arange(len(DS)); w = 0.25
for i, a in enumerate(ALTS):
    vals = [A[ds]["sa"]["SA"][a] * 100 for ds in DS]
    for axx in (ax, axb):
        bars = axx.bar(x + (i - 1) * w, vals, w, label=a if axx is ax else None, color=COL[a])
    for xi, v in zip(x + (i - 1) * w, vals):
        if v < -30:
            axb.text(xi, v - 6, f"{v:.0f}%", ha="center", va="top", fontsize=8)
ax.set_ylim(-30, 80); axb.set_ylim(-140, -110)
ax.spines["bottom"].set_visible(False); axb.spines["top"].set_visible(False)
ax.tick_params(bottom=False)
d = .008
for yy, axx in ((0, ax), (1, axb)):
    kw = dict(transform=axx.transAxes, color="k", clip_on=False, lw=0.8)
    axx.plot((-d, +d), (yy - 4 * d, yy + 4 * d), **kw)
ax.axhline(0, color="#888", lw=0.8)
axb.set_xticks(x); axb.set_xticklabels(DS)
ax.set_ylabel("Standardized Accuracy (%)")
ax.set_title("SA vs random guessing (above 0 = better than baseline)", fontsize=10.5)
ax.legend(frameon=False, fontsize=8.5); ax.grid(axis="y", alpha=0.25)
fig.savefig(FIG / "fig_sa.png", bbox_inches="tight", dpi=300)
plt.close(fig)

# ---- Fig 5: usability-weight sweep with crossover points ----
R = json.loads((HERE / "mcdm_analyses.json").read_text())
u0 = R["u_elicited"]
fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.4), sharex=True, sharey=True)
for ax, ds in zip(axes.ravel(), DS):
    rows = R["datasets"][ds]["sweep"]
    u = [r["u"] for r in rows]
    for a in ALTS:
        ax.plot(u, [r[a] for r in rows], color=COL[a], lw=1.8, label=a)
    ax.axvline(u0, color="#555", ls="--", lw=0.9)
    for c in R["datasets"][ds]["crossovers"]:
        ax.axvline(c["u"], color="#c0392b", ls=":", lw=1.1)
        ax.text(c["u"] + 0.015, 0.92, f"u = {c['u']:.3f}", fontsize=7.5, color="#c0392b",
                rotation=90, va="top")
    ax.axhline(0, color="#aaa", lw=0.6)
    ax.set_title(ds, fontsize=10.5); ax.grid(alpha=0.2); ax.set_ylim(-1.05, 1.05)
axes[0, 0].text(u0 + 0.015, -0.98, f"elicited u = {u0:.3f}", fontsize=7.5, color="#555")
for ax in axes[1]:
    ax.set_xlabel("total usability weight u")
for ax in axes[:, 0]:
    ax.set_ylabel("net flow $\\phi$")
axes[0, 1].legend(frameon=False, fontsize=8.5, loc="lower right")
fig.suptitle("Sensitivity of the PROMETHEE II net flows to the usability weight", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "fig_sweep.png", bbox_inches="tight", dpi=300)
plt.close(fig)

print("wrote fig_weights_fix, fig_netflow4, fig_sa, fig_sweep")

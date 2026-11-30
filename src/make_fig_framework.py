"""Framework flow diagram (Figure 1)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parents[1] / "results"
OUT = HERE / "figures" / "fig_framework.png"

STEPS = [
    "1.  Benchmark data\n(Desharnais, Maxwell, Kitchenham, China)",
    "2.  Repeated $k$-fold cross-validation\nof Bagging, Boosting, Stacking",
    "3.  Weight criteria: CRITIC (redundancy-aware)\n"
    "for RMSE, MAE, $R^2$;  Fuzzy-AHP for\ninterpretability and ease of use",
    "4.  Noise-aware PROMETHEE II net flows $\\phi$\n"
    "(differences within CV standard error are ties)",
    "5.  Ranking $\\rightarrow$ selected model\n(per environment) + sensitivity analysis",
]

BOX_H = [0.9, 0.9, 1.15, 0.9, 0.9]
GAP = 0.42

fig, ax = plt.subplots(figsize=(6.4, 6.6))
total = sum(BOX_H) + GAP * (len(STEPS) - 1)
y = total

for i, (text, h) in enumerate(zip(STEPS, BOX_H)):
    y_top = y
    y -= h
    ax.add_patch(
        FancyBboxPatch(
            (0.04, y), 0.92, h,
            boxstyle="round,pad=0.012,rounding_size=0.06",
            linewidth=1.1, edgecolor="#222222", facecolor="#f7f7f7",
        )
    )
    ax.text(0.5, y + h / 2, text, ha="center", va="center",
            fontsize=10.5, family="serif", linespacing=1.5)
    if i < len(STEPS) - 1:
        ax.add_patch(
            FancyArrowPatch(
                (0.5, y), (0.5, y - GAP),
                arrowstyle="-|>", mutation_scale=14,
                linewidth=1.1, color="#222222",
            )
        )
    y -= GAP

ax.set_xlim(0, 1)
ax.set_ylim(-0.05, total + 0.05)
ax.axis("off")
fig.tight_layout(pad=0.2)
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}")

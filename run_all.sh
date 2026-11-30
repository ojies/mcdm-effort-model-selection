#!/usr/bin/env bash
# Regenerate every result and figure from the raw data in data/.
# Step 1 trains all models and is the slow step (roughly an hour on 8 cores);
# its output, results/cv_folds.json, is included, so steps 2-7 can be run on
# their own in about a minute.
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" != "--skip-training" ]]; then
  python3 src/cv_folds.py                 # 1. per-split cross-validation
fi
python3 src/pooled_metrics.py             # 2. pooled accuracy tables
python3 src/analyze_all.py                # 3. CRITIC weights, PROMETHEE II, SA
python3 src/crosscheck.py                 # 4. TOPSIS / VIKOR / one-line baselines
python3 src/fold_stats.py                 # 5. significance tests, fold-level CRITIC
python3 src/mcdm_analyses.py              # 6. decomposition, Proposition 1, sweep
python3 src/make_figures.py               # 7. figures
python3 src/make_fig_framework.py
# Optional robustness check (retrains; slow):  python3 src/eval_smearing.py

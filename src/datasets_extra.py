"""Loaders for the two additional effort-estimation benchmarks (ARFF).

China (n=499) and Kitchenham (n=145), stored in data/ as ARFF from the
public DASE mirror of the tera-PROMISE / SEACRAFT repositories. Both return
(X, y) with numeric feature matrix and effort target, categorical columns
one-hot encoded, rows with missing or non-positive effort dropped.
"""
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data"


def _read_arff(path):
    """Minimal ARFF reader: returns (DataFrame, attribute names)."""
    names, rows, in_data = [], [], False
    for line in Path(path).read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if low.startswith("@attribute"):
            names.append(s.split()[1].strip("'\""))
        elif low.startswith("@data"):
            in_data = True
        elif in_data and not s.startswith("@"):
            rows.append([c.strip() for c in s.split(",")])
    return pd.DataFrame(rows, columns=names)


def _finish(df, target, cat):
    y = pd.to_numeric(df[target], errors="coerce")
    feat = [c for c in df.columns if c != target]
    num = [c for c in feat if c not in cat]
    Xnum = df[num].apply(pd.to_numeric, errors="coerce")
    parts = [Xnum]
    if cat:
        parts.append(pd.get_dummies(df[cat].astype(str), drop_first=True))
    X = pd.concat(parts, axis=1)
    keep = X.notna().all(1) & y.notna() & (y > 0)
    return X[keep].to_numpy(float), y[keep].to_numpy(float)


def load_china():
    df = _read_arff(RAW / "china.arff")
    return _finish(df, target="Effort", cat=["Resource", "DevType"])


def load_kitchenham():
    df = _read_arff(RAW / "kitchenham.arff")
    # attributes: Actual.duration, Adjusted.function.points, First.estimate,
    # Actual.effort
    target = [c for c in df.columns if "effort" in c.lower()][0]
    return _finish(df, target=target, cat=[])


if __name__ == "__main__":
    for name, fn in [("China", load_china), ("Kitchenham", load_kitchenham)]:
        X, y = fn()
        print(f"{name}: n={len(y)}, d={X.shape[1]}, "
              f"effort range {y.min():.0f}-{y.max():.0f}")

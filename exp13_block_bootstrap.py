"""
EXPERIMENT 13 - Uncertainty that respects overlapping, time-correlated windows.

Adjacent 0.5 s windows are correlated, so an i.i.d. bootstrap understates
uncertainty. We fit the RF once per view on the first 75% of each class
timeline (the paper's chronological hold-out) and resample the test windows
in contiguous blocks, within each class, to get a 95% interval for macro-F1.
Block lengths of 10, 20 and 40 windows (5 s, 10 s, 20 s) show how much the
interval depends on the block size; an i.i.d. bootstrap (block length 1) is
shown for contrast.

Input : results/features_ds1.parquet
Output: results/block_bootstrap.txt
"""
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

OUT = "results"; RNG = 42; B = 2000
df = pd.read_parquet(os.path.join(OUT, "features_ds1.parquet"))
meta = ["label", "cls", "bin_idx", "t_start"]
allcols = [c for c in df.columns if c not in meta]
VIEWS = {"physical-only": [c for c in allcols if c.startswith("phys_")],
         "cyber-only": [c for c in allcols if c.startswith("cyb_")],
         "fusion": allcols}
y = df["label"].values

frac = np.empty(len(df))
for c in df["cls"].unique():
    idx = df.index[df["cls"] == c].values
    order = idx[np.argsort(df.loc[idx, "bin_idx"].values)]
    frac[order] = np.arange(len(order)) / len(order)
te = frac >= 0.75

# test windows per class, in time order
test_by_class = []
for c in sorted(df["cls"].unique()):
    idx = df.index[(df["cls"] == c) & te].values
    test_by_class.append(idx[np.argsort(df.loc[idx, "bin_idx"].values)])

def block_sample(rng, L):
    out = []
    for idx in test_by_class:
        n = len(idx); k = int(np.ceil(n / L))
        starts = rng.integers(0, max(n - L, 0) + 1, size=k)
        s = np.concatenate([idx[st:st + L] for st in starts])[:n]
        out.append(s)
    return np.concatenate(out)

lines = ["BLOCK BOOTSTRAP 95% INTERVALS, macro-F1 on the 75/25 chronological hold-out (dataset 1)",
         f"{B} resamples per cell; blocks drawn within each class in time order", ""]
for view, cols in VIEWS.items():
    X = df[cols].values
    m = RandomForestClassifier(n_estimators=300, random_state=RNG, n_jobs=-1, class_weight="balanced")
    m.fit(X[~te], y[~te])
    pred = pd.Series(m.predict(X), index=df.index)
    point = f1_score(y[te], pred[te], average="macro")
    parts = [f"{view:14s} point={point:.3f}"]
    for L in [1, 10, 20, 40]:
        rng = np.random.default_rng(7)
        s = np.array([f1_score(y[i], pred.values[i], average="macro")
                      for i in (block_sample(rng, L) for _ in range(B))])
        lo, hi = np.percentile(s, [2.5, 97.5])
        parts.append(f"L={L:2d}: [{lo:.3f}, {hi:.3f}]")
    lines.append("  ".join(parts))
txt = "\n".join(lines)
open(os.path.join(OUT, "block_bootstrap.txt"), "w").write(txt + "\n")
print(txt)

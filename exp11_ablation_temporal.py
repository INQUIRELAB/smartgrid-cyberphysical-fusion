"""
EXPERIMENT 11 - Single-domain ablations under temporal protocols.

Repeats the physical-only / cyber-only / fusion comparison, previously reported
only under shuffled CV, under the same rolling-origin protocol as exp8 and the
strict 75/25 chronological hold-out. Same RF settings and per-class time order
as exp8_rolling_origin.py, so numbers are directly comparable.

Input : results/features_ds1.parquet (from build_features.py)
Output: results/ablation_temporal.txt, results/ablation_temporal.csv
"""
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

OUT = "results"; RNG = 42
df = pd.read_parquet(os.path.join(OUT, "features_ds1.parquet"))
meta = ["label", "cls", "bin_idx", "t_start"]
allcols = [c for c in df.columns if c not in meta]
VIEWS = {
    "physical-only": [c for c in allcols if c.startswith("phys_")],
    "cyber-only":    [c for c in allcols if c.startswith("cyb_")],
    "fusion":        allcols,
}
y = df["label"].values

def rf():
    return RandomForestClassifier(n_estimators=300, random_state=RNG,
                                  n_jobs=-1, class_weight="balanced")

# per-class time order, identical to exp8
frac = np.empty(len(df))
for c in df["cls"].unique():
    idx = df.index[df["cls"] == c].values
    order = idx[np.argsort(df.loc[idx, "bin_idx"].values)]
    frac[order] = np.arange(len(order)) / len(order)

origins = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
TEST_W = 0.15
rows = []
for view, cols in VIEWS.items():
    X = df[cols].values
    # shuffled 5-fold CV (reference, as in the paper)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
    shuf = f1_score(y, cross_val_predict(rf(), X, y, cv=skf), average="macro")
    # rolling-origin
    ro = []
    for o in origins:
        tr = frac < o
        te = (frac >= o) & (frac < min(o + TEST_W, 1.0))
        m = rf(); m.fit(X[tr], y[tr])
        ro.append(f1_score(y[te], m.predict(X[te]), average="macro"))
    ro = np.array(ro)
    # strict 75/25 chronological hold-out
    te = frac >= 0.75
    m = rf(); m.fit(X[~te], y[~te])
    hold = f1_score(y[te], m.predict(X[te]), average="macro")
    rows.append({"view": view, "n_features": len(cols),
                 "shuffled_cv": shuf, "rolling_mean": ro.mean(), "rolling_std": ro.std(),
                 "rolling_min": ro.min(), "rolling_max": ro.max(),
                 "holdout_75_25": hold, "holdout_n": int(te.sum())})

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "ablation_temporal.csv"), index=False)
lines = ["SINGLE-DOMAIN ABLATIONS UNDER TEMPORAL PROTOCOLS (dataset 1, RF)"]
for r in rows:
    lines.append(f"{r['view']:14s} ({r['n_features']:2d} feat)  shuffled={r['shuffled_cv']:.3f}  "
                 f"rolling={r['rolling_mean']:.3f} +/- {r['rolling_std']:.3f} "
                 f"[{r['rolling_min']:.3f}, {r['rolling_max']:.3f}]  "
                 f"hold-out={r['holdout_75_25']:.3f} (n={r['holdout_n']})")
txt = "\n".join(lines)
with open(os.path.join(OUT, "ablation_temporal.txt"), "w") as f:
    f.write(txt + "\n")
print(txt)

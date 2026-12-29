"""
EXPERIMENT 19 - Recompute the adaptive and adaptive-joint feature-space attacks on dataset 1 (replaces the values in regen_robustness_spectrum.py).

Threat model as in the paper (Eqs. eq:atk and eq:cset): the attacker queries the deployed
Random Forest and perturbs each test window within an L-infinity ball of eps standard
deviations per feature, physical features only (adaptive) or physical and network features
(adaptive joint), eps = 0.10. Search: (1, lambda) evolution strategy with lambda = 14 and
8 generations (112 queries per window, the same budget as the IEEE 14-bus evasion),
minimizing the forest's probability of the true class. Defense: adversarial training with
the same attack run on the training windows. Repeated over 5 seeds of the stratified
75/25 split; macro-F1 mean and 95% t-interval.

Input : results/features_ds1.parquet      Output: results/exp19_adaptive.txt, results/exp19_adaptive.csv
Usage : python3 exp19_adaptive_attacks.py [seeds...]     (default 0 1 2 3 4; appends per seed, resumable)
        python3 exp19_adaptive_attacks.py --selftest
"""
import os, sys, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
EPS, LAM, GENS = 0.10, 14, 8

def rf(seed): return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1, class_weight="balanced")

def attack(clf, X, y, mask, sd, seed):
    """Batched (1,lambda)-ES: every window keeps its own parent; one predict_proba call per generation."""
    rng = np.random.default_rng(seed); cls = list(clf.classes_); yi = np.array([cls.index(v) for v in y])
    n, d = X.shape; bound = EPS*sd*mask; parent = np.zeros((n, d)); step = 0.6*bound
    best_p = clf.predict_proba(X)[np.arange(n), yi]; best = X.copy()
    for g in range(GENS):
        cand = np.clip(parent[:, None, :] + step[None, None, :]*rng.normal(size=(n, LAM, d)), -bound, bound)
        P = clf.predict_proba((X[:, None, :] + cand).reshape(-1, d)).reshape(n, LAM, -1)[np.arange(n)[:, None], :, yi[:, None]]
        P = P.reshape(n, LAM); j = P.argmin(1); pj = P[np.arange(n), j]
        parent = cand[np.arange(n), j]; step = step*0.9
        imp = pj < best_p; best_p[imp] = pj[imp]; best[imp] = X[imp] + parent[imp]
    return best

def one_seed(X, y, phys, seed):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    sd = Xtr.std(0); mP = phys.astype(float); mJ = np.ones(X.shape[1])
    clf = rf(seed).fit(Xtr, ytr); row = {"seed": seed, "clean": f1_score(yte, clf.predict(Xte), average="macro")}
    for name, mask in (("adaptive", mP), ("adaptive_joint", mJ)):
        Xa = attack(clf, Xte, yte, mask, sd, 1000 + seed)
        row[name] = f1_score(yte, clf.predict(Xa), average="macro")
        Xadv_tr = attack(clf, Xtr, ytr, mask, sd, 2000 + seed)          # adversarial training set
        dfd = rf(seed).fit(np.vstack([Xtr, Xadv_tr]), np.r_[ytr, ytr])
        Xa2 = attack(dfd, Xte, yte, mask, sd, 3000 + seed)               # attack the defended model itself
        row[name + "_defended"] = f1_score(yte, dfd.predict(Xa2), average="macro")
        row[name + "_defended_clean"] = f1_score(yte, dfd.predict(Xte), average="macro")
    return row

def summarize(rows):
    from scipy import stats
    d = pd.DataFrame(rows); n = len(d); out = [f"EXP19: adaptive feature-space attacks on dataset 1, eps={EPS}, {LAM*GENS} queries/window, {n} seeds"]
    for c in d.columns[1:]:
        m, s = d[c].mean(), d[c].std(ddof=1) if n > 1 else 0.0; h = stats.t.ppf(.975, n-1)*s/np.sqrt(n) if n > 1 else float("nan")
        out.append(f"{c:26s} mean={m:.3f}  95% CI [{m-h:.3f}, {m+h:.3f}]  range [{d[c].min():.3f}, {d[c].max():.3f}]")
    return "\n".join(out)

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        rng = np.random.default_rng(0); X = rng.normal(size=(600, 10)); y = np.array(list("abc"))[(X[:, 0] + X[:, 5] > 0).astype(int) + (X[:, 1] > 1)]
        rows = [one_seed(X, y, np.arange(10) < 6, s) for s in (0, 1)]; print(summarize(rows)); sys.exit()
    df = pd.read_parquet("results/features_ds1.parquet"); meta = ["label", "cls", "bin_idx", "t_start"]
    cols = [c for c in df.columns if c not in meta]; X = df[cols].values; y = df["label"].values
    phys = np.array([c.startswith("phys_") for c in cols]); assert phys.sum() == 22, phys.sum()
    f = "results/exp19_adaptive.csv"; done = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
    for s in seeds:
        if len(done) and s in set(done.seed): continue
        done = pd.concat([done, pd.DataFrame([one_seed(X, y, phys, s)])]); done.to_csv(f, index=False); print("seed", s, "done", flush=True)
    txt = summarize(done.to_dict("records")); open("results/exp19_adaptive.txt", "w").write(txt + "\n"); print(txt)

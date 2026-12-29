"""
EXPERIMENT 24 - Seed-level records for the random-search, transferred-gradient and smoothing rows.
Definitions follow adversarial_robustness.py and advanced_experiments.py: only physical features, eps = 0.10 training standard
deviations, attack windows only (benign windows are left unchanged), random search keeps the best of 80 draws, PGD takes 12 steps of
eps/4 on a 128-64 perceptron and is transferred to the forest. "Adversarially trained" adds uniformly perturbed attack windows.
Randomized smoothing: Gaussian noise (0.10 sd, all features), majority vote of 50, and the
exp19 adaptive attack (1,14) x 8 run directly on the smoothed classifier, all windows. Five stratified 75/25 splits, as exp19.
Output: results/exp24_robustness_seeds.csv. Usage: python3 exp24_robustness_seeds.py <features_ds1.parquet> <out.csv> seeds...
"""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
EPS = 0.10
df = pd.read_parquet(sys.argv[1]); cols = [c for c in df.columns if c not in ("label", "cls", "bin_idx", "t_start")]; XX, yy = df[cols].values.astype(float), df["label"].values
ph = np.array([i for i, c in enumerate(cols) if c.startswith("phys_")]); assert len(ph) == 22
rf = lambda s: RandomForestClassifier(300, random_state=s, n_jobs=-1, class_weight="balanced")
def pgd(net, X, y):
    W, b, lab = net.coefs_, net.intercepts_, list(net.classes_); yi = np.array([lab.index(v) for v in y]); A = X.copy()
    for _ in range(12):
        a, z = A, []
        for i in range(len(W)):
            h = a@W[i]+b[i]
            if i < len(W)-1: z.append(h); a = np.maximum(h, 0)
        p = np.exp(h-h.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p[np.arange(len(X)), yi] -= 1; d = p
        for i in range(len(W)-1, -1, -1): d = d@W[i].T; d = d*(z[i-1] > 0) if i else d
        A[:, ph] = X[:, ph]+np.clip(A[:, ph]+EPS/4*np.sign(d[:, ph])-X[:, ph], -EPS, EPS)
    return A
def rs(clf, X, y, rng, K=80):
    P = np.repeat(X, K, 0); P[:, ph] += rng.uniform(-EPS, EPS, (len(P), len(ph))); lab = list(clf.classes_); t = np.repeat([lab.index(v) for v in y], K)
    j = clf.predict_proba(P)[np.arange(len(P)), t].reshape(-1, K).argmin(1); return P.reshape(len(X), K, -1)[np.arange(len(X)), j]
class Smooth:
    def __init__(s, clf, n, rng): s.c, s.n, s.r, s.classes_ = clf, n, rng, clf.classes_
    def votes(s, X):
        out = []
        for B in np.array_split(X, max(1, len(X)//1500)):
            v = s.c.predict(np.repeat(B, s.n, 0)+s.r.normal(0, .10, (len(B)*s.n, X.shape[1]))).reshape(len(B), s.n); out.append((v[:, :, None] == s.classes_).mean(1))
        return np.concatenate(out)
    predict = lambda s, X: s.classes_[s.votes(X).argmax(1)]
def adapt(score, X, y, lab, rng):
    yi = np.array([lab.index(v) for v in y]); n, d = X.shape; bound = np.zeros(d); bound[ph] = EPS; par = np.zeros((n, d)); st = .6*bound; bp = score(X)[np.arange(n), yi]; best = X.copy()
    for g in range(8):
        c = np.clip(par[:, None]+st*rng.normal(size=(n, 14, d)), -bound, bound); P = score((X[:, None]+c).reshape(-1, d)).reshape(n, 14, -1)[np.arange(n), :, yi]
        j = P.argmin(1); pj = P[np.arange(n), j]; par = c[np.arange(n), j]; st = st*.9; k = pj < bp; bp[k] = pj[k]; best[k] = X[k]+par[k]
    return best
for s in map(int, sys.argv[3:]):
    Xa, Xb, ya, yb = train_test_split(XX, yy, test_size=.25, random_state=s, stratify=yy); m, sd = Xa.mean(0), Xa.std(0); sd[sd == 0] = 1; Xa, Xb = (Xa-m)/sd, (Xb-m)/sd
    r = np.random.default_rng(100+s); c = rf(s).fit(Xa, ya); k = ya != "benign"; E = Xa[k].copy(); E[:, ph] += r.uniform(-EPS, EPS, (k.sum(), len(ph))); d = rf(s).fit(np.vstack([Xa, E]), np.r_[ya, ya[k]])
    net = MLPClassifier((128, 64), max_iter=600, random_state=s).fit(Xa, ya); q = yb != "benign"; F = lambda clf, X: f1_score(yb, clf.predict(X), average="macro"); w = {"seed": s, "clean": F(c, Xb), "clean_adv": F(d, Xb)}
    for nm, clf in (("", c), ("_adv", d)):
        Z = Xb.copy(); Z[q] = rs(clf, Xb[q], yb[q], r); w["random"+nm] = F(clf, Z); Z = Xb.copy(); Z[q] = pgd(net, Xb[q], yb[q]); w["pgd"+nm] = F(clf, Z)
    S = Smooth(c, 50, r); p = S.predict(Xb); w["smooth_clean"] = f1_score(yb, p, average="macro"); w["smooth_benign_fpr"] = np.mean(p[~q] != "benign"); w["plain_benign_fpr"] = np.mean(c.predict(Xb)[~q] != "benign")
    w["smooth_adaptive"] = F(S, adapt(S.votes, Xb, yb, list(c.classes_), r)); pd.DataFrame([w]).to_csv(sys.argv[2], mode="a", header=not os.path.exists(sys.argv[2]), index=False); print({a: round(float(b), 3) for a, b in w.items()}, flush=True)

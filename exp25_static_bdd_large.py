"""Experiment 25: static bad-data tests on 2,000 matched benign/attacked snapshots.
Uses the network, measurement model, estimator and tests of exp5_ac_stealth_temporal.py unchanged.
Replaces the 20-snapshot figures behind Table 7. Run from the project folder."""
import numpy as np, os
import exp5_ac_stealth_temporal as e
from scipy.stats import ks_2samp, beta
from sklearn.metrics import roc_auc_score
N = 2000; rng = np.random.default_rng(2025)
X, Z, _ = e.run_series(64); k3 = e.NONSLACK.index(3); d = np.deg2rad(4.0)   # code index 3 = IEEE bus 4
idx = rng.integers(0, 64, N); R = np.empty((N, 7))
for n, k in enumerate(idx):
    xt = X[k]; xa = xt.copy(); xa[k3] += d; a = e.h(xa) - e.h(xt); v, w = rng.normal(0, e.sig, (2, e.M))
    z = Z[k] + v; xh, H = e.wls(z, xt); J0, l0 = e.bdd(z, xh, H)
    xg, H = e.wls(z + a, xt); J1, l1 = e.bdd(z + a, xg, H)              # same noise
    z2 = Z[k] + a + w; x2, H = e.wls(z2, xt); J2, l2 = e.bdd(z2, x2, H)  # independent noise
    R[n] = J0, l0, J1, l1, J2, l2, np.rad2deg(xg[k3] - xt[k3])
def rate(b):
    s = int(b.sum()); return f"{s}/{N} = {100*s/N:.1f}% [{100*beta.ppf(.025,s,N-s+1):.1f}, {100*beta.ppf(.975,s+1,N-s):.1f}]"
out = [f"snapshots {N}, chi-square threshold {e.CHI2_THR:.1f}, LNR threshold {e.LNR_THR}; attack +4 deg on IEEE bus 4",
 f"altered measurements: {(np.abs(a) > 1e-9).sum()} of {e.M}"]
for nm, j, l in (("benign", 0, 1), ("attacked, same noise", 2, 3), ("attacked, independent noise", 4, 5)):
    out += [f"{nm}: mean J {R[:,j].mean():.2f}, mean max LNR {R[:,l].mean():.2f}",
            f"   chi-square flags {rate(R[:,j] > e.CHI2_THR)}; LNR flags {rate(R[:,l] > e.LNR_THR)}"]
y = np.r_[np.zeros(N), np.ones(N)]
out += [f"same noise: median |dJ| {np.median(np.abs(R[:,2]-R[:,0])):.2f}, 99th pct {np.quantile(np.abs(R[:,2]-R[:,0]), .99):.2f}, max {np.abs(R[:,2]-R[:,0]).max():.2f}",
 f"independent noise: KS p {ks_2samp(R[:,0], R[:,4]).pvalue:.2f} (J), {ks_2samp(R[:,1], R[:,5]).pvalue:.2f} (LNR); AUC {roc_auc_score(y, np.r_[R[:,0], R[:,4]]):.3f} (J), {roc_auc_score(y, np.r_[R[:,1], R[:,5]]):.3f} (LNR)",
 f"mean shift of estimated angle {R[:,6].mean():.2f} deg"]
os.makedirs("results", exist_ok=True); open("results/exp25_static_bdd_large.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))

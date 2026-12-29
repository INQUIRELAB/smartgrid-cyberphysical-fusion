"""
EXPERIMENT 20 - Benign-only, attack-free rule for the manifold dimension K.
Rule: keep a principal component when its variance in the benign estimated states exceeds C times the
estimation-noise variance along it, C = 2. The noise covariance is the weighted least-squares one,
(H'WH)^-1, known from the meter accuracies; no attacked data and no false-alarm counts enter.
Applied to the exp16 (nominal) and exp17 (mixed demand) fit sets; C = 1.5 and 3 show sensitivity.
Saves results/exp20/G.npy (noise covariance) and prints the selected K and its cached scores.
"""
import os, types, numpy as np
os.makedirs("results/exp20", exist_ok=True); g = "results/exp20/G.npy"
if not os.path.exists(g):
    src = open("exp6_manifold_detector.py").read(); ns = {}; exec(src.split("# module-level benign pool")[0], ns); m = types.SimpleNamespace(**ns)
    x = np.load("results/exp16/pool_1001.npz")["X"]; np.save(g, np.mean([np.linalg.inv((lambda H: H.T*m.W@H)(m.jac(v))) for v in x[::40]], 0))
G = np.load(g)
def select(fit, C):
    X = fit.reshape(-1, 27); sd = np.maximum(X.std(0), 5e-3); Z = (X-X.mean(0))/sd; _, s, Vt = np.linalg.svd(Z-Z.mean(0), full_matrices=False)
    lam = s**2/len(X); noise = np.einsum("ij,jk,ik->i", Vt/sd, G, Vt/sd); ok = lam > C*noise
    return int(np.argmin(ok)) if not ok.all() else 27, lam/noise
if __name__ == "__main__":
    for nm, f in (("exp16 nominal", "results/exp16/fit.npy"), ("exp17 mixed demand", "results/exp17/fit.npy")):
        F = np.load(f); print(nm, F.shape, {C: select(F, C)[0] for C in (1.5, 2, 3)}, "signal/noise by component:", np.round(select(F, 2)[1], 1))
    print("target-angle noise sd (deg):", np.rad2deg(np.sqrt(G[2, 2])))

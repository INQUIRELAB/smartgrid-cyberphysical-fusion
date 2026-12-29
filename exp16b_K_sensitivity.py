"""
EXPERIMENT 16b - Sensitivity of the independent-history slow-ramp result to K.
Re-scores the cached exp16 streams (each load history redraws the bus phases) at every K, and repeats
the benign-only K selection on random splits of benign streams to see how stable the choice is.
No attacked data are used to choose K. Output: results/exp16b_K_sensitivity.txt
"""
import numpy as np
D = "results/exp16"; T0, TGT = 24, 2; ld = lambda n: np.load(f"{D}/{n}.npy")
def cus(z):
    p = np.zeros(len(z)); q = np.zeros(len(z)); o = []
    for t in range(T0, z.shape[1]): p = np.maximum(0, p + z[:, t] - .5); q = np.minimum(0, q + z[:, t] + .5); o.append(np.maximum(p, -q))
    return np.array(o).T.max(1)
mad = lambda v: 1.4826*np.median(np.abs(v - np.median(v)))
def wil(k, n, z=1.96):
    p = k/n; d = 1+z*z/n; c = p+z*z/(2*n); h = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)); return f"[{(c-h)/d:.2f},{(c+h)/d:.2f}]"
fit, ref, cal, far = ld("fit").reshape(-1, 27), ld("ref")[0], ld("cal"), ld("far"); cv = np.concatenate([ld("cvA"), ld("cvB")])
A = {r: ld(f"atk_{r}") for r in (0.1, 0.05, 0.02)}
mu, sd = fit.mean(0), np.maximum(fit.std(0), 5e-3); Z = (fit-mu)/sd; zm = Z.mean(0); Z = Z - zm; _, s, Vt = np.linalg.svd(Z, full_matrices=False); cum = np.cumsum(s**2)/np.sum(s**2)
def rho(X, K): q = (X-mu)/sd - zm; return np.linalg.norm(q - q@Vt[:K].T@Vt[:K], axis=-1)
KS = [2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 22, 24, 26]; out = ["EXP16b: manifold test on exp16 streams (independent histories, phases redrawn), by K", "  K   variance  FAR on 400 test streams   det 0.10  det 0.05  det 0.02 deg/step"]
for K in KS:
    r = rho(ref, K)[10:]; m, sc = np.median(r), mad(r); f = lambda X: cus((rho(X, K)-m)/sc); H = np.quantile(f(cal), .95); k = int((f(far) > H).sum())
    out.append(f" {K:2d}   {cum[K-1]:.4f}   {k/400:.3f} {wil(k,400)}        " + "      ".join(f"{(f(A[x])>H).mean():.2f}" for x in A))
rng = np.random.default_rng(0); picks = []; allb = np.concatenate([cv, cal]); G = [2, 3, 4, 6, 8, 10, 12, 16, 21]; S = {}
for K in G: r0 = rho(cv[:60].reshape(-1, 27), K); S[K] = cus((rho(allb, K)-np.median(r0))/mad(r0))
for _ in range(500):
    i = rng.permutation(len(allb)); a, b = i[:60], i[60:120]; picks.append(min(G, key=lambda K: abs(np.mean(S[K][b] > np.quantile(S[K][a], .95))-.05)))
out += ["", "benign-only selection rule repeated on 500 random splits of 60+60 benign streams; share of splits choosing each K:", "  " + "  ".join(f"K={K}: {picks.count(K)/500:.2f}" for K in G)]
t = "\n".join(out); print(t); open("results/exp16b_K_sensitivity.txt", "w").write(t+"\n")

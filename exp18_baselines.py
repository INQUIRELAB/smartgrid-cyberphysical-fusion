"""
EXPERIMENT 18 - Representative temporal, subspace and topology-aware baselines.

Re-scores the cached exp16 streams (independent load histories for fit, calibration and
test; AC-exact ramps) with established detectors, all calibrated to the same 5% per-stream
false-alarm target on the 600 calibration streams and run through the same two-sided
cumulative sum (slack 0.5) over the 24 monitored steps:

 Temporal (forecasting-aided):
   holt      Holt forecast error of the target angle (the paper's temporal test)
   kalman    constant-velocity Kalman filter on the target angle, normalized innovation;
             process and measurement noise fitted by likelihood on the benign fit histories
   fase      multivariate innovation test: Mahalanobis norm of one-step state changes
 Subspace:
   pca       the paper's spatial test (standardized PCA residual, K as in exp16)
   hotelling Hotelling T^2 inside the PCA subspace
   rpca      low-rank plus sparse split (principal component pursuit) of the benign fit,
             residual to the low-rank part (in the spirit of Liu et al. 2014);
             rank chosen on benign streams only, by the same rule as K
 Topology-aware:
   graph     energy of the angle deviations in the upper half of the graph-Laplacian spectrum
             of the 14-bus network (graph signal processing, NOT a learned graph neural
             network: say so in the paper)
Also printed: Wilson 95% intervals for the false-alarm rate, and the threshold-free AUC,
because achieved false-alarm rates differ between detectors.

No new simulation. Output: results/exp18_baselines.txt
Usage: python3 exp18_baselines.py           (needs results/exp16/*.npy and exp6_manifold_detector.py)
       python3 exp18_baselines.py --selftest (synthetic data, checks the code only)
"""
import sys, numpy as np
T, T0, SLACK, WARM = 48, 24, 0.5, 10
RATES = [0.5, 0.25, 0.1, 0.05, 0.02]

def mad(v): return max(1.4826*np.median(np.abs(v - np.median(v))), 1e-9)
def cusum(z, start=T0):
    Sp = Sn = 0.0; out = np.zeros(len(z))
    for k in range(start, len(z)):
        Sp = max(0.0, Sp + z[k] - SLACK); Sn = min(0.0, Sn + z[k] + SLACK); out[k] = max(Sp, -Sn)
    return out
def holt(series, al=0.4, be=0.15):
    lv, tr = series[0], 0.0; inn = np.zeros(len(series))
    for k in range(1, len(series)):
        inn[k] = series[k] - (lv + tr); old = lv
        lv = al*series[k] + (1-al)*(lv + tr); tr = be*(lv - old) + (1-be)*tr
    return inn
def kalman(series, q, r, loglik=False):
    """Constant-velocity Kalman filter; returns innovation / sqrt(innovation variance)."""
    F = np.array([[1, 1], [0, 1.]]); Q = q*np.array([[.25, .5], [.5, 1.]]); Hm = np.array([[1, 0.]]); ll = 0.0
    x = np.array([series[0], 0.]); P = np.eye(2); out = np.zeros(len(series))
    for k in range(1, len(series)):
        x = F@x; P = F@P@F.T + Q
        S = (Hm@P@Hm.T)[0, 0] + r; v = series[k] - x[0]; out[k] = v/np.sqrt(S)
        if k > WARM: ll -= 0.5*(np.log(S) + v*v/S)
        Kg = (P@Hm.T)[:, 0]/S; x = x + Kg*v; P = (np.eye(2) - np.outer(Kg, Hm[0]))@P
    return ll if loglik else out
def fit_kalman(series_list):
    """q and r by maximum likelihood over a log grid, on benign histories only."""
    v = np.mean([np.var(np.diff(s)) for s in series_list]); G = 10.0**np.arange(-5, 1.01, 0.5)
    return max(((sum(kalman(s, a*v, b*v, True) for s in series_list), a*v, b*v) for a in G for b in G))[1:]

def rpca(M, lam=None, iters=200, tol=1e-7):
    """Principal component pursuit by inexact augmented Lagrange multipliers."""
    m, n = M.shape; lam = lam or 1/np.sqrt(max(m, n)); Y = M/np.maximum(np.linalg.norm(M, 2), np.abs(M).max()/lam)
    mu = 1.25/np.linalg.norm(M, 2); L = np.zeros_like(M); S = np.zeros_like(M)
    for _ in range(iters):
        U, s, Vt = np.linalg.svd(M - S + Y/mu, full_matrices=False); s = np.maximum(s - 1/mu, 0); L = (U*s)@Vt
        R = M - L + Y/mu; S = np.sign(R)*np.maximum(np.abs(R) - lam/mu, 0)
        Z = M - L - S; Y = Y + mu*Z; mu = min(mu*1.5, 1e7)
        if np.linalg.norm(Z)/max(np.linalg.norm(M), 1e-12) < tol: break
    return L, S

_CACHE = {}
def build_detectors(fit, ref, K, tgt, nth, lap, rank):
    X = fit.reshape(-1, fit.shape[-1]); mu = X.mean(0); sd = np.maximum(X.std(0), 5e-3)
    Z = (X - mu)/sd; zm = Z.mean(0); Vt = np.linalg.svd(Z - zm, full_matrices=False)[2]; Vk = Vt[:K]
    lam_k = np.var((Z - zm)@Vk.T, axis=0) + 1e-9
    if id(fit) not in _CACHE: _CACHE[id(fit)] = (rpca(Z - zm)[0], fit_kalman([np.rad2deg(h[:, tgt]) for h in fit]))   # slow fits, done once
    Lr, (kq, kr) = _CACHE[id(fit)]; Vr = np.linalg.svd(Lr, full_matrices=False)[2]
    Vr = Vr[:rank]
    w, U = np.linalg.eigh(lap); Uh = U[:, nth//2:]        # upper half of the graph spectrum
    D = np.diff(fit, axis=1).reshape(-1, fit.shape[-1]); Cinv = np.linalg.pinv(np.cov(D.T) + 1e-9*np.eye(D.shape[1]))
    def raw(Xs):
        q = (Xs - mu)/sd - zm; ang = np.rad2deg(Xs[:, tgt])
        d = np.vstack([np.zeros(Xs.shape[1]), np.diff(Xs, axis=0)])
        th = np.rad2deg(Xs[:, :nth] - mu[:nth])
        return {"holt": holt(ang), "kalman": kalman(ang, kq, kr),
                "fase": np.sqrt(np.einsum("ij,jk,ik->i", d, Cinv, d)),
                "pca": np.linalg.norm(q - q@Vk.T@Vk, axis=1),
                "hotelling": np.sqrt((((q@Vk.T)**2)/lam_k).sum(1)),
                "rpca": np.linalg.norm(q - q@Vr.T@Vr, axis=1),
                "graph": np.linalg.norm(th@Uh, axis=1)}
    r0 = raw(ref); scale = {k: (np.median(v[WARM:]), mad(v[WARM:])) for k, v in r0.items()}
    for k in ("holt", "kalman"): scale[k] = (0.0, mad(r0[k][WARM:]))
    def series(Xs):
        return {k: cusum((v - scale[k][0])/scale[k][1]) for k, v in raw(Xs).items()}
    return series, {"rpca_rank": rank, "K": K, "kalman_qr": (kq, kr)}

def wilson(k, n, z=1.96):
    p = k/n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)); return (c-h)/d, (c+h)/d
def auc(pos, neg): return float(np.mean((pos[:, None] > neg[None]) + 0.5*(pos[:, None] == neg[None])))

def run(fit, ref, cal, far, atk, K, tgt, nth, lap):
    # layout guard: fit must be (histories, steps, states); a flattened array would silently mix histories
    nx = fit.shape[-1]
    assert fit.ndim == 3, f"fit has shape {fit.shape}; reshape to (histories, steps, states) first"
    assert ref.ndim == 2 and all(A.ndim == 3 and A.shape[1:] == (T, nx) for A in [cal, far, *atk.values()])
    peak1 = lambda ser, A, k: np.array([ser(X)[k][T0:].max() for X in A])
    # rank of the low-rank part: benign streams only, same rule as K; those 120 streams are then left out of calibration
    best = None
    for rank in [c for c in (2, 3, 4, 6, 8, 10, 12, 16, 21) if c < nx]:
        ser, _ = build_detectors(fit, ref, K, tgt, nth, lap, rank)
        gap = abs(np.mean(peak1(ser, cal[60:120], "rpca") > np.quantile(peak1(ser, cal[:60], "rpca"), 0.95)) - 0.05)
        if best is None or gap < best[0] - 1e-12: best = (gap, rank)
    cal = cal[120:]; series, info = build_detectors(fit, ref, K, tgt, nth, lap, best[1])
    def peak(A):
        S = [series(X) for X in A]; return {k: np.array([s[k][T0:].max() for s in S]) for k in S[0]}
    c = peak(cal); H = {k: np.quantile(v, 0.95) for k, v in c.items()}
    f = peak(far); det = {r: peak(atk[r]) for r in RATES}
    out = [f"K={info['K']}, robust-PCA rank={info['rpca_rank']}, Kalman q,r={info['kalman_qr'][0]:.2e},{info['kalman_qr'][1]:.2e}; "
           f"thresholds on {len(cal)} calibration streams, 5% target",
           "detection probability", "detector     FAR(test) [95% CI]     " + "  ".join(f"{r:>5}" for r in RATES)]
    for k in H:
        n = int(np.sum(f[k] > H[k])); lo, hi = wilson(n, len(far))
        out.append(f"{k:11s}  {n/len(far):.3f} [{lo:.3f},{hi:.3f}]   " + "  ".join(f"{np.mean(det[r][k] > H[k]):5.2f}" for r in RATES))
    out += ["AUC (threshold-free)"] + [f"{k:35s} " + "  ".join(f"{auc(det[r][k], f[k]):5.2f}" for r in RATES) for k in H]
    return "\n".join(out)

def laplacian_14bus(m):
    """Unweighted graph Laplacian over non-slack angle states, built from the testbed network."""
    net = m.net; non = list(m.NONSLACK); idx = {b: i for i, b in enumerate(non)}; n = len(non); L = np.zeros((n, n))
    edges = [(int(a), int(b)) for a, b in zip(net.line.from_bus, net.line.to_bus)] + \
            [(int(a), int(b)) for a, b in zip(net.trafo.hv_bus, net.trafo.lv_bus)]
    for a, b in edges:
        for u, v in ((a, b), (b, a)):
            if u in idx: L[idx[u], idx[u]] += 1
            if u in idx and v in idx: L[idx[u], idx[v]] -= 1
    return L

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        rng = np.random.default_rng(0); nx, nth = 27, 13
        B = rng.normal(size=(nx, 4))
        gen = lambda n, L=T, ramp=0: np.array([[B@rng.normal(size=4)*0.01 + rng.normal(0, 1e-3, nx)
                                                 + (np.eye(nx)[3]*np.deg2rad(min(ramp*max(i-T0, 0), 4))) for i in range(L)] for _ in range(n)])
        lap = np.diag(np.full(nth, 2.)) - np.eye(nth, k=1) - np.eye(nth, k=-1)
        print(run(gen(40, 60), gen(1, 120)[0], gen(200), gen(100), {r: gen(20, ramp=r) for r in RATES}, 6, 3, nth, lap)); sys.exit()
    import types
    src = open("exp6_manifold_detector.py").read(); ns = {}
    exec(src.split("# module-level benign pool")[0], ns); m = types.SimpleNamespace(**ns)
    D = "results/exp16"; ld = lambda n: np.load(f"{D}/{n}.npy")
    Kline = [l for l in open("results/exp16_results.txt") if l.startswith("K=")][0]; K = int(Kline.split()[0][2:])
    assert m.NTH == len(m.NONSLACK), "angle-state layout assumption failed; check x_from_pf ordering"
    txt = "EXP18: baselines on the exp16 streams (IEEE 14-bus AC, independent histories)\n" + \
          run(ld("fit"), ld("ref")[0], ld("cal"), ld("far"), {r: ld(f"atk_{r}") for r in RATES}, K, m.tgt, m.NTH, laplacian_14bus(m))
    open("results/exp18_baselines.txt", "w").write(txt + "\n"); print(txt)

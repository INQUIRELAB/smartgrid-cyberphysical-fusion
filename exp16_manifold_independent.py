"""
EXPERIMENT 16 - Slow-ramp benchmark with independent load histories.

exp6 / exp6_submission draw the manifold fit, the calibration streams and the test
streams from windows of ONE 280-step load history. Here each role gets its own
independent histories from the same load_scales process:
  fit pools 1001-1008, calibration pools 2001-2008, test pools 3001-3008.
Everything else is exp6 unchanged: AC WLS estimator, K grid and benign-only CV,
robust scaling, Holt + two-sided CUSUM (k=0.5), 48-step streams (24 monitored),
5% per-stream false-alarm target, fusion by normalized maximum, AC-exact ramps to 4 deg.
Resumable: run repeatedly; each call extends the caches within a time budget.
Output: results/exp16/*.npy, results/exp16_results.txt
"""
import os, sys, time, json, numpy as np
t_start = time.time(); BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 140
import exp6_manifold_detector as m
D = "results/exp16"; T, T0 = m.T, m.T0
FIT, CAL, TEST = range(1001, 1009), range(2001, 2009), range(3001, 3009)
RATES = [0.5, 0.25, 0.1, 0.05, 0.02]; NT = 50; DELTA = 4.0
def left(): return BUDGET - (time.time() - t_start)

def pool(s):
    f = f"{D}/pool_{s}.npz"
    if not os.path.exists(f):
        X, Z = m.build_pool(m.NPOOL, np.random.default_rng(s)); np.savez(f, X=X, Z=Z)
    d = np.load(f); return d["X"], d["Z"]

def stream(P, rng, L=T, attack=None):
    Xp, Zp = P; st = int(rng.integers(0, len(Xp) - L)); out = np.empty((L, m.NX)); xprev = Xp[st]
    for i in range(L):
        z = Zp[st+i] + rng.normal(0, m.sig)
        if attack is not None and i >= T0: z = z + attack(Xp[st+i], i)
        xprev, _ = m.wls_fast(z, xprev); out[i] = xprev
    return out

def grow(name, n, make):
    f = f"{D}/{name}.npy"; A = list(np.load(f)) if os.path.exists(f) else []
    while len(A) < n and left() > 15:
        A.append(make(len(A))); 
        if len(A) % 20 == 0: np.save(f, np.array(A))
    np.save(f, np.array(A)); return len(A) >= n

def ramp_attack(rr):
    return lambda x, i: m.ac_exact_attack(x, np.deg2rad(min(rr*(i-T0), DELTA)))

# 1. pools
for s in list(FIT) + list(CAL) + list(TEST):
    if left() < 30: print("budget used (pools); run again"); sys.exit()
    pool(s)
pools = {s: pool(s) for s in list(FIT) + list(CAL) + list(TEST)}
def from_(group, seed0, attack=None, L=T):
    def mk(i):
        rng = np.random.default_rng(seed0 + i); g = list(group)
        return stream(pools[g[i % len(g)]], rng, L, attack)
    return mk
# 2. stream caches
done = grow("fit", 40, from_(FIT, 40000, L=60))
done &= grow("ref", 1, from_(FIT, 41000, L=120))
done &= grow("cvA", 60, from_(list(CAL)[:4], 42000))
done &= grow("cvB", 60, from_(list(CAL)[4:], 43000))
done &= grow("cal", 600, from_(CAL, 44000))
done &= grow("far", 400, from_(TEST, 45000))
for j, rr in enumerate(RATES):
    done &= grow(f"atk_{rr}", NT, from_(TEST, 46000 + 1000*j, attack=ramp_attack(rr)))
if not done: print(f"budget used (streams); run again"); sys.exit()

# 3. detectors (exp6 definitions, refitted on the fit pools)
Xtr = np.load(f"{D}/fit.npy").reshape(-1, m.NX)
mu = Xtr.mean(0); sd = np.maximum(Xtr.std(0), 5e-3); Zc = (Xtr - mu)/sd; Zm = Zc.mean(0)
_, _, Vt = np.linalg.svd(Zc - Zm, full_matrices=False)
def rho(X, Vk): z = (X - mu)/sd - Zm; return np.linalg.norm(z - z @ Vk.T @ Vk, axis=1)
def mad(v): return max(1.4826*np.median(np.abs(v - np.median(v))), 1e-6)
cvA, cvB = np.load(f"{D}/cvA.npy"), np.load(f"{D}/cvB.npy")
best = None
for K in [2, 3, 4, 6, 8, 10, 12, 16, 21]:
    Vk = Vt[:K]; r0 = rho(np.vstack(cvA), Vk); mr, sr = np.median(r0), mad(r0)
    sa = np.array([m.cusum_series((rho(A, Vk) - mr)/sr, T0)[T0:].max() for A in cvA])
    H = np.quantile(sa, 0.95); fb = np.mean([m.cusum_series((rho(B, Vk) - mr)/sr, T0)[T0:].max() > H for B in cvB])
    if best is None or abs(fb - 0.05) < abs(best[1] - 0.05): best = (K, fb)
K = best[0]; Vk = Vt[:K]
ref = np.load(f"{D}/ref.npy")[0]; inn0 = m.holt_innov(np.rad2deg(ref[:, m.tgt]))[m.WARM:]; r0 = rho(ref, Vk)[m.WARM:]
si, mr, sr = mad(inn0), np.median(r0), mad(r0)
def series(X):
    return (m.cusum_series(m.holt_innov(np.rad2deg(X[:, m.tgt]))/si, T0),
            m.cusum_series((rho(X, Vk) - mr)/sr, T0))
def maxes(arr): return np.array([[s[T0:].max() for s in series(X)] for X in arr])
cal = maxes(np.load(f"{D}/cal.npy")); Ht, Hm = np.quantile(cal[:, 0], .95), np.quantile(cal[:, 1], .95)
Hf = np.quantile(np.maximum(cal[:, 0]/Ht, cal[:, 1]/Hm), .95)
fa = maxes(np.load(f"{D}/far.npy"))
far = [np.mean(fa[:, 0] > Ht), np.mean(fa[:, 1] > Hm), np.mean(np.maximum(fa[:, 0]/Ht, fa[:, 1]/Hm) > Hf)]
def wilson(k, n, z=1.96):
    p = k/n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)); return (c-h)/d, (c+h)/d
L = ["EXP16: IEEE 14-bus slow-ramp benchmark with INDEPENDENT load histories for fit / calibration / test",
     f"K={K} by benign CV (held-out FAR {best[1]:.3f}); thresholds on 600 calibration streams",
     f"achieved FAR on 400 test-history benign streams: temporal {far[0]:.3f}, manifold {far[1]:.3f}, fused {far[2]:.3f}", "",
     " ramp(deg/step)  temporal            manifold            fused               median delay T/M/F (steps)"]
for rr in RATES:
    A = np.load(f"{D}/atk_{rr}.npy"); cells = []; dl = []
    for j, (key, H) in enumerate([("t", Ht), ("m", Hm), ("f", Hf)]):
        hits = []
        for X in A:
            ct, cm = series(X); s = ct/Ht*Ht if j == 0 else (cm if j == 1 else np.maximum(ct/Ht, cm/Hm))
            idx = np.where(s[T0:] > H)[0]; hits.append(idx[0] if len(idx) else -1)
        hits = np.array(hits); k = int((hits >= 0).sum()); lo, hi = wilson(k, len(A))
        cells.append(f"{k/len(A):.2f} [{lo:.2f},{hi:.2f}]"); dl.append(f"{np.median(hits[hits>=0]):.0f}" if k else "-")
    L.append(f"   {rr:5.2f}        " + "   ".join(f"{c:17s}" for c in cells) + "   " + "/".join(dl))
t = "\n".join(L); open("results/exp16_results.txt", "w").write(t + "\n"); print(t)

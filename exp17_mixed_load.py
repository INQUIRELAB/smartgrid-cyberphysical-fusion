"""
EXPERIMENT 17 - Load-level shift for the manifold detector.

Same end-to-end AC benchmark as exp16 (independent load histories for fit,
calibration and test), now with demand multipliers 0.8, 1.0 and 1.2 applied to
whole histories. Two detectors are compared on the same test streams:
  A. nominal-only: exp16's detector (fit and calibration at 1.0 demand only);
  B. mixed-load: fit and calibration histories cover 0.8, 1.0 and 1.2 demand.
Per test demand level: benign false-alarm rate, and detection and median delay
for AC-exact ramps at 0.10, 0.05 and 0.02 deg/step (target bias 4 deg).
Histories: fit 5001-5004, calibration 6001-6004, test 7001-7004, each at the
three demand levels. Resumable, run repeatedly.
Output: results/exp17/*, results/exp17_results.txt
"""
import os, sys, time, numpy as np
t_start = time.time(); BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 110
import types
_src = open("exp6_manifold_detector.py").read()
_ns = {}
exec(_src.split("# module-level benign pool")[0] + "\n" + _src[_src.index("WARM = 10"):_src.index("def detector_stats")]
     + "\nT = 48; T0 = 24; NPOOL = 280\n", _ns)
m = types.SimpleNamespace(**_ns)   # exp6 definitions without its module-level runs
D = "results/exp17"; D16 = "results/exp16"; T, T0 = m.T, m.T0
LEVELS = [0.8, 1.0, 1.2]; FIT, CAL, TEST = range(5001, 5005), range(6001, 6005), range(7001, 7005)
RATES = [0.1, 0.05, 0.02]; NT = 50; NFAR = 150; DELTA = 4.0
def left(): return BUDGET - (time.time() - t_start)

def pool(s, lev):
    f = f"{D}/pool_{s}_{lev}.npz"
    if not os.path.exists(f):
        S = m.load_scales(m.NPOOL, np.random.default_rng(s)) * lev
        X = np.empty((m.NPOOL, m.NX)); Z = np.empty((m.NPOOL, len(m.sig)))
        for t in range(m.NPOOL):
            m.net.load.p_mw = m.bp*S[t]; m.net.load.q_mvar = m.bq*S[t]
            m.pp.runpp(m.net, init="results" if t else "auto")
            X[t] = m.e.x_from_pf(m.net); Z[t] = m.h(X[t])
        np.savez(f, X=X, Z=Z)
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
    while len(A) < n and left() > 12:
        A.append(make(len(A)))
        if len(A) % 20 == 0: np.save(f, np.array(A))
    np.save(f, np.array(A)); return len(A) >= n

def ramp(rr): return lambda x, i: m.ac_exact_attack(x, np.deg2rad(min(rr*(i-T0), DELTA)))

keys = [(s, l) for s in list(FIT) + list(CAL) + list(TEST) for l in LEVELS]
for k in keys:
    if left() < 30: print("budget used (pools); run again"); sys.exit()
    pool(*k)
P = {k: pool(*k) for k in keys}
def mk(group, seed0, levels, attack=None, L=T):
    combos = [(s, l) for s in group for l in levels]
    return lambda i: stream(P[combos[i % len(combos)]], np.random.default_rng(seed0 + i), L, attack)
done = grow("fit", 48, mk(FIT, 50000, LEVELS, L=60))
done &= grow("ref", 3, mk(FIT, 51000, LEVELS, L=120))
done &= grow("cvA", 60, mk(list(CAL)[:2], 52000, LEVELS))
done &= grow("cvB", 60, mk(list(CAL)[2:], 53000, LEVELS))
done &= grow("cal", 600, mk(CAL, 54000, LEVELS))
for li, lev in enumerate(LEVELS):
    done &= grow(f"far_{lev}", NFAR, mk(TEST, 55000 + 1000*li, [lev]))
    for j, rr in enumerate(RATES):
        done &= grow(f"atk_{lev}_{rr}", NT, mk(TEST, 60000 + 1000*(3*li + j), [lev], ramp(rr)))
if not done: print("budget used (streams); run again"); sys.exit()

def mad(v): return max(1.4826*np.median(np.abs(v - np.median(v))), 1e-6)
def build(fit, cvA, cvB, refs, cal):
    Xtr = fit.reshape(-1, m.NX); mu = Xtr.mean(0); sd = np.maximum(Xtr.std(0), 5e-3)
    Zc = (Xtr - mu)/sd; Zm = Zc.mean(0); Vt = np.linalg.svd(Zc - Zm, full_matrices=False)[2]
    def rho(X, Vk): z = (X - mu)/sd - Zm; return np.linalg.norm(z - z @ Vk.T @ Vk, axis=1)
    best = None
    for K in [2, 3, 4, 6, 8, 10, 12, 16, 21]:
        Vk = Vt[:K]; r0 = rho(np.vstack(cvA), Vk); mr, sr = np.median(r0), mad(r0)
        sa = np.array([m.cusum_series((rho(A, Vk) - mr)/sr, T0)[T0:].max() for A in cvA]); H = np.quantile(sa, .95)
        fb = np.mean([m.cusum_series((rho(B, Vk) - mr)/sr, T0)[T0:].max() > H for B in cvB])
        if best is None or abs(fb - .05) < abs(best[1] - .05): best = (K, fb)
    Vk = Vt[:best[0]]
    inn = np.concatenate([m.holt_innov(np.rad2deg(R[:, m.tgt]))[m.WARM:] for R in refs])
    rr0 = np.concatenate([rho(R, Vk)[m.WARM:] for R in refs]); si, mr, sr = mad(inn), np.median(rr0), mad(rr0)
    def series(X):
        ct = m.cusum_series(m.holt_innov(np.rad2deg(X[:, m.tgt]))/si, T0); cm = m.cusum_series((rho(X, Vk) - mr)/sr, T0)
        return ct, cm
    c = np.array([[s[T0:].max() for s in series(X)] for X in cal])
    Ht, Hm = np.quantile(c[:, 0], .95), np.quantile(c[:, 1], .95); Hf = np.quantile(np.maximum(c[:, 0]/Ht, c[:, 1]/Hm), .95)
    def first(X):
        ct, cm = series(X); out = []
        for s, H in ((ct, Ht), (cm, Hm), (np.maximum(ct/Ht, cm/Hm), Hf)):
            idx = np.where(s[T0:] > H)[0]; out.append(idx[0] if len(idx) else -1)
        return out
    return best[0], first

ld = lambda d, n: np.load(f"{d}/{n}.npy")
dets = {"A nominal-only": build(ld(D16, "fit"), ld(D16, "cvA"), ld(D16, "cvB"), ld(D16, "ref"), ld(D16, "cal")),
        "B mixed-load":   build(ld(D, "fit"), ld(D, "cvA"), ld(D, "cvB"), ld(D, "ref"), ld(D, "cal"))}
L = ["EXP17: demand shift, independent histories; cells are temporal / manifold / fused"]
for name, (K, first) in dets.items():
    L.append(f"\n{name} detector (K={K})")
    for lev in LEVELS:
        fa = np.array([first(X) for X in ld(D, f"far_{lev}")]) >= 0
        L.append(f"  demand {lev:.1f}: benign FAR " + " / ".join(f"{v:.2f}" for v in fa.mean(0)))
        for rr in RATES:
            h = np.array([first(X) for X in ld(D, f"atk_{lev}_{rr}")])
            det = (h >= 0).mean(0); dl = [np.median(h[h[:, j] >= 0, j]) if (h[:, j] >= 0).any() else np.nan for j in range(3)]
            L.append(f"     ramp {rr:4.2f}: detect " + " / ".join(f"{v:.2f}" for v in det) + "   median delay " + " / ".join("-" if np.isnan(v) else f"{v:.0f}" for v in dl))
t = "\n".join(L); open("results/exp17_results.txt", "w").write(t + "\n"); print(t)

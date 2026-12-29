"""
EXPERIMENT 22 - Does slow-ramp detection depend on which bus angle is attacked?
The code's TARGET_BUS = 3 is a zero-based pandapower index, i.e. IEEE bus 4 (47.8 MW load), while the
paper calls it bus 3. Here AC-exact ramps are run end to end (WLS at every step) on the exp16 test
histories for a chosen target; detector, thresholds and streams follow exp16.
Usage: python3 exp22_target_bus.py <pandapower bus index> <rate> [n]   appends results/exp22_target_bus.csv
"""
import sys, os, types, numpy as np
src = open("exp6_manifold_detector.py").read(); ns = {}; exec(src.split("# module-level benign pool")[0], ns); m = types.SimpleNamespace(**ns)
D = "results/exp16"; T0 = 24; ld = lambda n: np.load(f"{D}/{n}.npy"); bus, rate = int(sys.argv[1]), float(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 50; j = m.NONSLACK.index(bus)
P = [np.load(f"{D}/pool_{s}.npz") for s in range(3001, 3009)]; P = [(p["X"], p["Z"]) for p in P]; A = []
for i in range(n):
    r = np.random.default_rng(49000+i); X, Zc = P[i % 8]; st = int(r.integers(0, len(X)-48)); xp = X[st]; o = []
    for k in range(48):
        z = Zc[st+k] + r.normal(0, m.sig); b = np.deg2rad(min(rate*max(k-T0, 0), 4))
        if b > 0: xa = X[st+k].copy(); xa[j] += b; z = z + m.h(xa) - m.h(X[st+k])
        xp, _ = m.wls_fast(z, xp); o.append(xp)
    A.append(o)
A = np.array(A); fit, ref, cal = ld("fit").reshape(-1, 27), ld("ref")[0], ld("cal")
def cus(z):
    p = np.zeros(len(z)); q = np.zeros(len(z)); o = []
    for t in range(T0, z.shape[1]): p = np.maximum(0, p+z[:, t]-.5); q = np.minimum(0, q+z[:, t]+.5); o.append(np.maximum(p, -q))
    return np.array(o).T.max(1)
mad = lambda v: 1.4826*np.median(np.abs(v-np.median(v)))
mu, sd = fit.mean(0), np.maximum(fit.std(0), 5e-3); Z = (fit-mu)/sd; zm = Z.mean(0); Vt = np.linalg.svd(Z-zm, full_matrices=False)[2]
f0 = "results/exp22_target_bus.csv"; new = not os.path.exists(f0)
with open(f0, "a") as f:
    if new: f.write("pp_index,ieee_bus,rate,K,n,detected\n")
    for K in (6, 10, 12, 16, 18, 20):
        rho = lambda X: (lambda q: np.linalg.norm(q-q@Vt[:K].T@Vt[:K], axis=-1))((X-mu)/sd-zm)
        a = rho(ref)[10:]; md, s = np.median(a), mad(a); g = lambda X: cus((rho(X)-md)/s); H = np.quantile(g(cal), .95); d = int((g(A) > H).sum())
        f.write(f"{bus},{bus+1},{rate},{K},{n},{d}\n"); print(f"IEEE bus {bus+1} rate {rate} K={K}: {d}/{n}")

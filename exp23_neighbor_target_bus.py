"""
EXPERIMENT 23 - Does prediction from electrical neighbors cover the manifold test's blind spot at IEEE bus 3?
Regenerates the exp22 attack streams (same seeds, AC-exact ramps, WLS at every step, exp16 test histories) for a
chosen target bus and scores two monitors with the same calibration: 600 benign streams, 95th percentile, slack 0.5.
  neighbors : ridge regression (penalty 1, each angle from voltages and angles of adjacent buses, RMS of scaled residuals)
  manifold  : PCA residual at K=12
  either    : maximum of the two threshold-normalized sums with its own recalibrated threshold
Usage: python3 exp23_neighbor_target_bus.py <pandapower index> <rate>    appends results/exp23_neighbor_target_bus.csv
       python3 exp23_neighbor_target_bus.py benign                       false alarms on 400 test streams
"""
import sys, os, types, numpy as np, pandapower.networks as pn
D = "results/exp16"; T0 = 24; ld = lambda n: np.load(f"{D}/{n}.npy")
fit, ref, cal, far = ld("fit").reshape(-1, 27), ld("ref"), ld("cal"), ld("far")
mad = lambda v: 1.4826*np.median(np.abs(v-np.median(v)))
def cus(z):
    p = np.zeros(len(z)); q = np.zeros(len(z)); o = []
    for t in range(T0, z.shape[1]): p = np.maximum(0, p+z[:, t]-.5); q = np.minimum(0, q+z[:, t]+.5); o.append(np.maximum(p, -q))
    return np.array(o).T
mu, sd = fit.mean(0), np.maximum(fit.std(0), 5e-3); Z = (fit-mu)/sd; zm = Z.mean(0); Z = Z-zm; V = np.linalg.svd(Z, full_matrices=False)[2][:12]
net = pn.case14(); idx = list(range(1, 14)); A = np.zeros((14, 14))
for df, a, b in ((net.line, "from_bus", "to_bus"), (net.trafo, "hv_bus", "lv_bus")):
    for i, j in df[[a, b]].values: A[int(i), int(j)] = A[int(j), int(i)] = 1
G = Z.T@Z; C = np.eye(27, 13); col = idx + list(range(14))
for j, b in enumerate(idx):
    p = [h for h, u in enumerate(col) if A[b, u]]; C[p, j] = -np.linalg.solve(G[np.ix_(p, p)]+np.eye(len(p)), G[p, j])
C = C/np.maximum((Z@C).std(0), 1e-6); nz = lambda X: (X-mu)/sd-zm
raw = {"neighbors": lambda X: np.sqrt(np.mean((nz(X)@C)**2, -1)), "manifold": lambda X: np.linalg.norm(nz(X)-nz(X)@V.T@V, axis=-1)}
S = {}
for k, f in raw.items(): r = f(ref)[:, 10:]; S[k] = (np.median(r), mad(r))
g = lambda k, X: cus((raw[k](X)-S[k][0])/S[k][1]); H = {k: np.quantile(g(k, cal).max(1), .95) for k in raw}
both = lambda X: np.maximum(g("neighbors", X)/H["neighbors"], g("manifold", X)/H["manifold"]); Hb = np.quantile(both(cal).max(1), .95)
def hits(X): return {**{k: int((g(k, X).max(1) > H[k]).sum()) for k in raw}, "either": int((both(X).max(1) > Hb).sum())}
out = "results/exp23_neighbor_target_bus.csv"
if sys.argv[1] == "benign": h = hits(far); line = f"benign,0,400,{h['neighbors']},{h['manifold']},{h['either']}"
else:
    bus, rate = int(sys.argv[1]), float(sys.argv[2]); src = open("exp6_manifold_detector.py").read(); ns = {}; exec(src.split("# module-level benign pool")[0], ns); m = types.SimpleNamespace(**ns)
    j = m.NONSLACK.index(bus); P = [np.load(f"{D}/pool_{s}.npz") for s in range(3001, 3009)]; P = [(p["X"], p["Z"]) for p in P]; B = []
    for i in range(50):
        r = np.random.default_rng(49000+i); X, Zc = P[i % 8]; st = int(r.integers(0, len(X)-48)); xp = X[st]; o = []
        for k in range(48):
            z = Zc[st+k]+r.normal(0, m.sig); b = np.deg2rad(min(rate*max(k-T0, 0), 4))
            if b > 0: xa = X[st+k].copy(); xa[j] += b; z = z+m.h(xa)-m.h(X[st+k])
            xp, _ = m.wls_fast(z, xp); o.append(xp)
        B.append(o)
    h = hits(np.array(B)); line = f"{bus+1},{rate},50,{h['neighbors']},{h['manifold']},{h['either']}"
if not os.path.exists(out): open(out, "w").write("ieee_bus,rate,n,neighbors,manifold,either\n")
open(out, "a").write(line+"\n"); print(line)

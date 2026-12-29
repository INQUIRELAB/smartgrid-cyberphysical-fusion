"""How many measurements each injection alters, and which limits can be checked."""
import types, numpy as np, pandapower.networks as nw
src = open("exp6_manifold_detector.py").read(); ns = {}; exec(src.split("# module-level benign pool")[0], ns); m = types.SimpleNamespace(**ns)
X = np.load("results/exp16/pool_3001.npz")["X"][::40]
for b in (0.46, 4.0):
    A = np.array([m.ac_exact_attack(x, np.deg2rad(b)) for x in X]); print(f"AC-exact, bias {b} deg: measurements changed (|a|>1e-9) {np.unique((abs(A)>1e-9).sum(1))} of {A.shape[1]}; changed by more than 3 sigma {np.median((abs(A)>3*m.sig).sum(1)):.0f}; voltage magnitudes changed {int((abs(A[:,:14])>1e-9).sum())}; largest change {abs(A).max():.3f} pu")
src3 = open("exp3_run.py").read(); n3 = {}; exec(src3[:src3.index("TARGET=0")], n3); H, OBS, n = n3["H"], n3["OBS"], n3["n"]
r = np.random.default_rng(0); C = r.uniform(-.09, .09, (500, n)); C[:, 0] = .14; a = C@H.T; print("DC evasion: branch flows changed", np.unique((abs(a)>1e-9).sum(1)), "of", len(H), "; metered changed", np.unique((abs(a[:, OBS])>1e-9).sum(1)), "of", len(OBS))
Z = n3["make_states"](500, r); print("largest |flow| pu: benign median %.2f, attacked median %.2f" % (np.median(abs(Z).max(1)), np.median(abs(Z+a).max(1))))
c = nw.case14(); print("case14 line ratings max_i_ka:", c.line.max_i_ka.unique(), "trafo sn_mva:", c.trafo.sn_mva.unique(), "vm limits:", c.bus.min_vm_pu.unique(), c.bus.max_vm_pu.unique())

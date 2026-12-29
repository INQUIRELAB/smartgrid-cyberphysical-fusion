"""
EXPERIMENT 17b - Is the mixed-load failure caused by the K choice?
Re-scores the cached exp17 streams with the mixed-load detector at fixed K = 6, 12 and 16
instead of the benign-CV choice (K=2). No new simulation. Output: results/exp17b_results.txt
"""
import numpy as np
src = open("exp17_mixed_load.py").read()
src = src.replace("Vk = Vt[:best[0]]", "Vk = Vt[:(FK or best[0])]").replace("return best[0], first", "return (FK or best[0]), first")
FK = None
exec(src.split("ld = lambda d, n")[0], globals())
ld = lambda d, n: np.load(f"{d}/{n}.npy")
L = ["EXP17b: mixed-load detector with fixed K; cells are temporal / manifold / fused"]
for FK in [6, 12, 16, 20]:
    K, first = build(ld(D, "fit"), ld(D, "cvA"), ld(D, "cvB"), ld(D, "ref"), ld(D, "cal"))
    L.append(f"\nmixed-load, K={K}")
    for lev in LEVELS:
        fa = (np.array([first(X) for X in ld(D, f"far_{lev}")]) >= 0).mean(0)
        row = f"  demand {lev:.1f}: FAR " + " / ".join(f"{v:.2f}" for v in fa)
        for rr in RATES:
            h = (np.array([first(X) for X in ld(D, f"atk_{lev}_{rr}")]) >= 0).mean(0)
            row += f" | {rr:.2f}: " + "/".join(f"{v:.2f}" for v in h)
        L.append(row)
t = "\n".join(L); open("results/exp17b_results.txt", "w").write(t + "\n"); print(t)

"""Figures of the revised paper. Run after exp16, exp19, exp23, exp24 and exp5. Reads and writes results/."""
import re, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
O = "results/"; plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}); B, R, G, GY, OR = "#1565C0", "#C62828", "#2E7D32", "#757575", "#EF6C00"
rows = [l for l in open("results/exp16_results.txt") if re.match(r"\s+0\.\d\d\s", l)]; rate = np.array([float(l.split()[0]) for l in rows])
V = np.array([[[float(x) for x in q] for q in re.findall(r"(\d\.\d\d) \[(\d\.\d\d),(\d\.\d\d)\]", l)] for l in rows])
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9), constrained_layout=True)
for k, (n, c, m) in enumerate((("temporal", R, "o"), ("manifold", B, "s"), ("fused", G, "^"))):
    v = V[:, k]; ax[0].errorbar(rate*(1+.05*(k-1)), v[:, 0], [np.maximum(v[:, 0]-v[:, 1], 0), np.maximum(v[:, 2]-v[:, 0], 0)], color=c, marker=m, capsize=3, label=n)
ax[0].set_xscale("log"); ax[0].set_xticks(rate, [f"{r:g}" for r in rate]); ax[0].minorticks_off(); ax[0].set_xlabel("ramp rate (degrees per step)"); ax[0].set_ylabel("detection probability"); ax[0].set_ylim(-.03, 1.05); ax[0].legend(frameon=False); ax[0].set_title("(a) Attack on the bus 4 angle", loc="left")
d = pd.read_csv("results/exp23_neighbor_target_bus.csv"); d = d[(d.ieee_bus != "benign") & (d.rate == .02)].copy(); d["b"] = d.ieee_bus.astype(int); d = d.sort_values("b"); assert len(d) == 13
for k, (n, c, l) in enumerate((("manifold", B, "manifold"), ("neighbors", OR, "electrical neighbors"))):
    p = d[n]/d.n; x = d.b+(k-.5)*.4; ax[1].bar(x, p, .38, color=c, label=l); [ax[1].text(a, q+.02, f"{q:.2f}", ha="center", fontsize=8.5) for a, q in zip(x, p) if q < .9]
ax[1].set_xticks(d.b); ax[1].set_xlabel("attacked bus (IEEE numbering)"); ax[1].set_ylim(0, 1.22); ax[1].legend(frameon=False, ncol=2, loc="upper right"); ax[1].set_title("(b) 0.02 degrees per step", loc="left"); fig.savefig(O+"slowramp_two_tests.png", dpi=300); plt.close(fig)
a, e = pd.read_csv("results/exp19_adaptive.csv"), pd.read_csv("results/exp24_robustness_seeds.csv"); assert len(a) == len(e) == 5; h = lambda s: 2.776*s.std(ddof=1)/5**.5
S = [[e["random"], e.pgd, a.adaptive, a.adaptive_joint], [e.random_adv, e.pgd_adv, a.adaptive_defended, a.adaptive_joint_defended]]
fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
for k, (c, n) in enumerate(((R, "undefended"), (G, "adversarially trained"))):
    x = np.arange(4)+(k-.5)*.38; v = [s.mean() for s in S[k]]; er = [h(s) for s in S[k]]; ax.bar(x, v, .36, yerr=er, capsize=4, color=c, label=n); [ax.text(q, w+z+.015, f"{w:.2f}", ha="center", fontsize=9) for q, w, z in zip(x, v, er)]
ax.axhline(.96, color=GY, ls="--", lw=1); ax.set_xticks(range(4), ["random\nsearch", "transferred\ngradient", "adaptive", "adaptive\njoint"]); ax.set_ylim(0, 1.22); ax.set_ylabel("macro-F1"); ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper left"); fig.savefig(O+"robustness_seeds.png", dpi=300); plt.close(fig)
# Figure 11: only the axis label is corrected (the code's index 3 is IEEE bus 4); the plotted data are untouched
im = Image.open(O+"exp5_temporal_detection.png").convert("RGB"); A = np.asarray(im); W, H = im.size; ink = (A.min(2) < 160)[:, :W//4].any(0); s = np.where(ink)[0][0]; gap = s+np.where(~ink[s:])[0]
run = next(g for g in gap if not ink[g:g+max(4, W//400)].any()); t = plt.figure(figsize=(H/320, .3), dpi=320); t.text(.5, .5, "est. bus 4 angle (deg)", ha="center", va="center", fontsize=10); t.canvas.draw(); L = Image.fromarray(np.asarray(t.canvas.buffer_rgba())[..., :3]).rotate(90, expand=True); L = np.asarray(L); c = np.where((L.min(2) < 200).any(0))[0]; L = L[:, c[0]:c[-1]+1]
Z = A.copy(); Z[:, :run] = 255; ys = np.where((A.min(2) < 160)[:, s:run].any(1))[0]; mid = (ys[0]+ys[-1])//2; lab = np.where((L.min(2) < 200).any(1))[0]; L = L[lab[0]:lab[-1]+1]; y0 = max(0, mid-L.shape[0]//2); x0 = max(0, run-L.shape[1]-2); Z[y0:y0+L.shape[0], x0:x0+L.shape[1]] = L; Image.fromarray(Z).save(O+"exp5_temporal_bus4.png", dpi=(320, 320)); print("figures written; label strip", s, run, L.shape, W, H)

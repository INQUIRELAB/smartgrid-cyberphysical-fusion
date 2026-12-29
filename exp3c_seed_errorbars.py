"""
EXPERIMENT 3c - Error bars for the physics-feasible evasion and adversarial training.
Runs the computation of exp3_run.py unchanged except for its random seeds: the data and
split seed (7), the evaluation seed (1) and the augmentation seed (21) are shifted together
for each repeat. The metered-branch set (seed 3) is kept fixed, as it is a design choice.
Seed offset 0 reproduces the paper's single run.
Usage: python3 exp3c_seed_errorbars.py <offset> [<offset> ...]   (appends to results/exp3c_seeds.csv)
"""
import sys, os, re, csv
src = open("exp3_run.py").read().split("with open(os.path.join(OUT")[0]
for off in [int(a) for a in sys.argv[1:]]:
    s = src.replace("np.random.default_rng(7)", f"np.random.default_rng({7+off})") \
           .replace("np.random.default_rng(21)", f"np.random.default_rng({21+off})") \
           .replace("np.random.seed(7)", f"np.random.seed({7+off})") \
           .replace("def evasion_recall(clf, n_eval=80, seed=1)", f"def evasion_recall(clf, n_eval=80, seed={1+off})")
    ns = {"__name__": "exp3c"}
    exec(s, ns)
    row = [off, ns["clean_f1"], ns["clean_f1_adv"], ns["rec_before"], ns["rec_after"]]
    new = not os.path.exists("results/exp3c_seeds.csv")
    with open("results/exp3c_seeds.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["seed_offset", "clean_f1_undef", "clean_f1_adv", "es_recall_undef", "es_recall_adv"])
        w.writerow(row)
    print(off, *[f"{v:.3f}" for v in row[1:]], flush=True)

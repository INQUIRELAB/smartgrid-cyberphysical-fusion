"""
EXPERIMENT 12 - Operating points at control-room false-positive rates.

Uses the identical IEC-104 HMI features, labels, Random Forest and 5-fold
out-of-fold protocol as iec104_hmi_crossval.py (its feature code is executed
unchanged), but keeps the attack probability instead of the 0.5 decision.

For each target benign false-positive rate (5%, 1%, 0.5%, 0.1%) the alarm
threshold is set on the out-of-fold benign scores, and per-attack recall is
reported with Wilson 95% intervals. A two-threshold escalation policy is also
reported: windows above the 0.1% threshold raise an alarm, windows between the
0.1% and 5% thresholds are escalated to human or physical-layer review.

Output: results/low_fpr_operating_points.txt, results/low_fpr_operating_points.csv
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold

# --- identical features and labels: run the feature part of iec104_hmi_crossval.py ---
src = open("iec104_hmi_crossval.py").read()
exec(src.split("pred=cross_val_predict")[0])        # defines X, y, AT

proba = cross_val_predict(
    RandomForestClassifier(300, random_state=42, n_jobs=-1, class_weight="balanced"),
    X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return ((c - h)/d, (c + h)/d)

ben = np.sort(proba[y == 0]); nb = len(ben)
def threshold_for(target):
    # smallest threshold t with fraction of benign scores > t at most target
    allowed = int(np.floor(target * nb))
    return ben[nb - allowed - 1] if allowed < nb else -1.0

ATTACKS = ['report_block', 'replay', 'mitm', 'masquerade', 'value_change']
rows, lines = [], []
lines.append("IEC-104 HMI: per-attack recall at fixed benign false-positive rates")
lines.append(f"benign windows: {nb}; attack windows: {int((y==1).sum())}; scores are 5-fold out-of-fold")
# sanity check against the paper's 0.5 decision
p05 = (proba > 0.5).astype(int)
lines.append(f"check at decision 0.5: benign FPR={(p05[y==0]).mean():.3f}")
for target in [0.05, 0.01, 0.005, 0.001]:
    t = threshold_for(target)
    alarm = proba > t
    fp = int(alarm[y == 0].sum())
    lines.append(f"\ntarget FPR {target*100:.1f}%: threshold={t:.3f}, achieved FPR={fp/nb*100:.2f}% ({fp} false alarms)")
    for at in ATTACKS:
        m = (AT == at) & (y == 1); k = int(alarm[m].sum()); n = int(m.sum()); lo, hi = wilson(k, n)
        lines.append(f"  {at:13s}: recall {k/n:.2f} [{lo:.2f},{hi:.2f}] ({k}/{n})")
        rows.append({"target_fpr": target, "threshold": t, "achieved_fpr": fp/nb, "false_alarms": fp,
                     "attack": at, "recall": k/n, "ci_low": lo, "ci_high": hi, "hits": k, "n": n})

# two-threshold escalation policy
t_alarm, t_review = threshold_for(0.001), threshold_for(0.05)
alarm = proba > t_alarm; review = (proba > t_review) & ~alarm
lines.append(f"\nESCALATION POLICY: alarm above {t_alarm:.3f} (0.1% FPR), review between {t_review:.3f} and {t_alarm:.3f}")
lines.append(f"benign windows sent to review: {int(review[y==0].sum())} of {nb} ({review[y==0].mean()*100:.1f}%)")
for at in ATTACKS:
    m = (AT == at) & (y == 1); n = int(m.sum())
    a = int(alarm[m].sum()); r = int(review[m].sum())
    lines.append(f"  {at:13s}: alarm {a}/{n} ({a/n:.2f}), review {r}/{n} ({r/n:.2f}), alarm or review {(a+r)/n:.2f}")

txt = "\n".join(lines)
open("results/low_fpr_operating_points.txt", "w").write(txt + "\n")
pd.DataFrame(rows).to_csv("results/low_fpr_operating_points.csv", index=False)
print(txt)

"""Second survey (10 respondents): card X (probability), card Y (probability + TreeSHAP reasons), card Z (SAGE). Reproduces Table 19."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
d = pd.read_csv(Path(__file__).with_name("survey2_responses.csv")); S = pd.read_csv(Path(__file__).with_name("survey2_students.csv"))
B = np.stack([d[[f"s{s}_card{c}" for c in "XYZ"]].to_numpy(float) for s in range(1, 7)], 1)   # respondent x student x card
m = B.mean(1)
print("per-respondent mean X, Y, Z:", m.mean(0).round(2), "SD", m.std(0, ddof=1).round(2))
print("Friedman p =", friedmanchisquare(*m.T).pvalue)
ps = {lab: wilcoxon(m[:, a], m[:, b]).pvalue for a, b, lab in ((2, 0, "Z-X"), (2, 1, "Z-Y"), (1, 0, "Y-X"))}
for i, (lab, p) in enumerate(sorted(ps.items(), key=lambda t: t[1])): print(f"{lab}: p={p:.4f}  Holm {min(1, p * (3 - i)):.4f}")
for s in range(6):
    x, y, z = B[:, s].T; p = wilcoxon(z, y).pvalue if np.any(z != y) else 1.0
    print(f"student {s+1} (dropped out={S.dropped_out[s]}): X {x.mean():.1f} Y {y.mean():.1f} Z {z.mean():.1f}  Z-Y {z.mean() - y.mean():+.1f}  p={p:.3f}")
print("share of card Z ratings equal to 5:", round((B[:, :, 2] == 5).mean(), 2))
print("students contacted:", d.contact_two.value_counts().to_dict())
for s in (3, 5):
    acts = d[f"s{s}_actions"].str.split(";").explode().value_counts().to_dict(); print(f"student {s} actions:", acts)
for c in ("relied_on_most", "whom_first", "most_trusted", "easiest_to_understand"): print(c, d[c].value_counts().to_dict())

"""First survey (10 respondents): stacking probability (format 1) versus SAGE output (format 2). Reproduces Table 18 and Figure 5."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
d = pd.read_csv(Path(__file__).with_name("survey1_responses.csv"))
A = d[[f"s{i}_format1" for i in range(1, 7)]].to_numpy(float); B = d[[f"s{i}_format2" for i in range(1, 7)]].to_numpy(float)
def compare(A, B, label):
    a, b = A.mean(1), B.mean(1); p = wilcoxon(b, a).pvalue
    print(f"{label}: n={len(a)}  format1 {a.mean():.2f} (SD {a.std(ddof=1):.2f})  format2 {b.mean():.2f} (SD {b.std(ddof=1):.2f})  "
          f"medians {np.median(a):.1f}/{np.median(b):.1f}  higher {int((b > a).sum())}, equal {int((b == a).sum())}  p={p:.4f}")
compare(A, B, "all respondents")
for w in ("original", "revised"):
    m = (d.item_wording == w).to_numpy(); print(f"  {w} wording: gain {(B[m].mean(1) - A[m].mean(1)).mean():.2f}")
unclear = d.comment_en.str.contains("not clear").to_numpy(); compare(A[~unclear], B[~unclear], "excluding the respondent who found the items unclear")
p = [wilcoxon(B[:, j], A[:, j]).pvalue for j in range(6)]
order = np.argsort(p); holm = np.empty(6); run = 0
for r, j in enumerate(order): run = max(run, min(1, p[j] * (6 - r))); holm[j] = run
for j in range(6): print(f"student {j+1}: {A[:, j].mean():.2f} -> {B[:, j].mean():.2f}  gain {B[:, j].mean() - A[:, j].mean():+.2f}  p={p[j]:.3f}  Holm {holm[j]:.3f}")
for c in ("explains_why", "whom_first", "more_trustworthy"): print(c, d[c].value_counts().to_dict())

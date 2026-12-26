import os, numpy as np
from _common import *
D = prep(); set_qmax("oulad"); tr, te, feats, cat_list, cl = get_split(D, "oulad", 28); G = grk_oulad(D)[28]
print(tr.groupby("code_presentation").code_module.unique())
a, b = tr[tr.code_presentation == "2013B"], tr[tr.code_presentation == "2013J"]
OOF, TE, splits, info = components(a, b, feats, cat_list, cl, 100, None)
def prec(y, s, q): k = int(round(q * len(y))); o = np.argsort(-s, kind="stable")[:k]; return y[o].mean()
yb = b.at_risk.values
for c in COMPS: print(f"{c:12s} 2013B->2013J @10 {prec(yb, TE[c], .1):.3f} @20 {prec(yb, TE[c], .2):.3f}")
sub = b.code_module.isin(a.code_module.unique()).values
print("same modules only:", sub.sum())
for c in COMPS: print(f"{c:12s} @10 {prec(yb[sub], TE[c][sub], .1):.3f}")

"""Figures 3, 5 and 6 of the paper (Figure 2 is drawn by summarise_baselines.py; Figure 1 is a TikZ drawing in the manuscript source;
Figure 4 is survey/materials/survey1/student_3.png translated). Figure 3 uses the milestone means printed by
baseline_comparison.py curve/summary; Figure 6 reads results/results_scale/ written by runtime_scaling.py."""
from _common import *
import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
NAVY, ORG = "#1f5a85", "#e8712d"
Path("figures").mkdir(exist_ok=True)

# curve over milestones
C={"OULAD – Recall (%)":(["Day 14","Day 28","Day 56","Day 84"],{"LR":[75.79,79.81,82.98,86.36],"DT":[73.53,78.50,81.34,84.46],"RF":[75.76,80.10,84.28,86.46],"XGBoost":[74.94,80.20,83.92,86.46],"SAGE":[76.00,80.91,84.71,86.95]}),
   "OULAD – F2 (%)":(["Day 14","Day 28","Day 56","Day 84"],{"LR":[70.33,73.62,75.47,77.44],"DT":[68.23,72.41,73.97,75.74],"RF":[70.30,73.89,76.65,77.54],"XGBoost":[69.54,73.99,76.32,77.55],"SAGE":[70.53,74.63,77.04,77.97]}),
   "UCI 697 – Recall (%)":(["Enrollment","After Sem 1","After Sem 2"],{"LR":[80.74,88.44,88.91],"DT":[75.66,85.91,87.37],"RF":[79.85,87.71,89.27],"XGBoost":[78.37,86.55,88.63],"SAGE":[80.89,88.32,89.44]}),
   "UCI 697 – F2 (%)":(["Enrollment","After Sem 1","After Sem 2"],{"LR":[72.68,80.66,82.51],"DT":[68.91,79.13,80.46],"RF":[71.89,80.62,82.88],"XGBoost":[70.68,79.65,82.22],"SAGE":[72.78,80.77,82.83]})}
sty={"LR":("#9bb7d4","o","-"),"DT":("#b0b0b0","s","-"),"RF":("#5b8db8","^","-"),"XGBoost":(NAVY,"D","-"),"SAGE":(ORG,"o","-")}
fig,axs=plt.subplots(2,2,figsize=(7.2,4.8))
for a,(k,(xs,v)),lab in zip(axs.flat,C.items(),"abcd"):
    for m,y in v.items():
        c,mk,ls=sty[m]; a.plot(xs,y,ls,marker=mk,color=c,lw=2.4 if m=="SAGE" else 1.2,ms=5 if m=="SAGE" else 3.5,label=m,zorder=3 if m=="SAGE" else 2)
    if k.startswith("OULAD – Recall"): a.axhline(80,ls="--",color="grey",lw=.8)
    a.set_title(f"({lab}) {k}",fontsize=9,loc="left"); a.grid(axis="y",alpha=.3)
axs[0,0].legend(frameon=False,fontsize=7,ncol=2)
fig.tight_layout(); fig.savefig("figures/milestones.png",dpi=300); plt.close(fig)

# SAGE scaling (OULAD)
R=[pickle.load(open(f,"rb")) for f in sorted(glob.glob("results_scale/*.pkl"))]
n=np.array([r["n_train"] for r in R]); t=np.array([r["sage_total"] for r in R]); rc=np.array([r["sage_m"]["recall"]*100 for r in R]); f2=np.array([r["sage_m"]["f2"]*100 for r in R])
un=np.unique(n); fig,ax=plt.subplots(1,2,figsize=(7.2,2.6))
ax[0].scatter(n,t,color=NAVY,s=12,alpha=.4); ax[0].plot(un,[t[n==u].mean() for u in un],"-o",color=NAVY,lw=2)
ax[0].set_xlabel("Training students"); ax[0].set_ylabel("Runtime (s)"); ax[0].set_title("(a) SAGE runtime",fontsize=9,loc="left"); ax[0].set_ylim(0); ax[0].grid(axis="y",alpha=.3)
ax[1].scatter(n,rc,color=ORG,s=12,alpha=.4); ax[1].plot(un,[rc[n==u].mean() for u in un],"-o",color=ORG,lw=2,label="Recall")
ax[1].scatter(n,f2,color=NAVY,s=12,alpha=.4); ax[1].plot(un,[f2[n==u].mean() for u in un],"-s",color=NAVY,lw=2,label="F2")
ax[1].set_xlabel("Training students"); ax[1].set_ylabel("%"); ax[1].set_title("(b) SAGE test accuracy",fontsize=9,loc="left"); ax[1].set_ylim(70,85); ax[1].legend(frameon=False,fontsize=8); ax[1].grid(axis="y",alpha=.3)
for a in ax: a.set_xticks(un,[f"{u:,}" for u in un])
fig.tight_layout(); fig.savefig("figures/scaling.png",dpi=300); plt.close(fig)
for u in un: print(u, t[n==u].mean().round(2), rc[n==u].mean().round(2), f2[n==u].mean().round(2))
print(np.polyfit(n/1000,t,1))

# Figure 5: survey preferences
S1 = pd.read_csv(REPO_ROOT / "survey" / "survey1_responses.csv")
NAME = {"format2": "Cách 2", "no_difference": "Như nhau", "format1": "Cách 1"}
R = {q: {NAME[k]: v for k, v in S1[c].value_counts().items()} for q, c in (("q7", "explains_why"), ("q8", "whom_first"), ("q9", "more_trustworthy"))}
Q = [("q7", "Explains better why\na student is alerted"), ("q8", "Helps decide whom\nto meet first"), ("q9", "More trustworthy")]
cats = [("Cách 2", "SAGE", ORG, "white"), ("Như nhau", "No difference", GRAY, "#333333"), ("Cách 1", "Probability only", NAVY, "white")]
plt.rcParams.update({"font.family": "serif", "font.size": 8}); GRAY = "#c9cdd2"
fig, ax = plt.subplots(figsize=(3.4, 1.55), dpi=300)
for i, (k, lab) in enumerate(Q):
    left = 0; tot = sum(R[k].values())
    for key, name, col, tc in cats:
        v = R[k].get(key, 0)
        if v:
            ax.barh(i, v, left=left, color=col, edgecolor="white", linewidth=1.2, height=0.62, label=name if i == 0 else None)
            ax.text(left + v / 2, i, str(v), ha="center", va="center", color=tc, fontsize=7.5, fontweight="bold")
        left += v
ax.set_yticks(range(3)); ax.set_yticklabels([q[1] for q in Q]); ax.invert_yaxis()
ax.set_xlim(0, len(S1)); ax.set_xticks(range(0, len(S1) + 1, 2)); ax.set_xlabel(f"Number of respondents (n = {len(S1)})")
for s in ("top", "right"): ax.spines[s].set_visible(False)
h = [plt.Rectangle((0, 0), 1, 1, color=c[2]) for c in cats]
ax.legend(h, [c[1] for c in cats], ncol=3, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.38, 1.0), handlelength=1, columnspacing=1)
fig.tight_layout(pad=0.3); fig.savefig("figures/survey_pref.png", dpi=300)

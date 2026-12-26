"""Summarises the runs of the companion experiment into a JSON file under results/ and prints the paper's numbers."""
from _common import *
import glob, pickle, json, sys
import numpy as np
from scipy.stats import wilcoxon, rankdata
from sklearn.metrics import roc_auc_score

MODELS = ['SAGE', 'RandomForest', 'CatBoost', 'XGBoost', 'Stacking', 'SoftVoting', 'LogReg', 'DecisionTree']
COMP = ['LogReg', 'DecisionTree', 'RandomForest', 'XGBoost', 'XGB+Cluster', 'ClusterRisk']
BUD = [0.10, 0.15, 0.20, 0.25]


def prec_at(s, y, b):
    k = int(round(b * len(y)))
    idx = np.argsort(-s, kind='mergesort')[:k]
    return 100 * y[idx].mean()


def top_share(s, y, b=0.10):
    """share of truly at-risk among top b by this score (for component diagnostics)"""
    return prec_at(s, y, b)


out = {}
for var in ['noscore', 'full']:
    R = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f'res_s2_{var}/run*.pkl'))]
    if not R:
        continue
    P = {m: np.array([[prec_at(r['S'][m], r['y'], b) for b in BUD] for r in R]) for m in MODELS}
    A = {m: np.array([roc_auc_score(r['y'], r['S'][m]) for r in R]) for m in MODELS}
    res = {'n_runs': len(R), 'prevalence': float(R[0]['y'].mean()),
           'prec': {m: P[m].mean(0).round(1).tolist() for m in MODELS},
           'prec_sd': {m: P[m].std(0, ddof=1).round(2).tolist() for m in MODELS},
           'auc': {m: round(float(A[m].mean()), 3) for m in MODELS},
           'weights': np.mean([r['w'] for r in R], 0).round(3).tolist(),
           'q': float(np.mean([r['q'] for r in R]))}
    # paired differences SAGE - others
    diff = {}
    for m in MODELS[1:]:
        d = P['SAGE'] - P[m]
        row = []
        for j in range(len(BUD)):
            dj = d[:, j]
            p = wilcoxon(dj).pvalue if np.any(dj != 0) and len(dj) >= 6 else float('nan')
            row.append([round(float(dj.mean()), 2), float(p)])
        diff[m] = row
    res['diff_vs_sage'] = diff
    # components: precision@10 on OOF (training) vs on 2014J test
    res['comp_oof10'] = {c: round(float(np.mean([r['oof10'][c] for r in R])) * (100 if np.mean([r['oof10'][c] for r in R]) <= 1 else 1), 1) for c in COMP}
    res['comp_test10'] = {c: round(float(np.mean([top_share(r['S'][c], r['y']) for r in R])), 1) for c in COMP}
    out[var] = res

json.dump(out, open('summ_split2.json', 'w'), indent=1)
for var, res in out.items():
    print('==', var, 'runs', res['n_runs'], 'prev', round(res['prevalence'], 3), 'q', round(res['q'], 2))
    for m in MODELS:
        print(f"{m:13s}", res['prec'][m], 'sd', res['prec_sd'][m], 'AUC', res['auc'][m])
    print('weights', res['weights'])
    print('comp oof10 ', res['comp_oof10'])
    print('comp test10', res['comp_test10'])
    for m, row in res['diff_vs_sage'].items():
        print('SAGE-', m, [(a, f"{p:.3g}") for a, p in row])

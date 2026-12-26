"""Summarises the runs of the companion experiment into a JSON file under results/ and prints the paper's numbers."""
from _common import *
import glob, pickle, json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

out = {}
for cfg in ['oulad_noscore', 'oulad_full', 'uci']:
    R = [pickle.load(open(f, 'rb'))['res'] for f in sorted(glob.glob(f'res_wt_{cfg}/run*.pkl'))]
    if not R:
        continue
    M = list(R[0])
    keys = ['f2', 'recall', 'precision', 'auc', 'p10', 'p15', 'p20', 'p25', 'sec']
    res = {'n_runs': len(R)}
    for m in M:
        res[m] = {k: float(np.mean([r[m][k] for r in R])) for k in keys if k in R[0][m]}
        res[m]['f2_sd'] = float(np.std([r[m]['f2'] for r in R], ddof=1)) if len(R) > 1 else 0.0
        res[m]['w'] = np.mean([r[m]['w'] for r in R], 0).round(3).tolist()
        res[m]['alert_rate'] = None
    for m in M:
        if m == 'GA':
            continue
        for k in ['f2', 'p10', 'p25']:
            d = np.array([r['GA'][k] - r[m][k] for r in R])
            p = wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else float('nan')
            res[m][f'GA_minus_{k}'] = [float(d.mean()), float(p)]
    out[cfg] = res
    print('==', cfg, 'runs', len(R))
    for m in M:
        v = res[m]
        extra = ' '.join(f"{k}:{v[k][0]:+.4f}(p={v[k][1]:.3g})" for k in v if k.startswith('GA_minus'))
        print(f"{m:6s} F2={v['f2']:.4f}±{v['f2_sd']:.4f} R={v['recall']:.4f} P={v['precision']:.4f} AUC={v['auc']:.3f} "
              f"p10={v['p10']:.3f} p25={v['p25']:.3f} sec={v['sec']:.1f} w={v['w']} {extra}")

A = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob('res_academic/run*.pkl'))]
if A:
    rows = pd.concat([a['rows'] for a in A]).groupby('model', sort=False).mean(numeric_only=True)
    print('== academic-only UCI, runs', len(A))
    cols = [c for c in ['recall', 'precision', 'f2', 'alert_rate', 'auc'] if c in rows.columns]
    print(rows[cols].round(4).to_string())
    out['academic'] = {'n_runs': len(A), 'rows': rows[cols].round(4).reset_index().to_dict('records')}
json.dump(out, open('summ_wt_acad.json', 'w'), indent=1, default=float)

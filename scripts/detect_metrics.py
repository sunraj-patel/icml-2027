"""Detector metrics from results/detection/*.jsonl (docs/04 section 4). Thresholds = 95th percentile (medium) of each score on CLEAN calibration rows of the same task.
Evaluation: per (task, kind, level, detector): recall over contaminated evaluation rows, FPR over clean evaluation rows, precision on the balanced set, AUC.
PYTHONPATH=src python scripts/detect_metrics.py --out results/tables"""
import argparse, glob, json, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument('--det', default='results/detection'); ap.add_argument('--out', default='results/tables'); a = ap.parse_args(); rows = []
for fn in sorted(glob.glob(f'{a.det}/*.jsonl')):
    R = [json.loads(l) for l in open(fn)]; task = R[0]['task']; S = pd.DataFrame([{**{k: r[k] for k in ('role', 'kind', 'level', 'seed', 'base')}, **r['scores']} for r in R]); dets = [c for c in S.columns if c not in ('role', 'kind', 'level', 'seed', 'base')]
    for d in dets:
        cal = S[(S.role == 'calibration') & (S.kind == 'clean')][d].dropna(); thr = np.percentile(cal, 95) if len(cal) >= 3 else np.nan
        clean_ev = S[(S.role == 'evaluation') & (S.kind == 'clean')][d].dropna(); fpr = float((clean_ev > thr).mean()) if len(clean_ev) else np.nan
        for (kind, level), g in S[(S.role == 'evaluation') & (S.kind != 'clean')].groupby(['kind', 'level']):
            x = g[d].dropna()
            if not len(x) or np.isnan(thr): continue
            tp = int((x > thr).sum()); fp = float(fpr * len(x)) if not np.isnan(fpr) else np.nan; rec = tp / len(x); prec = tp / (tp + fp) if tp + fp > 0 else np.nan
            auc = roc_auc_score([0] * len(clean_ev) + [1] * len(x), list(clean_ev) + list(x)) if len(clean_ev) and len(set(clean_ev) | set(x)) > 1 else np.nan
            rows.append(dict(task=task, detector=d, kind=kind, level=level, threshold=float(thr), recall=rec, fpr=fpr, precision=prec, f1=(2 * prec * rec / (prec + rec)) if prec == prec and prec + rec > 0 else np.nan, auc=auc, n_pos=len(x), n_neg=len(clean_ev)))
os.makedirs(a.out, exist_ok=True); df = pd.DataFrame(rows); df.to_csv(f'{a.out}/detector_metrics.csv', index=False); print(len(df), 'rows')

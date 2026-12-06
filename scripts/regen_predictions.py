"""The grid logs metrics, not predictions. This refits every logged row with its logged hyperparameters on the same split and seed (no tuning)
and stores out-of-fold predictions for the cluster-bootstrap analysis. Checks the reproduced RMSE against the logged RMSE.
PYTHONPATH=src python scripts/regen_predictions.py --tasks mpea_ys --results results --out results/preds [--tol 1e-6]"""
import argparse, json, os, sys, glob, warnings, collections, numpy as np
sys.path.insert(0, 'src'); warnings.filterwarnings('ignore')
from splitbench.data import LOADERS
from splitbench.splits import outer_splits
from splitbench.models import fit_predict, rmse
ap = argparse.ArgumentParser(); ap.add_argument('--tasks', nargs='*', default=list(LOADERS)); ap.add_argument('--results', default='results'); ap.add_argument('--out', default='results/preds')
ap.add_argument('--threads', type=int, default=4); ap.add_argument('--tol', type=float, default=1e-6); a = ap.parse_args()
bad = []
for t in a.tasks:
    task = LOADERS[t](); cache = {}
    for fn in sorted(glob.glob(f'{a.results}/{t}/*.jsonl')):
        protocol = os.path.basename(fn)[:-6]; groups = collections.defaultdict(list)
        for l in open(fn): r = json.loads(l); groups[(r['model'], r['seed'])].append(r)
        for (m, seed), rows in groups.items():
            out = f'{a.out}/{t}/{protocol}/{m}_s{seed}.npz'
            if os.path.exists(out): continue
            key = (protocol, seed); cache.setdefault(key, outer_splits(task, protocol, seed)); sp = cache[key]
            if len(rows) < len(sp): continue                         # unit incomplete: skip until the grid finishes it
            idx, pred, fold = [], [], []
            for r in sorted(rows, key=lambda r: r['split']):
                tr, te, _ = sp[r['split']]; p = r['params']
                if 'hidden_layer_sizes' in p: p = dict(p, hidden_layer_sizes=tuple(p['hidden_layer_sizes']))
                yhat = fit_predict(m, p, task.X, task.y, tr, te, seed, a.threads); chk = rmse(task.y[te], yhat)
                if abs(chk - r['rmse']) > a.tol * max(1, abs(r['rmse'])): bad.append((t, protocol, m, seed, r['split'], r['rmse'], chk))
                idx.append(te); pred.append(yhat); fold.append(np.full(len(te), r['split']))
            os.makedirs(os.path.dirname(out), exist_ok=True); np.savez(out, idx=np.concatenate(idx), pred=np.concatenate(pred), fold=np.concatenate(fold))
    print(t, 'done', flush=True)
print('MISMATCHES', len(bad)); [print(b) for b in bad[:20]]

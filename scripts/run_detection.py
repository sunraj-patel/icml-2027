"""Detector scores on clean and contaminated partitions (docs/04_detector_prereg_v2.md). Writes results/detection/<task>.jsonl, one row per
(partition role, kind, level, seed) with every detector score and its cost. Metrics (thresholds from calibration seeds, precision/recall/FPR) are computed by scripts/detect_metrics.py.
python scripts/run_detection.py --task cu_ec --seeds 10 --levels 0 0.05 0.1 0.25 0.5     (PYTHONPATH=src, repo root)"""
import argparse, json, os, sys, warnings, numpy as np
sys.path.insert(0, 'src'); warnings.filterwarnings('ignore')
from splitbench.data import LOADERS
from splitbench.synthetic import synthetic_task
from splitbench.splits import outer_splits
from splitbench.contaminate import contaminate, KINDS
from splitbench.detect import run_all
from splitbench.baselines import run_baselines
ap = argparse.ArgumentParser(); ap.add_argument('--task', required=True); ap.add_argument('--seeds', type=int, default=10)
ap.add_argument('--levels', nargs='*', type=float, default=[0.05, 0.1, 0.25, 0.5]); ap.add_argument('--kinds', nargs='*', default=list(KINDS)); ap.add_argument('--out', default='results/detection'); a = ap.parse_args()
if a.task.startswith('synth'):                       # synth:<like>:<f>:<s>
    _, like, f, s = a.task.split(':'); _, cnt = np.unique(LOADERS[like]().groups['doi'], return_counts=True); mk = lambda seed: synthetic_task(cnt, float(f), float(s), seed)
    for_task = None
else: task0 = LOADERS[a.task](); mk = lambda seed: task0
os.makedirs(a.out, exist_ok=True); fn = f"{a.out}/{a.task.replace(':', '_')}.jsonl"; done = set()
if os.path.exists(fn): done = {(r['kind'], r['level'], r['seed']) for r in map(json.loads, open(fn))}
def write(rows):
    with open(fn, 'a') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
for seed in range(a.seeds):
    t = mk(seed); role = 'calibration' if seed < a.seeds // 2 else 'evaluation'
    base = {p: outer_splits(t, p, seed)[0][:2] for p in (['group_doi'] + (['temporal'] if t.year is not None else []))}
    for kind in ['clean'] + a.kinds:
        if kind == 'cross_source' and 'material' not in t.groups: continue
        if kind == 'temporal_reversal' and 'temporal' not in base: continue
        pr = 'temporal' if kind == 'temporal_reversal' else 'group_doi'; tr, te = base[pr]
        for level in ([0.0] if kind == 'clean' else a.levels):
            if (kind, level, seed) in done: continue
            t2, tr2, te2 = contaminate(t, tr, te, kind, level, seed * 101 + 7); res = run_all(t2, tr2, te2, seed=seed); res.update(run_baselines(t2, tr2, te2, seed=seed))
            write([dict(task=a.task, role=role, kind=kind, level=level, seed=seed, base=pr, n_train=int(len(tr2)), n_test=int(len(te2)), scores={k: v[0] for k, v in res.items()}, secs={k: v[1] for k, v in res.items()})])
    print(a.task, 'seed', seed, flush=True)

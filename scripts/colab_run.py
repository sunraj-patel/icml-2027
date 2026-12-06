"""Resumable driver for the primary grid (prereg-v1). Calls splitbench.run once per (task, protocol, seed) and skips finished units.
Usage (repo root): PYTHONPATH=src python3 scripts/colab_run.py --tasks am_sn mpea_ys concrete_cs cu_ec --out results --threads 2"""
import argparse, json, os, sys
sys.path.insert(0, 'src')
from splitbench.data import LOADERS
from splitbench.splits import available, outer_splits
from splitbench.models import MODELS
from splitbench import run
ap = argparse.ArgumentParser(); ap.add_argument('--tasks', nargs='*', default=list(LOADERS)); ap.add_argument('--out', default='results')
ap.add_argument('--threads', type=int, default=2); ap.add_argument('--seeds', nargs='*', type=int, default=list(range(10))); ap.add_argument('--budget', type=int, default=6)
ap.add_argument('--protocols', nargs='*'); ap.add_argument('--models', nargs='*', default=MODELS); a = ap.parse_args()
for t in a.tasks:
    task = LOADERS[t](); prots = a.protocols or available(task)
    for p in prots:
        fn = f'{a.out}/{t}/{p}.jsonl'; done = {}
        if os.path.exists(fn):
            for line in open(fn):
                r = json.loads(line); done.setdefault(r['seed'], set()).add((r['split'], r['model']))
        seeds = a.seeds[:1] if p == 'temporal' else a.seeds     # temporal splits are deterministic: seed varies model randomness only
        for s in seeds:
            need = {(i, m) for i in range(len(outer_splits(task, p, s))) for m in a.models}
            if need <= done.get(s, set()): continue
            if done.get(s):   # partial unit: drop its rows and redo, so no duplicates
                rows = [l for l in open(fn) if json.loads(l)['seed'] != s]; open(fn, 'w').writelines(rows)
            run.main(['--task', t, '--protocols', p, '--models', *a.models, '--seeds', str(s), '--budget', str(a.budget), '--out', a.out, '--threads', str(a.threads)])
print('GRID COMPLETE')

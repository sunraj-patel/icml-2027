"""python scripts/run_counterfactual.py --task am_sn --seeds 0..19 --models ridge lgbm ...   (PYTHONPATH=src, from repo root). Resumable per seed."""
import argparse, json, os, sys, warnings
sys.path.insert(0, 'src'); warnings.filterwarnings('ignore')
from splitbench.data import LOADERS
from splitbench.models import MODELS
from splitbench.counterfactual import run_seed
ap = argparse.ArgumentParser(); ap.add_argument('--task', required=True); ap.add_argument('--seeds', nargs='*', type=int, default=list(range(20)))
ap.add_argument('--models', nargs='*', default=MODELS); ap.add_argument('--budget', type=int, default=6); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--out', default='results/counterfactual'); a = ap.parse_args()
task = LOADERS[a.task](); os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{a.task}.jsonl'
done = {json.loads(l)['seed'] for l in open(fn)} if os.path.exists(fn) else set()
for s in a.seeds:
    if s in done: continue
    rows = run_seed(task, s, a.models, a.budget, a.threads)
    with open(fn, 'a') as f:
        for r in rows: r['task'] = a.task; f.write(json.dumps(r) + '\n')
    print(a.task, 'seed', s, len(rows), 'rows', flush=True)

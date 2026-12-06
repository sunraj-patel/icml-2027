"""H3 synthetic control. For each (source task size distribution, f, s): random vs group_doi RMSE gap and H1 counterfactual effects.
python scripts/run_synthetic.py --like cu_ec concrete_cs --models ridge lgbm xgb --seeds 5 --cf-seeds 10   (PYTHONPATH=src)"""
import argparse, json, os, sys, warnings, itertools, numpy as np
sys.path.insert(0, 'src'); warnings.filterwarnings('ignore')
from splitbench.data import LOADERS
from splitbench.synthetic import synthetic_task
from splitbench.splits import outer_splits, inner_splits
from splitbench.models import tune_and_eval
from splitbench.counterfactual import run_seed
ap = argparse.ArgumentParser(); ap.add_argument('--like', nargs='*', default=['cu_ec', 'concrete_cs', 'mpea_ys']); ap.add_argument('--models', nargs='*', default=['ridge', 'lgbm', 'xgb'])
ap.add_argument('--f', nargs='*', type=float, default=[0, 0.25, 0.5]); ap.add_argument('--s', nargs='*', type=float, default=[0, 0.5, 1.0])
ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--cf-seeds', type=int, default=10); ap.add_argument('--budget', type=int, default=6); ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--out', default='results/synthetic'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
for like in a.like:
    _, cnt = np.unique(LOADERS[like]().groups['doi'], return_counts=True)
    for f, s in itertools.product(a.f, a.s):
        fn = f'{a.out}/{like}_f{f}_s{s}.jsonl'
        if os.path.exists(fn): continue
        rows = []
        for seed in range(max(a.seeds, a.cf_seeds)):
            t = synthetic_task(cnt, f, s, seed)
            if seed < a.seeds:
                for p in ('random', 'group_doi'):
                    for tr, te, meta in outer_splits(t, p, seed):
                        inner = inner_splits(t, tr, p, seed)
                        for m in a.models:
                            r = tune_and_eval(m, t, tr, te, inner, seed, a.budget, a.threads); r.update(kind='split', protocol=p, seed=seed, like=like, f=f, s=s); rows.append(r)
            if seed < a.cf_seeds:
                for r in run_seed(t, seed, a.models, a.budget, a.threads): r.update(kind='counterfactual', seed=seed, like=like, f=f, s=s); rows.append(r)
        open(fn, 'w').write('\n'.join(json.dumps(r) for r in rows) + '\n'); print(like, f, s, len(rows), flush=True)

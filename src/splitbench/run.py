"""python -m splitbench.run --task am_sn --protocols random group_doi --models ridge lgbm --seeds 0 1 [--budget 6] [--out results]"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore', message='X does not have valid feature names')
from .data import LOADERS
from .splits import available, outer_splits, inner_splits, overlap, fingerprint
from .models import tune_and_eval, MODELS
def main(argv=None):
    a = argparse.ArgumentParser(); a.add_argument('--task', required=True); a.add_argument('--protocols', nargs='*'); a.add_argument('--models', nargs='*', default=MODELS)
    a.add_argument('--seeds', nargs='*', type=int, default=[0]); a.add_argument('--budget', type=int, default=6); a.add_argument('--out', default='results')
    a.add_argument('--threads', type=int, default=4); a.add_argument('--max-folds', type=int, default=None); a = a.parse_args(argv)
    task = LOADERS[a.task](); prots = a.protocols or available(task); os.makedirs(f'{a.out}/{a.task}', exist_ok=True)
    for p in prots:
        fn = f'{a.out}/{a.task}/{p}.jsonl'
        with open(fn, 'a') as f:
            for seed in a.seeds:
                for si, (tr, te, meta) in enumerate(outer_splits(task, p, seed)):
                    if a.max_folds and si >= a.max_folds: break
                    ov = overlap(task, tr, te); fp = fingerprint(te); inner = inner_splits(task, tr, p, seed)
                    for m in a.models:
                        r = tune_and_eval(m, task, tr, te, inner, seed, a.budget, a.threads)
                        r.update(task=a.task, protocol=p, seed=seed, split=si, meta=meta, fingerprint=fp, **ov); f.write(json.dumps(r) + '\n'); f.flush()
                        print(a.task, p, seed, si, m, f"r2={r['r2']:.3f} mae={r['mae']:.3g} t={r['t_tune_s']+r['t_fit_s']:.1f}s", flush=True)
if __name__ == '__main__': main()

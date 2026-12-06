"""H1 analysis. PYTHONPATH=src python scripts/analyze_counterfactual.py --tasks am_sn mpea_ys concrete_cs cu_ec --grid results/tables/gap_table.csv --out results/tables
Effect(channel) = RMSE(C0) - RMSE(Cx) on the fixed test set, per seed, best C0 model; bootstrap over seeds (each seed is an independent draw of test DOIs;
per-row predictions are not stored for this design, see Amendment 6). Share = effect / (RMSE(group_doi) - RMSE(random)) of the same model from the grid."""
import argparse, json, glob, os, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--tasks', nargs='*', default=['am_sn', 'mpea_ys', 'concrete_cs', 'cu_ec']); ap.add_argument('--cf', default='results/counterfactual')
ap.add_argument('--grid', default='results/tables/gap_table.csv'); ap.add_argument('--out', default='results/tables'); ap.add_argument('--B', type=int, default=2000); a = ap.parse_args()
grid = pd.read_csv(a.grid) if os.path.exists(a.grid) else None; rng = np.random.default_rng(0); out = []
for t in a.tasks:
    fn = f'{a.cf}/{t}.jsonl'
    if not os.path.exists(fn): continue
    R = pd.DataFrame([json.loads(l) for l in open(fn)]); R = R[R.get('skipped', False).isna() | (R.get('skipped', False) == False)] if 'skipped' in R else R
    wide = R.pivot_table(index=['seed', 'model'], columns='condition', values='rmse'); best = wide['C0'].groupby('model').mean().idxmin(); W = wide.xs(best, level='model')
    gap = None
    if grid is not None:
        g = grid[(grid.task == t) & (grid.model == best)].set_index('protocol').rmse
        if {'random', 'group_doi'} <= set(g.index): gap = g['group_doi'] - g['random']
    for cond in [c for c in W.columns if c not in ('C0',)]:
        d = (W['C0'] - W[cond]).dropna().values
        if len(d) == 0: continue
        bs = np.array([rng.choice(d, len(d)).mean() for _ in range(a.B)]); lo, hi = np.percentile(bs, [2.5, 97.5])
        row = dict(task=t, model=best, condition=cond, n_seeds=len(d), effect=float(d.mean()), lo=float(lo), hi=float(hi), rmse_C0=float(W['C0'].mean()))
        if gap and gap > 0: row.update(share=float(d.mean() / gap), share_lo=float(lo / gap), share_hi=float(hi / gap), gap_group_minus_random=float(gap))
        out.append(row)
df = pd.DataFrame(out); df.to_csv(f'{a.out}/counterfactual_effects.csv', index=False)
if len(df) and 'share' in df:
    chan = df[df.condition.isin(['C1', 'C2', 'C2a', 'C2b', 'C3'])]; top = chan.sort_values('share', ascending=False).groupby('task').head(1)
    ok = top[(top.share > 0.20) & (top.share_lo > 0.10)]; print(top[['task', 'condition', 'share', 'share_lo', 'share_hi']].to_string(index=False))
    print(f'H1 decision rule: met in {len(ok)} of {len(top)} tasks (needs >= 2); control C0 - C0ctrl:'); print(df[df.condition == 'C0ctrl'][['task', 'effect', 'lo', 'hi']].to_string(index=False))

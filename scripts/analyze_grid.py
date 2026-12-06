"""Primary grid analysis (docs/03 section 3). Needs results/<task>/<protocol>.jsonl and results/preds (scripts/regen_predictions.py).
PYTHONPATH=src python scripts/analyze_grid.py --tasks am_sn mpea_ys concrete_cs cu_ec --out results/tables [--B 1000]
Writes gap_table.csv, rank_stability.csv, overlap_table.csv, cost_table.csv, h5_groups.csv."""
import argparse, glob, json, os, sys, collections, itertools, warnings, numpy as np, pandas as pd
sys.path.insert(0, 'src'); warnings.filterwarnings('ignore')
from splitbench.data import LOADERS
from splitbench.stats import kendall, halves
ap = argparse.ArgumentParser(); ap.add_argument('--tasks', nargs='*', default=list(LOADERS)); ap.add_argument('--results', default='results'); ap.add_argument('--out', default='results/tables')
ap.add_argument('--B', type=int, default=1000); ap.add_argument('--h5', action='store_true'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)

def load_protocol(task, protocol, model):
    """returns dict variant -> (rows, E, Y) where E[s,row_pos] = prediction error for seed s over `rows` (row ids tested in that variant)."""
    files = sorted(glob.glob(f'{a.results}/preds/{task.name}/{protocol}/{model}_s*.npz'), key=lambda f: int(f.split('_s')[-1][:-4]))
    if not files: return {}
    var = collections.defaultdict(lambda: collections.defaultdict(dict))
    for fi, f in enumerate(files):
        z = np.load(f); seed = int(f.split('_s')[-1][:-4])
        for fold in ([0, 1] if protocol == 'temporal' else [None]):
            m = np.ones(len(z['idx']), bool) if fold is None else z['fold'] == fold
            name = protocol if fold is None else f'temporal{int(70 + 10 * fold)}'
            var[name][seed] = (z['idx'][m], z['pred'][m])
    out = {}
    for name, d in var.items():
        seeds = sorted(d); rows = np.sort(d[seeds[0]][0]); pos = {r: i for i, r in enumerate(rows)}
        E = []
        for s in seeds:
            idx, pred = d[s]; o = np.argsort(idx); E.append(task.y[idx[o]] - pred[o])
            assert (idx[o] == rows).all()
        out[name] = (rows, np.vstack(E), seeds)
    return out

def seedavg(E2, ix, kind):
    if kind == 'rmse': return float(np.sqrt(E2[:, ix].mean(1)).mean())
    return float(np.abs(np.sqrt(E2[:, ix])).mean(1).mean())      # mae: |e| = sqrt(e^2)
def boot(E2, clusters, B, kind='rmse', seed=0):
    r = np.random.default_rng(seed); u, inv = np.unique(clusters, return_inverse=True); rows = [np.where(inv == k)[0] for k in range(len(u))]; vals = []
    for _ in range(B): ix = np.concatenate([rows[k] for k in r.integers(0, len(u), len(u))]); vals.append(seedavg(E2, ix, kind))
    return np.percentile(vals, [2.5, 97.5])
def paired_rel(E2a, E2b, clusters, B, seed=0):
    """(rmse_a / rmse_b - 1) with DOI-cluster resamples shared by both (same rows, as for every non-temporal protocol)."""
    r = np.random.default_rng(seed); u, inv = np.unique(clusters, return_inverse=True); rows = [np.where(inv == k)[0] for k in range(len(u))]; v = []
    for _ in range(B): ix = np.concatenate([rows[k] for k in r.integers(0, len(u), len(u))]); v.append(seedavg(E2a, ix, 'rmse') / seedavg(E2b, ix, 'rmse') - 1)
    return np.percentile(v, [2.5, 97.5])

gap_rows, rank_rows, ov_rows, cost_rows, h5_rows = [], [], [], [], []
for tname in a.tasks:
    task = LOADERS[tname](); doi = task.groups['doi']; cache = {}
    for protocol in sorted(os.path.basename(f)[:-6] for f in glob.glob(f'{a.results}/{tname}/*.jsonl')):
        rows_json = [json.loads(l) for l in open(f'{a.results}/{tname}/{protocol}.jsonl')]; df = pd.DataFrame(rows_json)
        ov = df[[c for c in df.columns if c.startswith('share_') or c in ('target_smd', 'n_train', 'n_test')]].mean(); ov['task'], ov['protocol'] = tname, protocol; ov_rows.append(ov)
        c = df.groupby('model')[['t_tune_s', 't_fit_s']].sum().sum(axis=1); [cost_rows.append(dict(task=tname, protocol=protocol, model=m, seconds=float(s), n=int((df.model == m).sum()))) for m, s in c.items()]
        for m in sorted(df.model.unique()):
            pr = load_protocol(task, protocol, m)
            for name, (rows, E, seeds) in pr.items():
                cache[(name, m)] = (rows, E ** 2, seeds)
    for (name, m), (rows, E2, seeds) in sorted(cache.items()):
        cl = np.arange(len(rows)).astype(str) if name in ('random', 'dedup_random') else doi[rows]
        lo, hi = boot(E2, cl, a.B); mae = seedavg(E2, np.arange(len(rows)), 'mae'); rm = seedavg(E2, np.arange(len(rows)), 'rmse')
        yy = task.y[rows]; r2 = float(np.mean([1 - E2[i].sum() / ((yy - yy.mean()) ** 2).sum() for i in range(len(seeds))]))
        row = dict(task=tname, protocol=name, model=m, n_seeds=len(seeds), n_rows=len(rows), rmse=rm, rmse_lo=lo, rmse_hi=hi, mae=mae, r2=r2, seed_sd=float(np.sqrt(E2.mean(1)).std(ddof=1)) if len(seeds) > 1 else np.nan)
        if name != 'random' and ('random', m) in cache and len(rows) == len(cache[('random', m)][0]):
            b = cache[('random', m)]; row['rel_change_vs_random'] = rm / seedavg(b[1], np.arange(len(b[0])), 'rmse') - 1
            row['rel_lo'], row['rel_hi'] = paired_rel(E2, b[1][:len(seeds)] if b[1].shape[0] >= len(seeds) else b[1], doi[rows], max(200, a.B // 2))
        gap_rows.append(row)
    # ranking stability across protocols
    protos = sorted({n for n, _ in cache}); models = sorted({m for _, m in cache})
    rm = {p: np.array([np.sqrt(cache[(p, m)][1].mean(1)).mean() if (p, m) in cache else np.nan for m in models]) for p in protos}
    floors = {}
    for p in protos:
        if all((p, m) in cache for m in models) and min(len(cache[(p, m)][2]) for m in models) >= 4:
            ns = min(len(cache[(p, m)][2]) for m in models); taus = []
            for A_, B_ in halves(ns)[:126]:
                ra = [np.sqrt(cache[(p, m)][1][A_].mean(1)).mean() for m in models]; rb = [np.sqrt(cache[(p, m)][1][B_].mean(1)).mean() for m in models]; taus.append(kendall(ra, rb))
            floors[p] = float(np.nanpercentile(taus, 5))
    for p, q in itertools.combinations(protos, 2):
        if np.isnan(rm[p]).any() or np.isnan(rm[q]).any(): continue
        t = kendall(rm[p], rm[q]); fl = min([floors[x] for x in (p, q) if x in floors], default=np.nan)
        rank_rows.append(dict(task=tname, a=p, b=q, tau=t, noise_floor_p5=fl, below_floor=bool(t < fl) if not np.isnan(fl) else None, best_a=models[int(np.argmin(rm[p]))], best_b=models[int(np.argmin(rm[q]))]))
    if a.h5:                                                              # H5: interval width against number of groups (best model per protocol)
        for p in [x for x in ('random', 'group_doi') if x in protos]:
            bm = models[int(np.argmin(rm[p]))]; rows, E2, seeds = cache[(p, bm)]; ud = np.unique(doi[rows]); G_list = [g for g in (10, 20, 40) if g < len(ud)] + [len(ud)]
            for G in G_list:
                hw = []
                for rep in range(10):
                    pick = np.random.default_rng(rep).choice(ud, G, replace=False); sel = np.where(np.isin(doi[rows], pick))[0]
                    lo, hi = boot(E2[:, sel], doi[rows][sel], 200, seed=rep); hw.append((hi - lo) / 2)
                h5_rows.append(dict(task=tname, protocol=p, model=bm, n_groups=G, eff_groups=float(1 / np.sum((np.bincount(np.unique(doi[rows], return_inverse=True)[1]) / len(rows)) ** 2)), half_width=float(np.mean(hw))))
pd.DataFrame(gap_rows).to_csv(f'{a.out}/gap_table.csv', index=False); pd.DataFrame(rank_rows).to_csv(f'{a.out}/rank_stability.csv', index=False)
pd.DataFrame(ov_rows).to_csv(f'{a.out}/overlap_table.csv', index=False); pd.DataFrame(cost_rows).to_csv(f'{a.out}/cost_table.csv', index=False)
if h5_rows: pd.DataFrame(h5_rows).to_csv(f'{a.out}/h5_groups.csv', index=False)
print('tables written to', a.out)

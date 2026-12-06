"""All figures from results tables (no hand-entered numbers). PYTHONPATH=src python scripts/make_figures.py --tables results/tables --out paper/figures"""
import argparse, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('--tables', default='results/tables'); ap.add_argument('--out', default='paper/figures'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
def T(n):
    f = f'{a.tables}/{n}.csv'
    if not os.path.exists(f) or os.path.getsize(f) < 5: return None
    return pd.read_csv(f)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
g = T('gap_table')
if g is not None:                                                          # Fig: degradation across protocols (RMSE relative to the random split)
    tasks = sorted(g.task.unique()); fig, ax = plt.subplots(1, len(tasks), figsize=(2.6 * len(tasks), 2.6), squeeze=False)
    for i, t in enumerate(tasks):
        d = g[g.task == t]; prot = [p for p in ['random', 'dedup_random', 'group_doi', 'group_inst', 'group_country', 'group_material', 'temporal70', 'temporal80'] if p in set(d.protocol)]
        base = d[d.protocol == 'random'].set_index('model').rmse
        for m in sorted(d.model.unique()):
            y = [d[(d.protocol == p) & (d.model == m)].rmse.values[0] / base[m] - 1 if m in base.index and len(d[(d.protocol == p) & (d.model == m)]) else np.nan for p in prot]; ax[0, i].plot(range(len(prot)), y, marker='o', ms=3, lw=1, label=m)
        ax[0, i].set_xticks(range(len(prot))); ax[0, i].set_xticklabels([p.replace('group_', '').replace('_random', '') for p in prot], rotation=45, ha='right'); ax[0, i].set_title(t); ax[0, i].axhline(0, c='k', lw=.5)
        if i == 0: ax[0, i].set_ylabel('RMSE change vs random split'); ax[0, i].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_degradation.pdf'); plt.close(fig)
    fig, ax = plt.subplots(1, len(tasks), figsize=(2.6 * len(tasks), 2.4), squeeze=False)            # Fig: model rank by protocol
    for i, t in enumerate(tasks):
        d = g[g.task == t].pivot_table(index='model', columns='protocol', values='rmse'); r = d.rank(axis=0); im = ax[0, i].imshow(r.values, cmap='viridis_r', aspect='auto')
        ax[0, i].set_xticks(range(r.shape[1])); ax[0, i].set_xticklabels([c.replace('group_', '') for c in r.columns], rotation=60, ha='right'); ax[0, i].set_yticks(range(r.shape[0])); ax[0, i].set_yticklabels(r.index if i == 0 else []); ax[0, i].set_title(t)
        for (y, x), v in np.ndenumerate(r.values): ax[0, i].text(x, y, int(v), ha='center', va='center', color='w', fontsize=6)
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_rank_reversals.pdf'); plt.close(fig)
h = T('h5_groups')
if h is not None:
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    for (t, p), d in h.groupby(['task', 'protocol']): ax.plot(d.n_groups, d.half_width / d.half_width.max(), marker='o', ms=3, lw=1, ls='-' if p == 'group_doi' else '--', label=f'{t} {p}')
    ax.set_xscale('log'); ax.set_xlabel('number of groups'); ax.set_ylabel('CI half-width (relative)'); ax.legend(fontsize=5, frameon=False); fig.tight_layout(); fig.savefig(f'{a.out}/fig_groups_uncertainty.pdf'); plt.close(fig)
c = T('counterfactual_effects')
if c is not None and 'share' in c:
    d = c[c.condition.isin(['C1', 'C2a', 'C2b', 'C2', 'C3'])]; tasks = sorted(d.task.unique()); fig, ax = plt.subplots(figsize=(3.6, 2.6)); w = 0.8 / max(1, d.condition.nunique())
    for j, cond in enumerate(sorted(d.condition.unique())):
        e = d[d.condition == cond].set_index('task').reindex(tasks); ax.bar(np.arange(len(tasks)) + j * w, e.share, w, yerr=[e.share - e.share_lo, e.share_hi - e.share], label=cond, capsize=1.5)
    ax.axhline(0.2, c='k', lw=.6, ls=':'); ax.set_xticks(np.arange(len(tasks)) + 0.3); ax.set_xticklabels(tasks, rotation=30, ha='right'); ax.set_ylabel('share of random-to-DOI RMSE gap'); ax.legend(fontsize=6, frameon=False); fig.tight_layout(); fig.savefig(f'{a.out}/fig_channel_share.pdf'); plt.close(fig)
dm = T('detector_metrics')
if dm is not None:
    kinds = sorted(dm.kind.unique()); fig, ax = plt.subplots(1, len(kinds), figsize=(2.2 * len(kinds), 2.4), squeeze=False)
    for i, k in enumerate(kinds):
        d = dm[dm.kind == k].groupby(['detector', 'level']).recall.mean().unstack(0)
        for dcol in d.columns: ax[0, i].plot(d.index, d[dcol], marker='o', ms=2, lw=.8, label=dcol, ls='--' if dcol.startswith('B_') else '-')
        ax[0, i].set_title(k, fontsize=7); ax[0, i].set_xlabel('contamination level'); ax[0, i].set_ylim(-.02, 1.02)
        if i == 0: ax[0, i].set_ylabel('recall at 95th-pct threshold')
    ax[0, -1].legend(fontsize=4, frameon=False, ncol=2); fig.tight_layout(); fig.savefig(f'{a.out}/fig_detection_sensitivity.pdf'); plt.close(fig)
cost = T('cost_table')
if cost is not None:
    fig, ax = plt.subplots(figsize=(3.2, 2.4)); d = cost.groupby(['task', 'model']).apply(lambda x: x.seconds.sum() / x.n.sum()).unstack(0)
    d.plot.bar(ax=ax, width=.8); ax.set_yscale('log'); ax.set_ylabel('seconds per fit incl. tuning'); ax.legend(fontsize=5, frameon=False); fig.tight_layout(); fig.savefig(f'{a.out}/fig_cost.pdf'); plt.close(fig)
print('figures in', a.out, sorted(os.listdir(a.out)))

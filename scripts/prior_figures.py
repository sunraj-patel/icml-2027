"""Figures from the two earlier studies (copied tables in prior_results/). python3 -I scripts/prior_figures.py -> paper/figures/fig_prior_*.pdf"""
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = {'random': '#257de0', 'doi': '#f47230', 'temporal': '#00b894', 'material': '#f2a600'}; LAB = {'random': 'Random', 'doi': 'DOI-grouped', 'temporal': 'Temporal', 'material': 'Composition-grouped'}
TXT, SEC = '#191919', '#666666'
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': SEC, 'axes.labelcolor': TXT, 'xtick.color': TXT, 'ytick.color': TXT, 'font.family': 'sans-serif'})
B = pd.read_csv('prior_results/battery/summary_full.csv'); B = B[(B.tier == 't2') & (B.variant == 'all') & (B.model == 'ens')]
r2 = B.pivot_table(index='target', columns='protocol', values='r2'); sd = B.pivot_table(index='target', columns='protocol', values='r2_sd')
P = pd.read_csv('prior_results/pdp/metrics.csv'); P = P[P.model == 'ens'].set_index(['arch', 'protocol'])
O = pd.read_csv('prior_results/battery/overlap.csv').groupby(['target', 'protocol']).name_seen.mean().unstack()
L = pd.read_csv('prior_results/battery/leakage_channels.csv'); L = L[L.protocol == 'doi'].groupby('target')[['rep_share', 'r2_rep', 'r2_new']].mean()
tg = ['capacity', 'voltage', 'energy', 'conductivity', 'coulombic_efficiency']; nm = {'capacity': 'Capacity', 'voltage': 'Voltage', 'energy': 'Energy', 'conductivity': 'Conduc-\ntivity', 'coulombic_efficiency': 'Coulombic\neff.'}
# Figure 1: R2 by split protocol
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={'width_ratios': [5, 2.2]}); prots = ['random', 'doi', 'temporal', 'material']; w = 0.2
for j, p in enumerate(prots):
    x = np.arange(len(tg)) + (j - 1.5) * w; a.bar(x, [r2.loc[t, p] for t in tg], w * 0.9, color=C[p], label=LAB[p], yerr=[sd.loc[t, p] for t in tg], error_kw=dict(lw=0.6, capsize=1.2, ecolor=SEC))
a.set_xticks(range(len(tg))); a.set_xticklabels([nm[t] for t in tg]); a.set_ylabel('Test $R^2$'); a.set_title('Battery database (text-mined, five properties)', fontsize=7, loc='left'); a.set_ylim(0, 0.68)
archs = [('overall', 'All'), ('pin', 'p-i-n'), ('nip', 'n-i-p')]; w2 = 0.35
for j, p in enumerate(['random', 'doi']):
    x = np.arange(3) + (j - 0.5) * w2; b.bar(x, [P.loc[(k, p), 'r2'] for k, _ in archs], w2 * 0.9, color=C[p], yerr=[P.loc[(k, p), 'r2_sd'] for k, _ in archs], error_kw=dict(lw=0.6, capsize=1.2, ecolor=SEC))
    for xi, (k, _) in zip(x, archs): b.text(xi, P.loc[(k, p), 'r2'] + P.loc[(k, p), 'r2_sd'] + 0.015, f"{P.loc[(k, p), 'r2']:.2f}", ha='center', fontsize=5.5, color=TXT)
b.set_xticks(range(3)); b.set_xticklabels([l for _, l in archs]); b.set_title('Perovskite database (PCE)', fontsize=7, loc='left'); b.set_ylim(0, 0.8)
h = [plt.Rectangle((0, 0), 1, 1, color=C[p]) for p in prots]; fig.legend(h, [LAB[p] for p in prots], ncol=4, frameon=False, fontsize=6.5, loc='lower center'); fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig('paper/figures/fig_prior_protocols.pdf'); plt.close(fig)
# Figure 2: what DOI grouping leaves in place
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7)); w = 0.2
for j, p in enumerate(prots):
    x = np.arange(len(tg)) + (j - 1.5) * w; a.bar(x, [O.loc[t, p] for t in tg], w * 0.9, color=C[p], label=LAB[p])
a.set_xticks(range(len(tg))); a.set_xticklabels([nm[t] for t in tg]); a.set_ylabel('Share of test records whose\nmaterial name occurs in training'); a.set_ylim(0, 1.05); a.set_title('Material overlap by split', fontsize=7, loc='left')
h2 = [plt.Rectangle((0, 0), 1, 1, color=C[p]) for p in prots]
x = np.arange(len(tg))
for i, t in enumerate(tg):
    b.plot([i, i], [L.loc[t, 'r2_new'], L.loc[t, 'r2_rep']], color=SEC, lw=0.8); b.scatter(i, L.loc[t, 'r2_new'], s=22, color=C['doi'], zorder=3, edgecolor='white', linewidth=0.8); b.scatter(i, L.loc[t, 'r2_rep'], s=22, color=C['random'], zorder=3, edgecolor='white', linewidth=0.8)
    b.text(i + 0.14, L.loc[t, 'r2_rep'], f"{L.loc[t, 'rep_share']:.0%}", fontsize=5.5, color=SEC, va='center')
b.scatter([], [], s=22, color=C['random'], label='value repeated from another publication'); b.scatter([], [], s=22, color=C['doi'], label='no such precedent')
b.set_xticks(x); b.set_xticklabels([nm[t] for t in tg]); b.set_ylabel('$R^2$ under the DOI-grouped split'); b.axhline(0, color=SEC, lw=0.4); b.set_ylim(-0.15, 0.95); b.set_title('Recurrence survives DOI grouping', fontsize=7, loc='left')
fig.legend(h2 + [plt.Line2D([], [], marker='o', ls='', color=C['random']), plt.Line2D([], [], marker='o', ls='', color=C['doi'])], [LAB[p] for p in prots] + ['$R^2$ of records with a repeated value', '$R^2$ of records without precedent'], ncol=3, frameon=False, fontsize=6, loc='lower center'); fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig('paper/figures/fig_prior_overlap.pdf'); plt.close(fig)
print('ok')

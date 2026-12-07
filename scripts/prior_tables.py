"""LaTeX tables for the two earlier studies from the copied result tables in prior_results/ (battery: summary_full.csv, overlap.csv, leakage_channels.csv; PDP: metrics.csv)."""
import pandas as pd, numpy as np
B = pd.read_csv('prior_results/battery/summary_full.csv'); B = B[(B.tier == 't2') & (B.variant == 'all') & (B.model == 'ens')]
r2 = B.pivot_table(index='target', columns='protocol', values='r2'); sd = B.pivot_table(index='target', columns='protocol', values='r2_sd')
O = pd.read_csv('prior_results/battery/overlap.csv').groupby(['target', 'protocol']).name_seen.mean().unstack()
L = pd.read_csv('prior_results/battery/leakage_channels.csv'); L = L[L.protocol == 'doi'].groupby('target')[['rep_share', 'r2_rep', 'r2_new']].mean()
P = pd.read_csv('prior_results/pdp/metrics.csv'); P = P[P.model == 'ens'].set_index(['arch', 'protocol'])
names = dict(capacity='capacity', voltage='voltage', energy='energy', conductivity='conductivity', coulombic_efficiency='Coulombic efficiency')
f = lambda x, s=None: f'{x:.3f}' + (f'$\\pm${s:.3f}' if s is not None else '')
lines = ['\\begin{tabular}{lrrrr}\\toprule', 'Task & Random & DOI & Temporal & Composition\\\\\\midrule']
for t in ['capacity', 'voltage', 'energy', 'conductivity', 'coulombic_efficiency']:
    lines.append(f"Battery: {names[t]} & {f(r2.loc[t,'random'], sd.loc[t,'random'])} & {f(r2.loc[t,'doi'], sd.loc[t,'doi'])} & {f(r2.loc[t,'temporal'], sd.loc[t,'temporal'])} & {f(r2.loc[t,'material'], sd.loc[t,'material'])}\\\\")
lines.append('\\midrule')
for a, nm in [('overall', 'all devices'), ('pin', 'p-i-n'), ('nip', 'n-i-p')]:
    lines.append(f"Perovskite PCE: {nm} & {f(P.loc[(a,'random'),'r2'], P.loc[(a,'random'),'r2_sd'])} & {f(P.loc[(a,'doi'),'r2'], P.loc[(a,'doi'),'r2_sd'])} & -- & --\\\\")
lines += ['\\bottomrule', '\\end{tabular}']; open('paper/tables/prior_r2.tex', 'w').write('\n'.join(lines))
lines = ['\\begin{tabular}{lrrrrrr}\\toprule', 'Battery task & Name in train: random & DOI & temporal & composition & Repeat share (DOI) & $R^2$ repeat / new\\\\\\midrule']
for t in ['capacity', 'voltage', 'energy', 'conductivity', 'coulombic_efficiency']:
    lines.append(f"{names[t]} & {O.loc[t,'random']:.2f} & {O.loc[t,'doi']:.2f} & {O.loc[t,'temporal']:.2f} & {O.loc[t,'material']:.2f} & {L.loc[t,'rep_share']:.2f} & {L.loc[t,'r2_rep']:.2f} / {L.loc[t,'r2_new']:.2f}\\\\")
lines += ['\\bottomrule', '\\end{tabular}']; open('paper/tables/prior_overlap.tex', 'w').write('\n'.join(lines))
G = pd.read_csv('prior_results/group_structure.csv'); G.to_csv('results_prior_structure_check.csv', index=False) if False else None
print(open('paper/tables/prior_r2.tex').read()); print(open('paper/tables/prior_overlap.tex').read())

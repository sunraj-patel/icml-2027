"""Schematics: counterfactual design (H1) and protocol-selection decision tree. python3 -I scripts/schematics.py -> paper/figures/fig_counterfactual_design.pdf, fig_decision_tree.pdf"""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
TXT, SEC, GR = '#191919', '#666666', '#c9c9c9'; BL, OR, AQ, YE = '#257de0', '#f47230', '#00b894', '#f2a600'
plt.rcParams.update({'font.size': 7, 'font.family': 'sans-serif'})
# ---- counterfactual design
fig, ax = plt.subplots(figsize=(6.6, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis('off')
ax.text(0, 50, 'a  Rows are assigned relative to a fixed test set T', fontsize=7.5, fontweight='bold', va='center')
parts = [('Test\nrows T', 10, YE), ('Same-curve\nrelatives', 12, BL), ('Other-curve\nrelatives', 13, OR), ('Same-institution rows\nfrom other publications', 24, AQ), ('Strict pool: unrelated publications\nand institutions', 41, GR)]
x = 0
for lab, w, c in parts:
    ax.add_patch(Rectangle((x, 38), w, 7, fc=c, ec='white', lw=1.5)); ax.text(x + w / 2, 41.5, lab, ha='center', va='center', fontsize=5.6, color=TXT if c in (GR, YE, AQ) else 'white'); x += w
ax.text(0, 35.0, 'rows of the test publications (5–10% of publications)', fontsize=5.8, color=SEC, va='center'); ax.plot([0, 35], [36.6, 36.6], color=SEC, lw=0.6)
ax.text(0, 31, 'b  Training sets differ in composition, not in size', fontsize=7.5, fontweight='bold', va='center')
conds = [('C0  strict', []), ('C1  + institution', [('inst', 12)]), ('C2a  + same-curve', [('sc', 12)]), ('C2b  + other-curve', [('oc', 12)]), ('C3  + all relatives', [('sc', 6), ('oc', 6), ('inst', 12)])]
col = dict(sc=BL, oc=OR, inst=AQ); n = 100 * 0.62; y = 25
for name, add in conds:
    ax.text(0, y + 1.6, name, fontsize=6.2, va='center', ha='left'); x0 = 21
    tot = sum(w for _, w in add); xs = x0
    for k, w in add: ax.add_patch(Rectangle((xs, y), w * 0.62, 3.2, fc=col[k], ec='white', lw=1)); xs += w * 0.62
    ax.add_patch(Rectangle((xs, y), n - tot * 0.62 + 0, 3.2, fc=GR, ec='white', lw=1)); y -= 4.4
ax.plot([21 + n, 21 + n], [y + 4.4, 28.2], color=SEC, lw=0.5, ls=':'); ax.text(21 + n + 1, 26.5, 'same size n', fontsize=5.8, color=SEC, va='center')
ax.text(0, y + 2.0, 'c  Effect of a channel = RMSE(C0) − RMSE(Cx) on the same T, averaged over seeds.', fontsize=6.4, va='center'); ax.text(0, y - 0.6, '    Control: C0 against an independent strict subsample of the same size.', fontsize=6.4, va='center')
fig.savefig('paper/figures/fig_counterfactual_design.pdf', bbox_inches='tight'); plt.close(fig)
# ---- decision tree
fig, ax = plt.subplots(figsize=(6.6, 4.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis('off')
def box(x, y, w, h, t, fc='white', ec=SEC, fs=6.0, bold=False): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', fc=fc, ec=ec, lw=0.8)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=TXT, fontweight='bold' if bold else 'normal')
def arr(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=6, lw=0.7, color=SEC))
box(28, 59, 44, 6, 'What will the model be asked to predict?', fc='#eef3fb', ec=BL, bold=True)
qs = [('New rows from\nknown sources', 'Random split\nafter grouping\nduplicates', 'needs:\nduplicate resolution\nreport:\nnear-duplicate share'),
      ('New\npublications', 'Group by\npublication', 'needs:\npublication id\nreport:\nmaterial overlap'),
      ('New institutions\nor labs', 'Group by institution\n(overlap-\nminimising)', 'needs:\ninstitution entities\nreport: residual\noverlap, error'),
      ('Future\nexperiments', 'Temporal split\n(forward only)', 'needs:\ndates\nreport:\ncoverage by year'),
      ('New material\nsystems', 'Group by material\nor composition', 'needs:\nmaterial identity\nreport: number\nof material groups')]
xs = [0.5, 20.5, 40.5, 60.5, 80.5]
for (q, s_, n_), x in zip(qs, xs):
    box(x, 45, 19, 7, q, fc='white', fs=5.8); arr(50, 59, x + 9.5, 52.6); arr(x + 9.5, 45, x + 9.5, 41.6); box(x, 32.5, 19, 8.6, s_, fc='#fdf1ea', ec=OR, bold=True, fs=5.6); ax.text(x + 9.5, 30.2, n_, ha='center', va='top', fontsize=5.0, color=SEC)
ax.plot([10, 90], [19.6, 19.6], color=SEC, lw=0.6, ls=':'); arr(28, 19.6, 28, 17.8)
box(8, 11, 40, 6.8, 'Enough effective groups, G \u2265 G*?', fc='#eef3fb', ec=BL, bold=True); ax.text(8, 9.6, 'G* is estimated from the group-subsampling experiment', fontsize=5.2, color=SEC, va='top')
box(55, 12, 20, 5, 'Yes: use it as primary', fc='#e9f7f2', ec=AQ); box(78, 11.5, 21, 6, 'No: add a milder split,\nstate the wider interval', fc='#fdf6e3', ec=YE)
arr(48, 14.4, 55, 14.4); arr(75, 14.5, 78, 14.5)
box(10, 0.8, 80, 4.6, 'Always report at least two protocols with their overlap profile (duplicate, source, institution, material, time)', fc='#eef3fb', ec=BL, fs=6.0, bold=True)
fig.savefig('paper/figures/fig_decision_tree.pdf', bbox_inches='tight'); plt.close(fig)
print('ok')

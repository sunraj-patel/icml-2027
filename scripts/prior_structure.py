"""Group structure of the two earlier databases (reads the original project files; output cached in prior_results/group_structure.csv)."""
import pandas as pd, numpy as np
rows = []
d = pd.read_parquet('/Users/sunraj/Desktop/code/battery/data/battery_features.parquet', columns=['target', 'doi_group'])
q = pd.read_csv('/Users/sunraj/Desktop/College/S6/UGP/ml_paper/data/dataset_json_enriched.csv', usecols=['Ref_DOI_number'])
for name, g in [(f'battery:{t}', x.doi_group) for t, x in d.groupby('target')] + [('perovskite:PCE', q.Ref_DOI_number)]:
    c = g.astype(str).value_counts(); p = c / c.sum(); rows.append(dict(dataset=name, rows=int(len(g)), groups=int(len(c)), eff_groups=round(float(1 / np.sum(p ** 2))), size_median=float(c.median()), size_max=int(c.max())))
pd.DataFrame(rows).to_csv('prior_results/group_structure.csv', index=False); print(pd.DataFrame(rows))

"""Basic provenance audit of a tabular dataset. Usage: audit_basic.py name path group_col [sep] [target cols...]"""
import sys, json, pandas as pd, numpy as np
name, path, gcol = sys.argv[1:4]
sep = sys.argv[4] if len(sys.argv) > 4 else ','
targets = sys.argv[5:]
df = pd.read_csv(path, sep=sep, encoding='latin-1') if path.endswith('.csv') else pd.read_excel(path)
out = {'name': name, 'rows': len(df), 'cols': df.shape[1]}
g = df[gcol].astype(str).str.strip().where(df[gcol].notna())
out['group_missing'] = int(g.isna().sum())
sz = g.value_counts()
out['n_groups'] = int(len(sz))
out['group_size_min_med_max'] = [int(sz.min()), float(sz.median()), int(sz.max())]
out['top1_share'] = float(sz.iloc[0]/len(df)); out['top10_share'] = float(sz.iloc[:10].sum()/len(df))
p = (sz/sz.sum()).values; out['eff_n_groups(1/sum p^2)'] = float(1/np.sum(p**2))
out['singleton_groups'] = int((sz==1).sum())
feat = [c for c in df.columns if c != gcol and c not in targets]
out['exact_dup_rows_all_cols'] = int(df.duplicated().sum())
d = df.drop_duplicates()
k = d.duplicated(subset=feat, keep=False)
out['rows_sharing_features_with_other_row'] = int(k.sum())
# feature-duplicates spanning >1 group
if k.any():
    grp = d[k].groupby(feat, dropna=False)[gcol].nunique()
    out['feature_dup_clusters'] = int(len(grp)); out['feature_dup_clusters_spanning_groups'] = int((grp>1).sum())
for t in targets:
    if t in df: out[f'n_{t}'] = int(df[t].notna().sum())
print(json.dumps(out, indent=1))

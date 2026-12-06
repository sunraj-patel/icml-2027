"""Reproducible provenance audit of candidate datasets. Reads audit_raw/ (not tracked), writes docs/01_dataset_audit.csv.
Run: python3 -I scripts/audit_all.py  (from repo root). Group sizes: rows per group; eff = 1/sum(p^2)."""
import pandas as pd, numpy as np
R = 'audit_raw/'
def gstats(ds, unit, g, n_rows, extra=''):
    g = g.dropna().astype(str).str.strip().str.lower(); sz = g.value_counts(); p = sz / sz.sum()
    return dict(dataset=ds, grouping=unit, rows=n_rows, groups=len(sz), size_median=float(sz.median()), size_max=int(sz.max()),
                top1_share=round(float(sz.iloc[0] / sz.sum()), 3), eff_groups=round(float(1 / (p**2).sum()), 1),
                singletons=int((sz == 1).sum()), group_missing=int(n_rows - len(g)), note=extra)
rows = []
cu = pd.read_csv(R + 'cu/cu.csv', sep=';', encoding='latin-1')
rows.append(gstats('copper_alloys', 'DOI (recorded)', cu['DOI'], len(cu), 'no year/institution field; year would need Crossref (reconstructed)'))
mp = pd.read_csv(R + 'mpea/MPEA_dataset.csv', encoding='latin-1')
rows.append(gstats('MPEA', 'Reference ID (recorded)', mp['IDENTIFIER: Reference ID'], len(mp), 'year recorded 2004-2019; no institution'))
cc = pd.read_excel(R + 'concrete/SCM-based_concrete.xlsx'); cc.columns = [c.strip() for c in cc.columns]
cc['ref'] = cc['Reference'].ffill()
rows.append(gstats('SCM_concrete', 'Reference (recorded on 137 rows only; forward-filled = reconstructed)', cc['ref'], len(cc),
                   'missing values coded -1; only compressive strength complete'))
f = R + 'amfat/am.xlsx'
P = pd.read_excel(f, sheet_name='parameter', header=1); P.columns = [str(c).replace('\n', ' ').strip() for c in P.columns]
for sh in ['S-N', 'e-N', 'dadn']:
    D = pd.read_excel(f, sheet_name=sh); D.columns = [c.replace('\n', ' ').strip() for c in D.columns]
    M = D.merge(P, on='dataset id', how='left')
    for g, lab in [('DOI', 'DOI (recorded)'), ('institution', 'institution string (recorded; multi-institution lists)'), ('name of the material', 'material (recorded)'), ('dataset id', 'curve id (recorded)')]:
        rows.append(gstats('AM_fatigue_' + sh, lab, M[g], len(M), f"year {int(M['year of publication'].min())}-{int(M['year of publication'].max())} recorded"))
out = pd.DataFrame(rows); out.to_csv('docs/01_dataset_audit.csv', index=False); print(out.to_string())

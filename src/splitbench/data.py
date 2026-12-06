"""Task loaders. A Task holds features X, target y, per-row group labels, optional year, and per-row institution entity lists.
Raw files live in DATA_ROOT (untracked). Identity/curation columns are excluded from X (see FORBIDDEN_* and docs/02)."""
import re, itertools, collections, hashlib
from dataclasses import dataclass, field
import numpy as np, pandas as pd
DATA_ROOT = 'audit_raw/'

@dataclass
class Task:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    groups: dict            # key -> np.ndarray of labels (str), one per row
    year: np.ndarray = None
    inst_entities: list = None   # per row: tuple of institution entities (AM only)
    notes: dict = field(default_factory=dict)
    def dupkey(self):
        h = pd.util.hash_pandas_object(self.X.round(6).astype(str), index=False).values
        return h.astype(str)

def _num(v):
    """first number in a cell like '30.5, 61.3' or '250'; NaN otherwise."""
    if pd.isna(v): return np.nan
    if isinstance(v, (int, float, np.number)): return float(v)
    m = re.findall(r'-?\d+\.?\d*', str(v)); return float(np.mean([float(x) for x in m])) if m else np.nan

def _norm(t):
    t = re.sub(r'[^a-z0-9& ]+', ' ', t.lower().strip()); return re.sub(r'\s+', ' ', t).strip()
MERGE = {'qunitus technol ab': 'quintus technol ab', 'astar inst mat res & engn': 'astar',
         'astar singapore inst mfg technol': 'astar', 'coimbra polytech isec': 'inst politecn coimbra'}   # reviewed, docs/02

def _inst_communities(paper_entities):
    """frozen institution grouping: greedy-modularity communities of the institution co-authorship graph; a paper is assigned
    to the community of its most frequent institution (reconstructed, docs/02)."""
    import networkx as nx
    from networkx.algorithms.community import greedy_modularity_communities
    deg = collections.Counter(e for es in paper_entities.values() for e in set(es))
    I = nx.Graph(); [I.add_nodes_from(es) for es in paper_entities.values()]
    [I.add_edges_from(itertools.combinations(set(es), 2)) for es in paper_entities.values()]
    comms = sorted(greedy_modularity_communities(I), key=lambda c: (-len(c), sorted(c)[0]))   # deterministic order
    cof = {e: i for i, c in enumerate(comms) for e in sorted(c)}
    return {d: f'c{cof[max(sorted(es), key=lambda e: (deg[e], e))]}' for d, es in paper_entities.items()}

AM_DROP = ['dataset id', 'title', 'authors', 'source of the publication', 'year of publication', 'institution', 'country and region',
           'funding agency', 'DOI', 'method of extraction', 'rating score', 'AM machine', 'fatigue machine', 'fatigue standard',
           'specimens description', 'processing sequence and parameters']   # identity / curation / free-text-with-paper-identity
AM_CAT = ['name of the material', 'types of AM', 'AM environment', 'scan pattern', 'types of feedstock', 'types of fatigue tests',
          'fatigue environment', 'load control', 'types of fatigue data', 'speed function']

def load_am_sn(tier='A'):
    f = DATA_ROOT + 'amfat/am.xlsx'
    P = pd.read_excel(f, sheet_name='parameter', header=1); P.columns = [str(c).replace('\n', ' ').strip() for c in P.columns]
    S = pd.read_excel(f, sheet_name='S-N'); S.columns = [c.replace('\n', ' ').strip() for c in S.columns]
    n0 = len(S); S = S[S['runout'] == 0].copy()          # right-censored points excluded from the regression target
    M = S.merge(P, on='dataset id', how='left'); assert M['DOI'].notna().all()
    y = np.log10(M['life N (cycle)'].values)
    feat = M.drop(columns=AM_DROP + ['life N (cycle)', 'runout'])
    for c in feat.columns:
        feat[c] = feat[c].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object) if c in AM_CAT else feat[c].map(_num)
    feat = feat.rename(columns=lambda c: c.replace('σ', 'sigma'))
    pe = {d: [MERGE.get(_norm(t), _norm(t)) for t in str(s).split(';') if _norm(t)] for d, s in P.drop_duplicates('DOI')[['DOI', 'institution']].values}
    comm = _inst_communities(pe)
    doi = M['DOI'].astype(str).str.strip().str.lower().values
    return Task('am_sn', feat.reset_index(drop=True), y,
                groups=dict(doi=doi, curve=M['dataset id'].astype(str).values, material=M['name of the material'].astype(str).values,
                            inst=np.array([comm[d] for d in M['DOI']]), country=M['country and region'].astype(str).values),
                year=M['year of publication'].values.astype(float),
                inst_entities=[tuple(pe[d]) for d in M['DOI']],
                notes=dict(runout_excluded=int(n0 - len(S)), target='log10(life N)'))

def load_mpea(tier='A'):
    from pymatgen.core import Composition
    d = pd.read_csv(DATA_ROOT + 'mpea/MPEA_dataset.csv', encoding='latin-1')
    d = d[d['PROPERTY: YS (MPa)'].notna()].reset_index(drop=True)
    comps = [Composition(f.replace(' ', '')).fractional_composition.get_el_amt_dict() for f in d['FORMULA']]
    C = pd.DataFrame(comps).fillna(0.0); C = C.loc[:, (C > 0).mean() >= 0.01]; C.columns = ['el_' + c for c in C.columns]
    X = pd.concat([C, d[['PROPERTY: Processing method', 'PROPERTY: Type of test']].rename(columns=lambda c: c.split(': ')[1]),
                   d[['PROPERTY: Test temperature ($^\\circ$C)']].rename(columns=lambda c: 'test_temp_C')], axis=1)
    return Task('mpea_ys', X, d['PROPERTY: YS (MPa)'].values.astype(float),
                groups=dict(doi=d['REFERENCE: doi'].astype(str).str.lower().values, ref=d['IDENTIFIER: Reference ID'].astype(str).values,
                            material=d['FORMULA'].astype(str).values),
                year=d['REFERENCE: year'].values.astype(float), notes=dict(target='yield strength MPa'))

def load_concrete(tier='A'):
    d = pd.read_excel(DATA_ROOT + 'concrete/SCM-based_concrete.xlsx'); d.columns = [c.strip() for c in d.columns]
    d['ref'] = d['Reference'].ffill()                      # reconstructed (docs/01 item 6)
    t = 'Cylinder compressive strength (MPa)'
    X = d[['Cement(kg/m3)', 'Water(kg/m3)', 'Coarse aggregate(kg/m3)', 'Fine aggregate(kg/m3)', 'FA (kg/m3)', 'SF (kg/m3)', 'GGBFS (kg/m3)', 'SP (kg/m3)']].copy()
    assert (d[t] > 0).all()
    return Task('concrete_cs', X.reset_index(drop=True), d[t].values.astype(float), groups=dict(doi=d['ref'].astype(str).str.lower().values),
                notes=dict(target='cylinder compressive strength MPa', group_reconstructed='forward-fill'))

def load_copper(tier='A'):
    d = pd.read_csv(DATA_ROOT + 'cu/cu.csv', sep=';', encoding='latin-1'); t = 'Electrical conductivity (%IACS)'
    d = d[d[t].notna()].reset_index(drop=True)
    drop = ['DOI', 'Alloy formula', 'Hardness (HV)', 'Yield strength (MPa)', 'Ultimate tensile strength (MPa)', t]
    X = d.drop(columns=drop)
    for c in X.columns:
        if X[c].dtype == object and c not in ('Alloy class', 'Aging', 'Secondary thermo-mechanical process'): X[c] = X[c].map(_num)
    return Task('cu_ec', X, d[t].values.astype(float),
                groups=dict(doi=d['DOI'].astype(str).str.strip().str.lower().values, material=d['Alloy formula'].astype(str).values),
                notes=dict(target='electrical conductivity %IACS'))

LOADERS = dict(am_sn=load_am_sn, mpea_ys=load_mpea, concrete_cs=load_concrete, cu_ec=load_copper)

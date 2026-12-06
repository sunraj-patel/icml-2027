"""Entity resolution of AM-fatigue institution strings (WoS-style, ';'-separated, alphabetical order => no corresponding-author info).
Outputs: docs/02_am_institution_merges.csv (candidate merges for manual review), prints component structure."""
import pandas as pd, re, difflib, itertools, collections, sys
P = pd.read_excel('audit_raw/amfat/am.xlsx', sheet_name='parameter', header=1); P.columns = [str(c).replace('\n', ' ').strip() for c in P.columns]
u = P.drop_duplicates('DOI')[['DOI', 'institution', 'country and region']].copy()
def norm(t):
    t = t.lower().strip(); t = re.sub(r'[^a-z0-9& ]+', ' ', t); return re.sub(r'\s+', ' ', t).strip()
toks = collections.Counter(norm(t) for s in u['institution'] for t in str(s).split(';') if t.strip())
names = sorted(toks); print('normalised tokens', len(names))
cands = []
for a, b in itertools.combinations(names, 2):
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if r >= 0.85: cands.append((a, b, round(r, 3), toks[a], toks[b]))
pd.DataFrame(cands, columns=['a', 'b', 'ratio', 'n_a', 'n_b']).to_csv('docs/02_am_institution_merges.csv', index=False)
print(len(cands), 'candidate pairs'); [print(c) for c in sorted(cands, key=lambda x: -x[2])]

# ---- reviewed merges (manual review of docs/02_am_institution_merges.csv + keyword scan; see docs/02_am_institution_resolution.md)
MERGE = {'qunitus technol ab': 'quintus technol ab',                      # typo, reviewed true
         'astar inst mat res & engn': 'astar', 'astar singapore inst mfg technol': 'astar',   # same parent agency (hierarchy, level-1 merge)
         'coimbra polytech isec': 'inst politecn coimbra'}                 # ISEC is a school of IPC (hierarchy, level-1 merge)
import networkx as nx
def build(level):
    G = nx.Graph(); ent = {}
    for doi, s in zip(u['DOI'], u['institution']):
        es = []
        for t in str(s).split(';'):
            n = norm(t)
            if not n: continue
            if level >= 1: n = MERGE.get(n, n)
            es.append(n)
        ent[doi] = es
        for e in es: G.add_edge(('p', doi), ('i', e))
    return G, ent
for level in (0, 1):
    G, ent = build(level)
    comps = [c for c in nx.connected_components(G)]
    psz = sorted([sum(1 for n in c if n[0] == 'p') for c in comps], reverse=True)
    n_p = len(u); print(f'\nlevel {level}: papers {n_p}, institutions {sum(1 for n in G if n[0]=="i")}, components {len(psz)}, giant={psz[0]} ({psz[0]/n_p:.1%}), top5={psz[:5]}, singleton-paper comps={sum(1 for x in psz if x==1)}')
    # remove top hubs by degree and recompute
    deg = sorted(((G.degree(n), n[1]) for n in G if n[0] == 'i'), reverse=True)[:10]; print('top institutions by #papers', deg)
    for k in (3, 10):
        H = G.copy(); H.remove_nodes_from([('i', e) for _, e in deg[:k]])
        H.remove_nodes_from([n for n in list(H) if n[0] == 'p' and H.degree(n) == 0 and False])
        cc = [c for c in nx.connected_components(H)]; ps = sorted([sum(1 for n in c if n[0]=='p') for c in cc], reverse=True)
        print(f'  without top-{k} hubs: components {len(ps)}, giant={ps[0]} ({ps[0]/n_p:.1%})')

# ---- residual overlap of fold assignments (5 folds), level-1 entities
import random, numpy as np
G, ent = build(1); dois = list(ent); K = 5
inst_deg = collections.Counter(e for es in ent.values() for e in set(es))
def residual(fold_of_paper):
    """share of papers having >=1 institution that also appears on a paper in a different fold"""
    inst_folds = collections.defaultdict(set)
    for d, es in ent.items():
        for e in es: inst_folds[e].add(fold_of_paper[d])
    return float(np.mean([any(len(inst_folds[e]) > 1 for e in es) for es in ent.values()]))
res = {}
for seed in range(20):
    rnd = random.Random(seed); res.setdefault('random_paper', []).append(residual({d: rnd.randrange(K) for d in dois}))
# modal-institution grouping: paper -> its most frequent institution; folds by shuffled institution bins balanced by #papers
for seed in range(20):
    rnd = random.Random(seed)
    modal = {d: max(es, key=lambda e: inst_deg[e]) for d, es in ent.items()}
    groups = collections.defaultdict(list)
    for d, m in modal.items(): groups[m].append(d)
    order = list(groups); rnd.shuffle(order); order.sort(key=lambda g: -len(groups[g]) + rnd.random())
    load = [0] * K; fold = {}
    for g in order:
        k = int(np.argmin(load)); load[k] += len(groups[g]); [fold.__setitem__(d, k) for d in groups[g]]
    res.setdefault('modal_institution_groups', []).append(residual(fold))
# graph communities (greedy modularity) on institution graph, packed into folds
from networkx.algorithms.community import greedy_modularity_communities
I = nx.Graph(); [I.add_edges_from(itertools.combinations(set(es), 2)) for es in ent.values()]; [I.add_node(e) for es in ent.values() for e in es]
comms = list(greedy_modularity_communities(I)); print('\ninstitution communities', len(comms), 'sizes top5', sorted((len(c) for c in comms), reverse=True)[:5])
for seed in range(20):
    rnd = random.Random(seed); cof = {e: i for i, c in enumerate(comms) for e in c}
    pap = collections.defaultdict(list)
    for d, es in ent.items(): pap[cof[max(es, key=lambda e: inst_deg[e])]].append(d)
    order = list(pap); rnd.shuffle(order); order.sort(key=lambda g: -len(pap[g]) + rnd.random())
    load = [0] * K; fold = {}
    for g in order:
        k = int(np.argmin(load)); load[k] += len(pap[g]); [fold.__setitem__(d, k) for d in pap[g]]
    res.setdefault('community_groups', []).append(residual(fold)); res.setdefault('community_max_fold_share', []).append(max(load) / len(dois))
print('\nresidual institution overlap (share of papers with an institution also on a paper in another fold), K=5, 20 seeds')
for k, v in res.items(): print(f'  {k}: mean {np.mean(v):.3f} sd {np.std(v):.3f}')

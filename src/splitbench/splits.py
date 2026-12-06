"""Split ladder. Every protocol yields (train_idx, test_idx, meta). Group protocols are size-balanced, seed-shuffled bin packings
of whole groups, so no group label is shared between train and test. 'temporal' holds out the latest papers by year."""
import hashlib, numpy as np

PROTOCOLS = ['random', 'dedup_random', 'group_doi', 'group_inst', 'group_country', 'group_material', 'temporal']

def assign_groups(labels, K, rng):
    u, inv, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    order = rng.permutation(len(u)); order = order[np.argsort(-cnt[order], kind='stable')]
    load = np.zeros(K); fold = np.empty(len(u), int)
    for g in order:
        k = int(np.argmin(load)); fold[g] = k; load[k] += cnt[g]
    return fold[inv]

def _key(task, protocol):
    if protocol == 'dedup_random': return task.dupkey()
    return task.groups[{'group_doi': 'doi', 'group_inst': 'inst', 'group_country': 'country', 'group_material': 'material'}[protocol]]

def available(task):
    p = ['random', 'dedup_random', 'group_doi']
    p += [x for x, k in [('group_inst', 'inst'), ('group_country', 'country'), ('group_material', 'material')] if k in task.groups]
    if task.year is not None: p.append('temporal')
    return p

def outer_splits(task, protocol, seed, K=5):
    n = len(task.y); rng = np.random.default_rng(seed)
    if protocol == 'random': fold = rng.integers(0, K, n) if False else assign_groups(np.arange(n).astype(str), K, rng)
    elif protocol == 'temporal':
        # two cutoffs (70% and 80% of rows by paper year); deterministic, so seeds do not vary it
        out = []
        for q in (0.7, 0.8):
            cut = np.quantile(task.year, q); tr = np.where(task.year <= cut)[0]; te = np.where(task.year > cut)[0]
            if len(te) > 20 and len(tr) > 20: out.append((tr, te, dict(cutoff_year=float(cut), q=q)))
        return out
    else: fold = assign_groups(_key(task, protocol), K, rng)
    return [(np.where(fold != k)[0], np.where(fold == k)[0], dict(fold=k)) for k in range(K)]

def inner_splits(task, train_idx, protocol, seed, K=3):
    """tuning folds drawn inside the training set with the SAME grouping rule as the outer split (no test group is ever seen)."""
    rng = np.random.default_rng(seed + 1000); sub = task.year[train_idx] if task.year is not None else None
    if protocol == 'temporal':
        cut = np.quantile(sub, 0.75); tr = train_idx[sub <= cut]; va = train_idx[sub > cut]
        if len(va) > 20 and len(tr) > 20: return [(tr, va)]
        protocol = 'group_doi'
    key = np.arange(len(train_idx)).astype(str) if protocol == 'random' else _key(task, protocol)[train_idx]
    fold = assign_groups(key, K, rng)
    return [(train_idx[fold != k], train_idx[fold == k]) for k in range(K)]

def fingerprint(test_idx): return hashlib.md5(np.asarray(test_idx, np.int64).tobytes()).hexdigest()[:12]

def overlap(task, tr, te):
    """share of TEST rows whose provenance label also occurs in TRAIN (descriptive; not by itself evidence of leakage)."""
    out = {}
    for k, lab in task.groups.items(): out[f'share_{k}_in_train'] = float(np.isin(lab[te], np.unique(lab[tr])).mean())
    dk = task.dupkey(); out['share_feature_dup_in_train'] = float(np.isin(dk[te], np.unique(dk[tr])).mean())
    if task.inst_entities is not None:
        tr_ent = set(e for i in np.unique(task.groups['doi'][tr], return_index=True)[1] for e in task.inst_entities[tr[i]])
        out['share_inst_entity_in_train'] = float(np.mean([any(e in tr_ent for e in task.inst_entities[i]) for i in te]))
    y = task.y; out['target_smd'] = float((y[te].mean() - y[tr].mean()) / (y.std() + 1e-12))
    out['n_train'], out['n_test'] = int(len(tr)), int(len(te))
    return out

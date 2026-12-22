"""Matching V3.2 ME experiments. No implicit label building or split changes."""
import numpy as np
import pandas as pd

ME_TYPES = ('Subsolid', 'Solid', 'Calcified')
ARMS = ('E1', 'E2', 'E3')


class METargets:
    type_names = ME_TYPES

    def __init__(self, meta, csv_path, arm, weak_weight=0.5, former_weight=0.5):
        if arm not in ARMS or not all(0 < w <= 1 for w in (weak_weight, former_weight)):
            raise ValueError('Expected E1/E2/E3 and tier weights in (0, 1]')
        self.arm = arm
        t = pd.read_csv(csv_path, keep_default_na=False)
        keys = ['Volumename', 'nodule_id', 'split', 'lobe']
        if set(t.split) != {'train', 'val'} or not t.Volumename.str.startswith('CHEST').all():
            raise ValueError('Expected ME train and val labels only')
        if t.duplicated(keys[:2]).any() or meta.duplicated(keys[:2]).any():
            raise ValueError('Duplicate nodule key')
        m = meta[keys].merge(t, how='left', on=keys, validate='one_to_one', sort=False)
        if len(m) != len(t) or m.tier.isna().any():
            raise ValueError('ME label keys, lobes or splits do not match cache')
        names = {name: i for i, name in enumerate(ME_TYPES)}
        weights = {'Strong': 1., 'Weak': weak_weight, 'FormerPartial': former_weight}
        if not m.tier.isin([*weights, 'None', 'MIL']).all():
            raise ValueError('Invalid V3.2 tier')
        direct = m.tier.isin(weights)
        if not m.type_set[direct].isin(names).all() or m.type_set[~direct].ne('').any():
            raise ValueError('Expected three-class V3.2 labels')
        if not m.type_label.eq(m.type_set.map(names).fillna(-1)).all():
            raise ValueError('Unexpected type ID order')
        self.bag = m.bag_id.to_numpy(dtype=np.int64)
        if not (m.bag_id.ge(0).eq(m.tier.eq('MIL')) & m.bag_mentions.ne('').eq(m.tier.eq('MIL'))).all():
            raise ValueError('MIL and direct labels must be disjoint')
        self.ments = {}
        eye = np.eye(len(names), dtype=np.float32)
        for b, g in m[m.tier == 'MIL'].groupby('bag_id'):
            if len(g) < 2 or len(g[['Volumename', 'split', 'lobe', 'bag_mentions']].drop_duplicates()) != 1:
                raise ValueError(f'Invalid or mixed MIL bag {b}')
            words = g.bag_mentions.iloc[0].split(';')
            if len(set(words)) != len(words) or not set(words) <= names.keys():
                raise ValueError(f'Invalid MIL targets in bag {b}')
            self.ments[int(b)] = [eye[names[w]] for w in words]
        self.strong = m.tier.eq('Strong').to_numpy()
        self.expanded = m.type_label.to_numpy(dtype=np.int64)
        # Main validation always uses Strong. Other val labels are diagnostics only.
        include = self.strong | ((arm != 'E1') & m.split.eq('train').to_numpy() & direct.to_numpy())
        self.hard = np.where(include, self.expanded, -1)
        self.tset = np.zeros((len(m), len(names)), dtype=np.float32)
        self.tset[include] = eye[self.hard[include]]
        self.weight = np.where(include, m.tier.map(weights).fillna(0), 0).astype(np.float32)
        self.has_size = m.M1.ne('').to_numpy(copy=True)
        supplied = m.loc[self.has_size, 'M1'].to_numpy(dtype=float)
        reference = meta.eq_diam_mm.to_numpy(dtype=float)[self.has_size]
        if not np.allclose(supplied, reference, atol=0.00501, rtol=0):
            raise ValueError('M1 measurements disagree with the metadata')

    def class_weights(self, idx):
        # Fix class balancing across all arms, using only Strong train examples.
        labels = self.hard[idx][self.strong[idx]]
        counts = np.bincount(labels, minlength=len(ME_TYPES))
        if not counts.all():
            raise ValueError('Missing a Strong train class')
        w = 1 / np.sqrt(counts)
        return (w / np.average(w, weights=counts)).astype(np.float32)

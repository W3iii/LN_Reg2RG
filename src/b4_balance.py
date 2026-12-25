"""Train-only census. No model, optimizer, training loop or weight file."""
import math
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from Dataset.report_v2 import lobe_nodules, token_mask_for_spans
from regions import MAX_LESION_PER_REGION

NAMES = ('Subsolid', 'Solid', 'Calcified')
WORDS = {'ground-glass': 1, 'subsolid': 1, 'sub-solid': 1, 'part-solid': 1,
         'semisolid': 1, 'solid': 2, 'calcified': 3}


def class_mask(tokenizer, full, spans, labels):
    """0 = ordinary or ignored, 1..3 = type of the original V3 tag."""
    groups = [[], [], []]
    for a, b in spans:
        word = full[a:b].lower()
        if word not in WORDS:
            raise ValueError(f'Unmapped V3 Type word: {word!r}')
        groups[WORDS[word]-1].append((a, b))
    result = torch.zeros_like(labels)
    for code, group in enumerate(groups, 1):
        if not group:
            continue
        active = token_mask_for_spans(tokenizer, full, group, len(labels), len(labels))
        active &= labels.ne(-100)
        if result[active].any():
            raise ValueError('Conflicting classes on one token')
        result[active] = code
    return result


def class_weights(counts):
    """Inverse square root with the same mean Type weight as B4_weighted."""
    if len(counts) != 3 or min(counts) <= 0:
        raise ValueError(f'Need all three classes in train, got {counts}')
    scale = 3 * sum(counts) / sum(math.sqrt(n) for n in counts)
    return tuple(scale / math.sqrt(n) for n in counts)


def census(ds, seed):
    import nibabel as nib
    rng = random.Random(seed)
    counts = torch.zeros(4, dtype=torch.long)
    longest = 0
    for sample in tqdm(ds.data, desc='B4 train token census'):
        image = sample['image']
        volume = os.path.basename(image)
        # Match the training mask filter without reading CT or resizing volumes.
        areas = [area for area in sample if area != 'image' and
                 np.any(np.asanyarray(nib.load(sample[area][0]).dataobj))]
        rng.shuffle(areas)
        regions = dict(enumerate(areas))
        crops, slots = {}, {}
        for i, area in regions.items():
            ids = lobe_nodules(ds.reports_v2, volume, area, ds.nodule_boxes)
            crops[area] = [(None, n, None) for n in ids]
            slots[i] = [i * MAX_LESION_PER_REGION + j for j in range(len(ids))]
        row = ds._finish_v2(image, ds.instruction, regions, slots, crops, None, None, None, None)
        valid = row['label'][1:].ne(-100)
        counts += torch.bincount(row['type_mask'][1:][valid], minlength=4)
        longest = max(longest, int(row['attention_mask'].sum()))
    print(f'[B4] train cases={len(ds.data)} max_length={longest}/{ds.max_seq} ordinary={counts[0]}')
    if longest == ds.max_seq:
        raise ValueError('Sequence limit reached. Check truncation under lobe shuffling before weighting.')
    totals = counts[1:].tolist()
    print('[B4] supervised Type tokens:', dict(zip(NAMES, totals)), flush=True)
    weights = class_weights(totals)
    print('[B4] Type weights:', dict(zip(NAMES, weights)), flush=True)
    return weights


if __name__ == '__main__':
    import argparse
    from Dataset.radgenome_dataset_train import RadGenomeDataset_Train
    parser = argparse.ArgumentParser()
    for key in ('text_tokenizer', 'data_folder', 'mask_folder', 'csv_file', 'nodule_metadata'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = vars(parser.parse_args())
    seed = args.pop('seed')
    dataset = RadGenomeDataset_Train(**args, cache_dir=None, audit_only=True,
                                   lesion_tokens_per_nodule=3, direct_type=True,
                                   weight_types=True, balanced=True)
    census(dataset, seed)

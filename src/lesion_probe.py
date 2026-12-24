"""Paired B4 interventions on the exact embeddings consumed by LLaMA."""
import random
from pathlib import Path

import pandas as pd
import torch

from Dataset.report_v2 import lobe_nodules, region_target
from regions import MAX_LESION_PER_REGION, REGIONS
from size_placeholder import TAG, fill_report_v3

CLASSES = {'solid': 'Solid', 'calcified': 'Calcified', **dict.fromkeys(
    ('ground-glass', 'sub-solid', 'subsolid', 'part-solid'), 'Subsolid')}


def mentions(ds, volume, regions, report):
    """Locate attributable, unmasked Findings words in the actual teacher-forced target."""
    cursor = 0
    for i, area in regions.items():
        r = ds.reports_v2[volume].get(area, {})
        ids = lobe_nodules(ds.reports_v2, volume, area, ds.nodule_boxes)
        raw = r.get('text', '')
        body = region_target(raw, ids, True, keep_word=True)
        head = f'The region {i} is {area}: '
        if not report.startswith(head + body + ' ', cursor):
            raise ValueError('Report/slot alignment mismatch')
        start = cursor + len(head)
        cursor = start + len(body) + 1
        if not r.get('loss_mask', 1):
            continue
        for m in TAG.finditer(raw):
            kind, nid, word = m.groups()
            if kind != 'TYPE' or int(nid) not in ids or word not in CLASSES:
                continue
            # Insert a sentinel after the word inside its tag, preserving article correction.
            marked = raw[:m.end()-1] + '@@' + raw[m.end()-1:]
            left, right = region_target(marked, ids, True, keep_word=True).split('@@')
            if left + right != body or not left.endswith(word):
                raise ValueError('Cannot align type word')
            slot = i * MAX_LESION_PER_REGION + ids.index(int(nid))
            yield slot, word, start + len(left) - len(word)


def intervals(tokenizer, report, sites):
    ids = tokenizer.encode(report, add_special_tokens=False)
    spans = []
    for slot, word, pos in sites:
        before = tokenizer.encode(report[:pos].rstrip(), add_special_tokens=False)
        after = tokenizer.encode(report[:pos+len(word)], add_special_tokens=False)
        if ids[:len(before)] != before or ids[:len(after)] != after or len(after) <= len(before):
            continue  # no exact boundary in this tokenizer
        spans.append((slot, word, len(before), len(after)))
    return ids, spans


def intervene(x, positions, mode, donors=None):
    y = x.clone()
    for slot, idx in positions.items():
        if mode == 'zero_all':
            y[0, idx] = 0
        elif mode == 'zero_type':
            y[0, idx[1]] = 0
        elif mode == 'type_only':
            y[0, [idx[0], idx[2]]] = 0
        elif mode == 'shuffle_all':
            y[0, idx] = donors[slot].to(y)
        elif mode == 'swap_type' and slot in donors:
            y[0, idx[1]] = donors[slot][1].to(y)
    return y


def positions_for(tokenizer, lang, slots):
    result = {}
    for slot in slots:
        idx = []
        for j in range(3):
            tid = tokenizer.convert_tokens_to_ids(f'<lesion{3*slot+j}>')
            hits = (lang == tid).nonzero().flatten().tolist()
            if len(hits) != 1:
                raise ValueError(f'Missing or repeated token for slot {slot}')
            idx.append(hits[0])
        result[slot] = idx
    return result


def word_scores(model, x, ids, spans):
    if not spans:
        return []
    end = max(s[3] for s in spans)
    target = torch.tensor(ids[:end], device=x.device)
    suffix = model.lang_model.get_input_embeddings()(target[:-1])[None]
    logits = model.lang_model(inputs_embeds=torch.cat([x, suffix], 1), use_cache=False).logits
    scores = logits[0, x.size(1)-1:].float().log_softmax(-1)
    lp = scores.gather(1, target[:, None]).flatten()
    return [lp[a:b].sum().item() for _, _, a, b in spans]


@torch.inference_mode()
def run_probe(model, loader, ds, path):
    # Cache only final prompt embeddings on CPU. Reuse identical global and region features.
    tok = ds.text_tokenizer
    device = model.embedding_layer.weight.device
    cases, bank, labels = {}, {}, {}
    n_sites = 0
    for s in loader:
        vol = s['probe_volume'][0]
        slots = [i for i in s['lesion_slots'][0].tolist() if i >= 0]
        if not slots:
            continue
        lang = s['lang_x']
        pos = positions_for(tok, lang[0], slots)
        # Fail early if added-token ordering differs from MyEmbedding's lookup table.
        layer = model.embedding_layer
        first = layer.num_embeddings + 4 + 32 + 33 * len(REGIONS)
        for slot, idx in pos.items():
            if lang[0, idx].tolist() != [first + slot * 3 + j for j in range(3)]:
                raise ValueError('B4 tokenizer / embedding row mismatch')
        x = model.embedding_layer(
            {k: v.to(device) for k, v in s['vision_x'].items()},
            {k: v.to(device) for k, v in s['mask_x'].items()},
            lang.to(device), s['region2area'], s['lesion_x'].to(device), s['lesion_slots'].to(device)).cpu()
        report = s['gt_combined_report'][0]
        sites = list(mentions(ds, vol, s['region2area'][0], report))
        n_sites += len(sites)
        ids, spans = intervals(tok, report, sites)
        if any(slot not in pos for slot, *_ in spans):
            raise ValueError('Type annotation references a missing lesion slot')
        for slot, idx in pos.items():
            z = x[0, idx]
            if not torch.isfinite(z).all() or (z.float().norm(dim=-1) == 0).any():
                raise ValueError('Invalid projected lesion embedding')
            bank[vol, slot] = z
            classes = {CLASSES[w] for k, w, _ in sites if k == slot}
            if len(classes) == 1:
                labels[vol, slot] = classes.pop()
        cases[vol] = (x, pos, ids, spans, s['sizes_by_slot'][0], s['masked_regions'][0], report)
    if len(cases) < 2 or not any(c[3] for c in cases.values()):
        raise ValueError('Need multiple cases and aligned type mentions')
    rng = random.Random(42)
    rows, reports = [], []
    for vol, (x, pos, ids, spans, sizes, masks, report) in cases.items():
        x = x.to(device)
        others = [k for k in bank if k[0] != vol]
        shuffled = {k: rng.choice(others) for k in pos}
        modes = [('real', {}), ('zero_all', {}), ('zero_type', {}),
                 ('type_only', {}), ('shuffle_all', shuffled)]
        # Change one lesion at a time. Keep other mentions as within-case controls.
        for k in sorted({s[0] for s in spans}):
            if (vol, k) in labels:
                pool = [d for d in others if d in labels and labels[d] != labels[vol, k]]
                if pool:
                    modes.append(('swap_type', {k: rng.choice(pool)}))
        for mode, mapping in modes:
            y = intervene(x, pos, mode, {k: bank[d] for k, d in mapping.items()})
            scores = word_scores(model, y, ids, spans)
            if mode == 'real':
                baseline = scores
            changed = next(iter(mapping)) if mode == 'swap_type' else -1
            donor_class = labels[mapping[changed]] if changed >= 0 else ''
            for j, (slot, word, a, b) in enumerate(spans):
                rows.append(dict(volume=vol, mode=mode, changed=changed, donor_class=donor_class,
                                 slot=slot, word=word, start=a, tokens=b-a, logp=scores[j],
                                 real_minus_mode=baseline[j]-scores[j],
                                 role=('target' if slot == changed else 'control') if changed >= 0 else 'all'))
            generation = model.lang_model.generate(inputs_embeds=y, max_new_tokens=500,
                                                   do_sample=False, num_beams=1)
            raw = tok.batch_decode(generation, skip_special_tokens=True)[0]
            reports.append(dict(volume=vol, mode=mode, changed=changed, donors=str(mapping),
                                donor_class=donor_class, masked=str(masks), reference=report, raw=raw,
                                filled=fill_report_v3(raw, sizes)[0]))
        print('[probe]', len(reports), 'generations', flush=True)
    df = pd.DataFrame(rows)
    base = Path(path).with_suffix('')
    base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(base)+'.words.csv', index=False)
    pd.DataFrame(reports).to_csv(str(base)+'.reports.csv', index=False)
    per_case = df.groupby(['mode', 'role', 'volume']).real_minus_mode.mean()
    summary = per_case.groupby(level=[0, 1]).agg(['count', 'mean', 'std'])
    summary.to_csv(str(base)+'.summary.csv')
    print('Aligned Findings mentions:', len(df[df['mode'] == 'real']), '/', n_sites)
    print(summary)
    swap = df[df['mode'] == 'swap_type']
    if not swap.empty:
        paired = swap.groupby(['volume', 'changed', 'role']).real_minus_mode.mean().unstack()
        if {'target', 'control'} <= set(paired.columns):
            paired = paired.dropna()
            paired['target_minus_control'] = paired.target - paired.control
            paired.to_csv(str(base)+'.binding.csv')
            print('Within-case swaps with controls:', len(paired),
                  'mean target minus control:', paired.target_minus_control.mean())

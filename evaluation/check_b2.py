"""CPU-only B2 smoke test. No model downloads, optimizer steps or file outputs."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from Dataset.report_v2 import build_v2_text
from lesion_probe import intervene, run_probe, word_scores
from regions import REGIONS


class Tokenizer:
    def convert_tokens_to_ids(self, word):
        return 32201 + int(word[7:-1])

    def encode(self, text, **kwargs):
        return [ord(c) for c in text if c != ' ']

    def batch_decode(self, *args, **kwargs):
        return ['solid [SIZE#1]']


class Layer:
    weight = torch.ones(1)
    num_embeddings = 32000

    def __call__(self, vision, masks, lang, *args):
        return lang.float().unsqueeze(-1).expand(-1, -1, 4).clone()


class LM:
    def get_input_embeddings(self):
        return lambda t: torch.zeros(len(t), 4)

    def __call__(self, inputs_embeds, **kwargs):
        return SimpleNamespace(logits=torch.zeros(1, inputs_embeds.size(1), 128))

    def generate(self, **kwargs):
        return [[1]]


def main():
    x = torch.randn(1, 8, 4)
    pos = {0: [1, 2, 3], 1: [5, 6, 7]}
    y = intervene(x, pos, 'swap_type', {0: torch.ones(3, 4)})
    assert (x != y).any(-1).nonzero().tolist() == [[0, 2]]
    for mode, n in [('zero_all', 6), ('zero_type', 2), ('type_only', 4), ('real', 0)]:
        assert (intervene(x, pos, mode) != x).any(-1).sum() == n
    model = SimpleNamespace(embedding_layer=Layer(), lang_model=LM())
    score = word_scores(model, x, [12, 14, 15], [(0, 'x', 1, 3)])[0]
    assert abs(score + 2 * torch.log(torch.tensor(128.)).item()) < 1e-5
    ds = SimpleNamespace(text_tokenizer=Tokenizer(), nodule_boxes={}, reports_v2={},
                         n_tok=3, text_add_image_tokens=str, region_padding_tokens=[''], direct_type=True)
    loader = []
    area = REGIONS[0]
    for vol in ['a', 'b']:
        ds.reports_v2[vol] = {
            area: dict(text='A [TYPE#7=solid] nodule [SIZE#7] and [TYPE#9=ground-glass] nodule.',
                       ids=[7, 9], loss_mask=1),
            'impression': dict(text='[TYPE#7=solid] [SIZE#7]', loss_mask=0)}
        ds.nodule_boxes.update({(vol, i): (None, 4.) for i in [7, 9]})
        prompt, report, spans, sizes, gt = build_v2_text(
            ds, vol, '', {0: area}, {0: [0, 1]}, {area: [(None, 7, None), (None, 9, None)]})
        assert report == gt and '[TYPE' not in report and '[SIZE#1]' in report
        assert report[slice(*spans[0])] == 'solid [SIZE#0.1]'
        loader.append(dict(probe_volume=[vol], lesion_slots=torch.tensor([[0, 1]]),
                           lang_x=torch.arange(32201, 32207)[None], vision_x={}, mask_x={},
                           region2area=[{0: area}], lesion_x=x, gt_combined_report=[report],
                           sizes_by_slot=[sizes], masked_regions=[['impression']]))
    with patch.object(pd.DataFrame, 'to_csv') as save, patch.object(Path, 'mkdir'):
        run_probe(model, loader, ds, 'mock.csv')
        assert save.call_count == 4
    print('B2 smoke test passed')


if __name__ == '__main__':
    main()

import tqdm.auto as tqdm
import os
from typing import Optional, Dict, Sequence
from typing import List, Optional, Tuple, Union
import transformers
from dataclasses import dataclass, field
from Model.Reg2RG import Reg2RG
from Dataset.radgenome_dataset_test import RadGenomeDataset_Test
from Dataset.report_v2 import is_v2_csv, is_v3_csv
# from args.test_combined_region_radgenome.superpod import ModelArguments, DataArguments
from args.test_radgenome.jhcpu7 import ModelArguments, DataArguments
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from safetensors import safe_open
import random
import numpy as np
import pandas as pd

import json
from regions import REGIONS, tokens_per_lesion
from size_placeholder import fill_report, fill_report_v2, fill_report_v3

@dataclass
class DataCollator(object):

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        #print(instances) 'loss_reweight': reweight_tensor, 'key_words_query': emphasize_words
        acc_nums, lang_xs, vision_xs, mask_xs, region2areas, lesion_xs, lesion_slots_list, questions, gt_combined_reports = tuple([instance[key] for instance in instances] for key in ('acc_num', 'lang_x','vision_x', 'mask_x', 'region2area', 'lesion_x', 'lesion_slots', 'question', 'gt_combined_report'))
        # v2 extras (GT filled from masks, sizes for filling the prediction, loss-masked lobes)
        extras = {k: [instance[k] for instance in instances]
                  for k in ('gt_filled_report', 'sizes_by_slot', 'types_by_slot', 'masked_regions', 'probe_volume') if k in instances[0]}

        lang_xs = torch.cat([_.unsqueeze(0) for _ in lang_xs], dim = 0)

        # docs/LESION_TOKENS.md §4: pad lesion_x / lesion_slots to this batch's max
        # lesion count L, same as the train collator.
        max_lesions = max((lx.shape[0] for lx in lesion_xs), default=0)
        if max_lesions == 0:
            lesion_x = torch.zeros((len(instances), 0, 1, 64, 64, 32), dtype=torch.float32)
            lesion_slots = torch.zeros((len(instances), 0), dtype=torch.long)
        else:
            lesion_x = torch.stack([
                F.pad(lx, (0, 0, 0, 0, 0, 0, 0, 0, 0, max_lesions - lx.shape[0]))
                for lx in lesion_xs
            ], dim=0)
            lesion_slots = torch.stack([
                F.pad(ls, (0, max_lesions - ls.shape[0]), value=-1)
                for ls in lesion_slots_list
            ], dim=0)

        vision_temp = {area: [] for area in REGIONS}
        mask_temp = {area: [] for area in REGIONS}
        # get the shape of the vision tensor
        vision_shape = next(iter(vision_xs[0].values())).shape
        mask_shape = next(iter(mask_xs[0].values())).shape

        useless_regions = []
        
        for area in REGIONS:
            flag = False
            for i in range(len(vision_xs)):
                if area in vision_xs[i]:
                    vision_temp[area].append(vision_xs[i][area])
                    mask_temp[area].append(mask_xs[i][area])
                    flag = True
                else:
                    vision_temp[area].append(torch.zeros(vision_shape))
                    mask_temp[area].append(torch.zeros(mask_shape))
            if not flag:
                useless_regions.append(area)
        
        images = torch.cat([vision['image'].unsqueeze(0) for vision in vision_xs], dim = 0)
        
        # drop the useless regions from vision_temp
        for area in useless_regions:
            vision_temp.pop(area)
            mask_temp.pop(area)
        useful_regions = list(vision_temp.keys())
    
        vision_xs = {area: torch.cat([_.unsqueeze(0) for _ in vision_temp[area]], dim = 0) for area in useful_regions}
        # add image
        vision_xs['image'] = images
        
        mask_xs = {area: torch.cat([_.unsqueeze(0) for _ in mask_temp[area]], dim = 0) for area in useful_regions}

        # print(vision_xs.shape,vision_xs.dtype)
        return dict(
            acc_num=acc_nums,
            lang_x=lang_xs,
            vision_x=vision_xs,
            mask_x = mask_xs,
            region2area = region2areas,
            lesion_x = lesion_x,
            lesion_slots = lesion_slots,
            question = questions,
            gt_combined_report = gt_combined_reports,
            **extras,
        )

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


# 设置随机数种子
setup_seed(20)
# 预处理数据

def main():

    parser = transformers.HfArgumentParser((ModelArguments, DataArguments))
    (model_args, data_args) = parser.parse_args_into_dataclasses()
    print(model_args.ckpt_path)
    
    # 判断结果保存路径是否存在，不存在则创建
    v2 = is_v2_csv(data_args.report_file)
    v3 = is_v3_csv(data_args.report_file)
    columns = ["AccNum", "Question", "GT_combined_report", "Pred_combined_report"]
    if v2:
        # GT_combined_report / Pred_combined_report are filled with mask sizes (what evaluation
        # reads); the raw [SIZE#k] texts are kept beside them. Masked_regions: lobes whose GT
        # text describes a lesion with no mask (loss_mask = 0) -- exclude them from scoring.
        columns += ["GT_raw_report", "Pred_raw_report", "n_size_slots", "n_unfilled", "Masked_regions"]
        if v3:
            # GT v3: 'Impression: ...' after the lobes; [TYPE#..] filled from type_fill_csv when the
            # encoder's confidence reaches type_fill_min_conf, removed otherwise
            columns += ["n_type_slots", "n_type_filled"]
    elif data_args.size_placeholder:
        # Pred_combined_report is the filled report (what every evaluation reads);
        # the raw generation with its [SIZE] slots is kept beside it.
        columns += ["Pred_raw_report", "n_size_slots", "n_unfilled"]
    if model_args.probe_lesions:
        if not model_args.b2:
            raise ValueError('Probe requires B2')
        inferenced_id = []
    elif os.path.exists(data_args.result_path):
        df = pd.read_csv(data_args.result_path)
        if list(df.columns) != columns:
            raise SystemExit(f'{data_args.result_path} has columns {list(df.columns)}, expected {columns}; '
                             f'use a new run_tag instead of appending to a different kind of run')
        inferenced_id = df["AccNum"].tolist()
    else:
        # 创建一个空的DataFrame
        df = pd.DataFrame(columns=columns)
        df.to_csv(data_args.result_path, index=False)
        inferenced_id = []
    if data_args.size_placeholder and not data_args.lesion_pred_csv and not v2:
        raise SystemExit('size_placeholder needs lesion_pred_csv: the [SIZE] slots are filled from it')

    print("Setup Data")
    if model_args.b2:
        if model_args.lesion_arch != 'vitq' or not data_args.nodule_metadata:
            raise ValueError('B2 needs vitq and nodule metadata')
        if data_args.type_fill_csv:
            raise ValueError('B2 must generate type without external predictions')
    Test_dataset = RadGenomeDataset_Test(
        text_tokenizer=model_args.tokenizer_path,
        data_folder=data_args.data_folder,
        mask_folder=data_args.mask_folder,
        csv_file=data_args.report_file,
        cache_dir=data_args.monai_cache_dir,
        inferenced_id = inferenced_id,
        nodule_metadata=data_args.nodule_metadata or None,
        lesion_tiers=data_args.lesion_tiers,
        lesion_pred_csv=data_args.lesion_pred_csv or None,
        lesion_order=data_args.lesion_order,
        lesion_size_unit=data_args.lesion_size_unit,
        lesion_type=data_args.lesion_type,
        lesion_type_min_conf=data_args.lesion_type_min_conf,
        lesion_tokens_per_nodule=tokens_per_lesion(model_args.lesion_arch),
        direct_type=model_args.b2,
        type_fill_csv=data_args.type_fill_csv,
    )

    Test_dataloader = DataLoader(
        Test_dataset,
        batch_size=1,
        num_workers=4,
        prefetch_factor=2,
        pin_memory=True,
        sampler=None,
        shuffle=False,
        collate_fn=DataCollator(),
        drop_last=False,
    )

    print("Setup Model")

    model = Reg2RG(
        text_tokenizer_path=model_args.tokenizer_path,
        lang_model_path=model_args.lang_encoder_path,
        pretrained_visual_encoder=model_args.pretrained_visual_encoder,
        pretrained_adapter=model_args.pretrained_adapter,
        b2=model_args.b2,
        lesion_arch=model_args.lesion_arch,
    )

    ckpt = torch.load(model_args.ckpt_path, map_location='cpu')
    model.load_state_dict(ckpt, strict=True)
    print("load ckpt")
    model = model.cuda()
    print("model to cuda")

    model.eval()
    if model_args.probe_lesions:
        from lesion_probe import run_probe
        return run_probe(model, Test_dataloader, Test_dataset, data_args.result_path)

    for sample in tqdm.tqdm(Test_dataloader):
        acc_num = sample["acc_num"][0]
        question = sample["question"][0]
        lang_x = sample["lang_x"].cuda()
        # 循环遍历每个区域，移动到GPU上
        vision_x = {area: _.cuda() for area, _ in sample["vision_x"].items()}
        mask_x = {area: _.cuda() for area, _ in sample["mask_x"].items()}
        region2area = sample["region2area"]
        lesion_x = sample["lesion_x"].cuda()
        lesion_slots = sample["lesion_slots"].cuda()
        gt_combined_report = sample["gt_combined_report"][0]

        pred_combined_reports = model.generate(lang_x, vision_x, mask_x, region2area, lesion_x, lesion_slots)
        pred_combined_report = pred_combined_reports[0]

        print('AccNum: ', acc_num)
        print('GT_report: ', gt_combined_report)
        print('Pred_report: ', pred_combined_report)
        
        # 将数据添加到DataFrame中并保存到CSV文件
        row = [acc_num, question, gt_combined_report, pred_combined_report]
        if v3:
            filled, st = fill_report_v3(pred_combined_report, sample["sizes_by_slot"][0],
                                        sample["types_by_slot"][0] if Test_dataset.type_preds else None,
                                        data_args.type_fill_min_conf)
            print('Pred_filled: ', filled, f'({st})')
            row = [acc_num, question, sample["gt_filled_report"][0], filled, gt_combined_report,
                   pred_combined_report, st['size_slots'], st['size_unfilled'], json.dumps(sample["masked_regions"][0]),
                   st['type_slots'], st['type_filled']]
        elif v2:
            sizes = sample["sizes_by_slot"][0]
            filled, n_slots, n_unfilled = fill_report_v2(pred_combined_report, sizes)
            print('Pred_filled: ', filled, f'({n_slots} size slots, {n_unfilled} unfilled)')
            row = [acc_num, question, sample["gt_filled_report"][0], filled, gt_combined_report,
                   pred_combined_report, n_slots, n_unfilled, json.dumps(sample["masked_regions"][0])]
        elif data_args.size_placeholder:
            r2a = region2area[0] if isinstance(region2area, (list, tuple)) else region2area
            preds_by_area = {area: [mm for _, mm, _ in Test_dataset.nodule_index.get((acc_num, area), [])]
                             for area in r2a.values()}
            filled, n_slots, n_unfilled = fill_report(pred_combined_report, r2a, preds_by_area)
            print('Pred_filled: ', filled, f'({n_slots} size slots, {n_unfilled} unfilled)')
            row = [acc_num, question, gt_combined_report, filled, pred_combined_report, n_slots, n_unfilled]
        new_data = pd.DataFrame([row], columns=columns)
        new_data.to_csv(data_args.result_path, mode='a', header=False, index=False)


if __name__ == "__main__":
    main()

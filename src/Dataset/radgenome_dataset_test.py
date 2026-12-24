import os
import glob
import json
import torch
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import monai.transforms as transforms
from monai.data import PersistentDataset
import nibabel as nib
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer
from functools import partial
import torch.nn.functional as F
import tqdm
import random
import pickle

from regions import REGIONS, MAX_LESION_PER_REGION, lesion_token_names
from lesion_utils import load_nodule_index, load_nodule_boxes, crop_lesion, normalize_lesion, lesion_token_text
from size_placeholder import fill_report_v2, fill_report_v3
from Dataset.report_v2 import is_v2_csv, load_v2_reports, lobe_nodules, build_v2_text

class RadGenomeDataset_Test(PersistentDataset):
    # See the note in radgenome_dataset_train.py: nodule_metadata=None means
    # lesion tokens are off, and inference must be run with the same setting the
    # checkpoint was trained under.
    def __init__(self, text_tokenizer, data_folder, mask_folder, csv_file, cache_dir, inferenced_id, max_region_size=5, max_img_size = 1, image_num = 32, region_num=33, max_seq=2048, resize_dim=500, voc_size=32000, force_num_frames=True, nodule_metadata=None, lesion_pred_csv=None, lesion_order='truth', lesion_size_unit='mm', lesion_type=False, lesion_type_min_conf=0.0, lesion_tokens_per_nodule=1, lesion_tiers='',
                 type_fill_csv='', direct_type=False):
        self.inferenced_id = inferenced_id
        # text_tokenizer
        self.text_tokenizer = AutoTokenizer.from_pretrained(
                text_tokenizer,
        )
        
        # NOTE: "additoinal_special_tokens" is a type of special token used in tokenizer
        special_token = {
            "additional_special_tokens": ["<image>", "</image>", "<region>", "</region>"]}
        # NOTE: 'max_img_size' is the max number of images in a single input,
        # 'image_num' is the max number of image tokens in a single image
        self.image_padding_tokens = []
        for i in range(max_img_size):
            image_padding_token = ""
            for j in range(image_num):
                image_token = "<image"+str(i*image_num+j)+">"
                image_padding_token = image_padding_token + image_token
                special_token["additional_special_tokens"].append(
                    "<image"+str(i*image_num+j)+">")
            self.image_padding_tokens.append(image_padding_token)
        
        self.region_padding_tokens = []
        for i in range(max_region_size):
            region_padding_tokens = ""
            for j in range(region_num):
                region_token = "<region"+str(i*region_num+j)+">"
                region_padding_tokens = region_padding_tokens + region_token
                special_token["additional_special_tokens"].append(
                    "<region"+str(i*region_num+j)+">")
            self.region_padding_tokens.append(region_padding_tokens)

        # docs/LESION_TOKENS.md §1: must be appended after every <region*> entry,
        # and this list must match Reg2RG.py and radgenome_dataset_train.py exactly
        # (rule 1 there) -- a mismatch doesn't raise, it just selects the wrong
        # embedding row.
        self.n_tok = lesion_tokens_per_nodule          # == regions.tokens_per_lesion(lesion_arch)
        special_token["additional_special_tokens"].extend(
            lesion_token_names(max_region_size, self.n_tok))

        self.text_tokenizer.add_special_tokens(
            special_token
        )
        # treat the token with ID 0 as the pad token
        self.text_tokenizer.pad_token_id = 0
        # treat the token with ID 1 as the bos token
        self.text_tokenizer.bos_token_id = 1
        # treat the token with ID 2 as the eos token
        self.text_tokenizer.eos_token_id = 2

        self.max_region_size = max_region_size
        # GT v2 / split C: see radgenome_dataset_train.py and Dataset/report_v2.py
        self.direct_type = direct_type
        self.v2 = is_v2_csv(csv_file)
        if direct_type:
            from Dataset.report_v2 import is_v3_csv
            if not is_v3_csv(csv_file):
                raise ValueError('B4 expects V3 reports')
        self.v3 = False
        self.type_preds = {}
        self.nodule_boxes = None
        if self.v2:
            if lesion_pred_csv or lesion_type:
                raise ValueError('v2 report CSV: lesion_pred_csv / lesion_type are v1 options')
            self.reports_v2 = load_v2_reports(csv_file)
            self.nodule_boxes = load_nodule_boxes(nodule_metadata, lesion_tiers) if nodule_metadata else None
            nodule_metadata = None
            if direct_type and not self.nodule_boxes:
                raise ValueError('No B4 nodule boxes')
            self.v3 = any('impression' in r for r in self.reports_v2.values())
            # v3: per-nodule type predictions (evaluation/predict_types_v2.py) fill [TYPE#..]
            self.type_preds = {}
            if type_fill_csv:
                tp = pd.read_csv(type_fill_csv)
                self.type_preds = {(str(r.Volumename), int(r.nodule_id)): (str(r.pred_type), float(r.pred_conf))
                                   for r in tp.itertuples()}
            print(f'[dataset] v2 reports: {csv_file}' + (' (v3: Impression + [TYPE#k])' if self.v3 else '')
                  + '; lesion tokens ' + (f'ON ({self.n_tok} token(s) per nodule)' if self.nodule_boxes else 'OFF')
                  + (f'; type predictions for {len(self.type_preds)} nodules' if self.type_preds else ''))
        self.nodule_index = (
            load_nodule_index(nodule_metadata, MAX_LESION_PER_REGION,
                              pred_csv=lesion_pred_csv, order=lesion_order, with_type=lesion_type,
                              type_min_conf=lesion_type_min_conf)
            if nodule_metadata else None)
        if self.nodule_index is not None:
            print(f'[dataset] lesion tokens ON: {len(self.nodule_index)} '
                  f'(volume, region) pairs from {nodule_metadata}; '
                  f'order={lesion_order}, predicted sizes in prompt={bool(lesion_pred_csv)}'
                  + (f' ({lesion_size_unit})' if lesion_pred_csv else '')
                  + (', predicted types in prompt' if lesion_type else '')
                  + (f' (conf >= {lesion_type_min_conf})' if lesion_type and lesion_type_min_conf > 0 else ''))
        if lesion_size_unit not in ('mm', 'cm'):
            raise ValueError(f"lesion_size_unit must be 'mm' or 'cm', got {lesion_size_unit!r}")
        self.lesion_size_unit = lesion_size_unit
        self.voc_size = voc_size
        self.max_seq = max_seq
        self.data_folder = data_folder
        self.mask_folder = mask_folder

        self.accession_to_sentences = self.load_accession_sentences(csv_file)
        self.paths=[]
        self.samples = self.prepare_samples()
        self.target_size = (256, 256, 64) #NOTE: the target input size of the image
        def threshold(x):
            # threshold at 1
            return x > -1000
        self.region_transform = transforms.Compose([
            # transforms.ResizeWithPadOrCrop(spatial_size=self.target_size),
            transforms.CropForeground(select_fn=threshold),
            transforms.Resize(spatial_size=self.target_size),
            transforms.ToTensor()
        ])
        self.image_transform = transforms.Compose([
            # transforms.ResizeWithPadOrCrop(spatial_size=self.target_size),
            transforms.CropForegroundd(keys=['img', 'seg'], source_key='img', select_fn=threshold),
            transforms.Resized(keys=['img', 'seg'], spatial_size=self.target_size),
            transforms.ToTensord(keys=['img', 'seg'])
        ])
        self.mask_img_to_tensor = partial(self.mask_nii_img_to_tensor, region_transform = self.region_transform, image_transform=self.image_transform)
        super().__init__(data=self.samples, transform=None, cache_dir=cache_dir)

    def load_accession_sentences(self, xlsx_file):
        df = pd.read_csv(xlsx_file)
        df_grouped = df.groupby('Volumename')

        accession_to_sentences = {}
        for accession, group in df_grouped:
            sentences = {}
            for i, row in group.iterrows():
                if pd.isna(row['Anatomy']):
                    anatomy_key = 'whole'
                else:
                    anatomy_key = row['Anatomy']
                sentences[anatomy_key] = row['Sentence']
            accession_to_sentences[accession] = sentences
        return accession_to_sentences

    def prepare_samples(self):
        samples = []
        patient_folders = glob.glob(os.path.join(self.data_folder, '*'))
        
        for patient_folder in tqdm.tqdm(patient_folders):
            accession_folders = glob.glob(os.path.join(patient_folder, '*'))

            for accession_folder in accession_folders:
                nii_files = glob.glob(os.path.join(accession_folder, '*.nii.gz'))

                for nii_file in nii_files:
                    accession_number = nii_file.split("/")[-1]

                    if accession_number not in self.accession_to_sentences:
                        continue
                        
                    single_sample = {}
                    volume_name = accession_number.split(".")[0]
                    mask_path = os.path.join(self.mask_folder, 'seg_'+volume_name)
                    single_sample['accnum'] = accession_number
                    # add nii_file to single_sample
                    single_sample['image'] = nii_file

                    for region in REGIONS:
                        mask_file = os.path.join(mask_path, region + '.nii.gz')
                        # NOTE: if the mask file does not exist, skip this sample
                        if not os.path.exists(mask_file):
                            continue
                        
                        # NOTE: if the region is not in the report, set the region report to ''
                        if region in self.accession_to_sentences[accession_number]:
                            region_report = self.accession_to_sentences[accession_number][region]
                        else:
                            region_report = ''
                        
                        single_sample[region] = [mask_file, region_report]

                    samples.append(single_sample)
                    self.paths.append(nii_file)
                    if single_sample['accnum'] in self.inferenced_id:
                        print('Remove: ', single_sample['accnum'])
                        samples.pop()
        
        print('Number of samples: ', len(samples))

        return samples

    def __len__(self):
        return len(self.samples)

    def mask_nii_img_to_tensor(self, img_path, mask_paths, region_transform, image_transform):
        img_data = nib.load(img_path, mmap=True)
        img_data = np.asarray(img_data.dataobj)
        img_data = torch.from_numpy(img_data).float()

        mask_img_tensors = {}
        flag = False
        masks = []
        mask_keys = []
        for key, mask_path in mask_paths.items():
            mask_data = nib.load(mask_path, mmap=True)
            mask_data = np.asarray(mask_data.dataobj)
            mask_data = torch.from_numpy(mask_data).float()
            masks.append(mask_data)
            mask_keys.append(key)

            # NOTE: check whether the mask is empty
            if torch.sum(mask_data) == 0:
                continue

            mask_img = img_data * mask_data

            mask_img[mask_data == 0] = -1024
            mask_img = mask_img.unsqueeze(0)

            tensor = region_transform(mask_img)

            hu_min, hu_max = -1000, 200 #NOTE: can directly clip to this range, do not need clip to [-1000, 1000] first
            tensor = torch.clamp(tensor, hu_min, hu_max)

            tensor = (((tensor+400 ) / 600)).float()
            
            # repeat the tensor to have 3 channels
            tensor = tensor.repeat(3, 1, 1, 1)

            tensor = tensor.unsqueeze(0) # shape: (1, 3, 256, 256, 64)

            mask_img_tensors[key] = tensor
            flag = True
        if not flag:
            print('No mask: ', img_path)
            import sys
            sys.exit()

        # Lesion crops -- see radgenome_dataset_train.py. img_data is a tensor
        # here, so hand crop_lesion the underlying array.
        lesion_crops = {}
        if self.v2 and self.nodule_boxes:
            volume_name = os.path.basename(img_path)
            img_data_np = img_data.numpy()
            for region in mask_paths:
                ids = lobe_nodules(self.reports_v2, volume_name, region, self.nodule_boxes)
                if ids:
                    lesion_crops[region] = [
                        (normalize_lesion(crop_lesion(img_data_np, self.nodule_boxes[(volume_name, n)][0])), n, None)
                        for n in ids]
        elif self.nodule_index is not None:
            volume_name = os.path.basename(img_path)
            img_data_np = img_data.numpy()
            for region in mask_paths:
                boxes = self.nodule_index.get((volume_name, region))
                if boxes:
                    lesion_crops[region] = [
                        (normalize_lesion(crop_lesion(img_data_np, b)), mm, ty) for b, mm, ty in boxes]

        # process img_data
        img_data = img_data.unsqueeze(0)
        masks_data = torch.stack(masks, dim=0)
        tensors = image_transform({'img': img_data, 'seg': masks_data})

        img_tensor = tensors['img']
        img_tensor = torch.clamp(img_tensor, hu_min, hu_max)
        img_tensor = (((img_tensor+400 ) / 600)).float()
        # repeat the tensor to have 3 channels
        img_tensor = img_tensor.repeat(3, 1, 1, 1)
        img_tensor = img_tensor.unsqueeze(0) # shape: (1, 3, 256, 256, 64)
        mask_img_tensors['image'] = img_tensor

        masks_tensor = tensors['seg']
        mask_tensors = {}
        for i, key in enumerate(mask_keys):
            mask_tensors[key] = masks_tensor[i].unsqueeze(0)

        return mask_img_tensors, mask_tensors, lesion_crops

    def text_add_image_tokens(self, text):

        text = '<image>' + self.image_padding_tokens[0] + '</image>' + '. ' + text
        text = "The global information is provided as the context: " + text

        return text

    def text_add_region_tokens(self, text, num_regions, lesion_tokens_per_slot=None):
        lesion_tokens_per_slot = lesion_tokens_per_slot or {}
        region_text = ""
        for i in range(num_regions):
            region_text = region_text + "The region " + str(i) + " is " + '<region>' + self.region_padding_tokens[i] + '</region>'
            lesion_tokens = lesion_tokens_per_slot.get(i, [])
            if lesion_tokens:
                # no sizes -> joined with "", byte-identical to the B2/B3a prompt
                sep = ", " if any("(" in t for t in lesion_tokens) else ""
                region_text = region_text + " with lesions " + sep.join(lesion_tokens)
            region_text = region_text + '. '
        text = region_text + text

        return text

    def __getitem__(self, index):
        img_file = self.data[index]['image']

        region_reports = {}
        mask_files = {}
        for key in self.data[index]:
            if key == 'image' or key == 'accnum':
                continue
            mask_file, region_report = self.data[index][key]
            region_reports[key] = region_report
            mask_files[key] = mask_file

        mask_img_tensors, mask_tensors, lesion_crops = self.mask_img_to_tensor(img_file, mask_files)

        #NOTE: remove useless regions from region_reports according to mask_img_tensors, only used to compute region prediction accuracy
        for key in list(region_reports.keys()):
            if key not in mask_img_tensors:
                print('Remove region: ', key + ' from ' + img_file)
                region_reports.pop(key)

        region2area = {}
        shuffled_areas = list(region_reports.keys())
        # random.shuffle(shuffled_areas)

        for i in range(len(shuffled_areas)):
            region2area[i] = shuffled_areas[i]

        # Lesion tokens: slot indexing must follow region2area's slot i
        # (docs/LESION_TOKENS.md §3), same as the train dataset -- getting this
        # wrong attaches a lobe's lesions to a different lobe's region token and
        # nothing errors.
        lesion_crop_list = []
        lesion_slot_list = []
        lesion_tokens_per_slot = {}
        for i in range(len(region2area)):
            crops = lesion_crops.get(region2area[i], [])
            if crops:
                toks = []
                for k, (crop, pred_mm, pred_type) in enumerate(crops):
                    slot = i * MAX_LESION_PER_REGION + k
                    lesion_crop_list.append(crop)
                    lesion_slot_list.append(slot)
                    toks.append(slot if self.v2 else lesion_token_text(slot, pred_mm, self.lesion_size_unit, pred_type))
                lesion_tokens_per_slot[i] = toks

        if lesion_crop_list:
            lesion_x = torch.stack(
                [torch.from_numpy(c).unsqueeze(0) for c in lesion_crop_list], dim=0)
        else:
            lesion_x = torch.zeros((0, 1, 64, 64, 32), dtype=torch.float32)
        lesion_slots = torch.tensor(lesion_slot_list, dtype=torch.long)

        instruction = "Given the provided global and regional information from this CT scan, please generate a comprehensive medical report for each region. First, identify the anatomical area corresponding to each region, then provide detailed information about these anatomical structures and any abnormalities that are essential. You can refer to the global information as the context and take it as a supplement when generating each region report."

        if self.v2:
            return self._finish_v2(index, img_file, instruction, region2area, lesion_tokens_per_slot, lesion_crops,
                                   mask_img_tensors, mask_tensors, lesion_x, lesion_slots)

        # prompt = self.text_add_image_tokens(instruction)
        prompt = self.text_add_region_tokens(instruction, num_regions=len(region2area), lesion_tokens_per_slot=lesion_tokens_per_slot)

        prompt = self.text_add_image_tokens(prompt)

        combined_report = ""
        for i in range(len(region2area)):
            area = region2area[i]
            region_report = region_reports[area]
            combined_report = combined_report + "The region " + str(i) + " is " + area + ": " + region_report + " "

        # make text input
        text_tensor = self.text_tokenizer(
            prompt, max_length=self.max_seq, truncation=True, return_tensors="pt"
        )
        text_input = text_tensor["input_ids"][0]

        return {'acc_num': self.data[index]['accnum'],
                'lang_x': text_input,
                'vision_x': mask_img_tensors,
                'mask_x': mask_tensors,
                'region2area': region2area,
                'lesion_x': lesion_x,
                'lesion_slots': lesion_slots,
                'question': prompt,
                'gt_combined_report': combined_report
                }

    def _finish_v2(self, index, img_file, instruction, region2area, slots_per_region, lesion_crops,
                   mask_img_tensors, mask_tensors, lesion_x, lesion_slots):
        """v2 sample: the prompt as in training (no shuffle here), the placeholder GT, the GT filled
        from the masks, and what inference needs to fill the prediction the same way."""
        volume = os.path.basename(img_file)
        prompt, combined_report, _, sizes, gt_report = build_v2_text(self, volume, instruction, region2area,
                                                                     slots_per_region, lesion_crops)
        if self.v3:
            gt_filled = fill_report_v3(gt_report, sizes)[0]
        else:
            gt_filled = fill_report_v2(combined_report, sizes)[0] if sizes else combined_report
        rep = self.reports_v2.get(volume, {})
        masked = [region2area[i] for i in range(len(region2area))
                  if rep.get(region2area[i], {}).get('loss_mask', 1) == 0]
        if rep.get('impression', {}).get('loss_mask', 1) == 0:
            masked.append('impression')
        types = {i: [self.type_preds.get((volume, n), ('', 0.0)) for _, n, _ in lesion_crops.get(region2area[i], [])]
                 for i in range(len(region2area))}
        text_input = self.text_tokenizer(prompt, max_length=self.max_seq, truncation=True,
                                         return_tensors="pt")["input_ids"][0]
        return {'acc_num': self.data[index]['accnum'],
                'lang_x': text_input,
                'vision_x': mask_img_tensors,
                'mask_x': mask_tensors,
                'region2area': region2area,
                'lesion_x': lesion_x,
                'lesion_slots': lesion_slots,
                'question': prompt,
                'gt_combined_report': combined_report,
                'gt_filled_report': gt_filled,
                'sizes_by_slot': sizes,
                'types_by_slot': types,
                'masked_regions': masked,
                'gt_raw_report_v3': gt_report,
                'probe_volume': volume,
                }

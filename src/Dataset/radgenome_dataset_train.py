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

CONDITIONS = [
    'Medical material',
    'Arterial wall calcification',
    'Cardiomegaly',
    'Pericardial effusion',
    'Coronary artery wall calcification',
    'Hiatal hernia',
    'Lymphadenopathy',
    'Emphysema',
    'Atelectasis',
    'Lung nodule',
    'Lung opacity',
    'Pulmonary fibrotic sequela',
    'Pleural effusion',
    'Mosaic attenuation pattern',
    'Peribronchial thickening',
    'Consolidation',
    'Bronchiectasis',
    'Interlobular septal thickening',
]

from regions import REGIONS, MAX_LESION_PER_REGION, lesion_token_names
from lesion_utils import load_nodule_index, load_nodule_boxes, crop_lesion, normalize_lesion, lesion_token_text
from size_placeholder import mask_sizes
from Dataset.report_v2 import is_v2_csv, load_v2_reports, lobe_nodules, build_v2_text, token_mask_for_spans

class RadGenomeDataset_Train(PersistentDataset):
    # NOTE: nodule_metadata defaults to None, i.e. lesion tokens OFF. The B0
    # baseline and the B2 lesion arm differ only by this argument, so the two are
    # runnable from one checkout -- and, more importantly, a seed sweep started
    # before the lesion work landed keeps producing baseline runs instead of
    # silently switching arms partway through.
    def __init__(self, text_tokenizer, data_folder, mask_folder, csv_file, cache_dir, max_region_size=5, max_img_size = 1, image_num = 32, region_num=33, max_seq=2048, resize_dim=500, voc_size=32000, force_num_frames=True, nodule_metadata=None, lesion_pred_csv=None, lesion_order='truth', lesion_size_unit='mm', size_placeholder=False, lesion_type=False, lesion_type_min_conf=0.0, lesion_tokens_per_nodule=1, lesion_tiers='', direct_type=False, weight_types=False, balanced=False, audit_only=False):
        # text_tokenizer
        self.text_tokenizer = AutoTokenizer.from_pretrained(
                text_tokenizer,
        )
        
        # NOTE: "additoinal_special_tokens" is a type of special token used in tokenizer
        special_token = {
            "additional_special_tokens": ["<image>", "</image>", "<region>", "</region>"]}
        # 'max_img_size' is the max number of images in a single input,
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
        # and this list must match Reg2RG.py and radgenome_dataset_test.py exactly
        # (rule 1 there) -- a mismatch doesn't raise, it just selects the wrong
        # embedding row.
        # lesion_tokens_per_nodule must be regions.tokens_per_lesion(lesion_arch) -- the
        # model sizes its lesion-embedding grid from the encoder it builds.
        self.n_tok = lesion_tokens_per_nodule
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
        # GT v2 / split C (Dataset/report_v2.py): detected from the CSV's columns. Lesions
        # come from the CSV's per-lobe nodule_ids (mask-size order), boxes by id from
        # nodule_metadata_v2.csv; the B3c-B3g prompt extras do not apply.
        self.direct_type = direct_type
        self.weight_types = weight_types
        self.balanced = balanced
        self.audit_only = audit_only
        self.v2 = is_v2_csv(csv_file)
        if direct_type:
            from Dataset.report_v2 import is_v3_csv
            if not is_v3_csv(csv_file):
                raise ValueError('B4 expects V3 reports')
        self.nodule_boxes = None
        if self.v2:
            if lesion_pred_csv or lesion_type or size_placeholder:
                raise ValueError('v2 report CSV: lesion_pred_csv / lesion_type / size_placeholder are v1 options '
                                 '(sizes are already [SIZE#k] placeholders, filled from the masks)')
            self.reports_v2 = load_v2_reports(csv_file)
            self.nodule_boxes = load_nodule_boxes(nodule_metadata, lesion_tiers) if nodule_metadata else None
            nodule_metadata = None
            if direct_type and not self.nodule_boxes:
                raise ValueError('No B4 nodule boxes')
            print(f'[dataset] v2 reports: {csv_file}; lesion tokens '
                  + (f'ON ({len(self.nodule_boxes)} nodule boxes, {self.n_tok} token(s) per nodule)'
                     if self.nodule_boxes else 'OFF ([SIZE#k] -> [SIZE])'))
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
        # B3e: report targets carry '[SIZE]' instead of numbers (src/size_placeholder.py)
        self.size_placeholder = size_placeholder
        if size_placeholder:
            print('[dataset] size placeholders ON: sizes in report targets -> [SIZE]')
        self.voc_size = voc_size
        self.max_seq = max_seq
        self.data_folder = data_folder
        self.mask_folder = mask_folder

        self.csv_file = csv_file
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
            # 将后缀为.nii.gz替换为.npz
            # accession = accession.replace('.nii.gz', '.npz')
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
        
        # 获取当前文件的绝对路径
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        # NOTE: cache name is derived from the report CSV so that train/val/test
        # (and different datasets) never silently reuse each other's sample list.
        csv_tag = os.path.splitext(os.path.basename(self.csv_file))[0]
        cache_file = os.path.join(current_file_dir, f'samples_{csv_tag}.pkl')

        if os.path.exists(cache_file):
            samples = pickle.load(open(cache_file, 'rb'))
        else:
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
                        # add nii_file to single_sample
                        single_sample['image'] = nii_file

                        flag = False
                        for region in REGIONS:
                            # NOTE: only use the samples with the corresponding region report
                            if region in self.accession_to_sentences[accession_number]:
                                mask_file = os.path.join(mask_path, region + '.nii.gz')
                                region_report = self.accession_to_sentences[accession_number][region]
                                single_sample[region] = [mask_file, region_report]
                                flag = True
                        if not flag: # NOTE: if there is no corresponding region report, skip this sample
                            continue

                        samples.append(single_sample)
                        self.paths.append(nii_file)

            # save the samples to a file
            if not self.audit_only:
                with open(cache_file, 'wb') as f:
                    pickle.dump(samples, f)

        print('Number of samples: ', len(samples))

        return samples

    def __len__(self):
        return len(self.samples)

    def mask_nii_img_to_tensor(self, img_path, mask_paths, region_transform, image_transform):
        img_data = nib.load(img_path).get_fdata()

        mask_img_tensors = {}
        flag = False
        masks = []
        mask_keys = []
        for key, mask_path in mask_paths.items():
            
            mask_data = nib.load(mask_path).get_fdata()
            masks.append(mask_data)
            mask_keys.append(key)

            # NOTE: check whether the mask is empty
            if np.sum(mask_data) == 0:
                continue

            mask_img = img_data * mask_data

            mask_img[mask_data == 0] = -1024
            mask_img = mask_img[np.newaxis, ...]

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

        # Lesion crops, cut from img_data *before* CropForeground/Resize -- the
        # boxes in nodule_metadata.csv are in exactly that cropped-export frame,
        # and the whole point is to keep native (0.8, 0.8, 1.0) mm resolution
        # rather than the lobe pathway's downsampled view.
        lesion_crops = {}
        if self.v2 and self.nodule_boxes:
            # v2: the lobe's own nodule list; the second field carries the nodule id
            volume_name = os.path.basename(img_path)
            for region in mask_paths:
                ids = lobe_nodules(self.reports_v2, volume_name, region, self.nodule_boxes)
                if ids:
                    lesion_crops[region] = [
                        (normalize_lesion(crop_lesion(img_data, self.nodule_boxes[(volume_name, n)][0])), n, None)
                        for n in ids]
        elif self.nodule_index is not None:
            # nodule_metadata.csv keys on Volumename, which includes the suffix
            volume_name = os.path.basename(img_path)
            for region in mask_paths:
                boxes = self.nodule_index.get((volume_name, region))
                if boxes:
                    lesion_crops[region] = [
                        (normalize_lesion(crop_lesion(img_data, b)), mm, ty) for b, mm, ty in boxes]

        # process img_data
        img_data = img_data[np.newaxis, ...]
        masks_data = np.stack(masks, axis=0)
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

    instruction = "Given the provided global and regional information from this CT scan, please generate a comprehensive medical report for each region. First, identify the anatomical area corresponding to each region, then provide detailed information about these anatomical structures and any abnormalities that are essential. You can refer to the global information as the context and take it as a supplement when generating each region report."

    def __getitem__(self, index):
        img_file = self.data[index]['image']

        region_reports = {}
        mask_files = {}
        for key in self.data[index]:
            if key == 'image':
                continue
            mask_file, region_report = self.data[index][key]
            region_reports[key] = region_report
            mask_files[key] = mask_file

        mask_img_tensors, mask_tensors, lesion_crops = self.mask_img_to_tensor(img_file, mask_files)

        #NOTE: remove useless regions from region_reports according to mask_img_tensors
        for key in list(region_reports.keys()):
            if key not in mask_img_tensors:
                region_reports.pop(key)

        region2area = {}
        shuffled_areas = list(region_reports.keys())
        random.shuffle(shuffled_areas)

        for i in range(len(shuffled_areas)):
            region2area[i] = shuffled_areas[i]

        # Lesion tokens: slot indexing must follow region2area's *post-shuffle*
        # slot i (docs/LESION_TOKENS.md §3) -- getting this wrong attaches a
        # lobe's lesions to a different lobe's region token and nothing errors.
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

        instruction = self.instruction

        if self.v2:
            return self._finish_v2(img_file, instruction, region2area, lesion_tokens_per_slot, lesion_crops,
                                   mask_img_tensors, mask_tensors, lesion_x, lesion_slots)

        # prompt = self.text_add_image_tokens(instruction)
        prompt = self.text_add_region_tokens(instruction, num_regions=len(region2area), lesion_tokens_per_slot=lesion_tokens_per_slot)

        prompt = self.text_add_image_tokens(prompt)

        combined_report = ""
        for i in range(len(region2area)):
            area = region2area[i]
            region_report = region_reports[area]
            if self.size_placeholder:
                region_report = mask_sizes(region_report)[0]
            combined_report = combined_report + "The region " + str(i) + " is " + area + ": " + region_report + " "

        # make text input
        self.text_tokenizer.padding_side = "right"
            
        text_tensor = self.text_tokenizer(
            prompt + ' ' + combined_report, max_length=self.max_seq, truncation=True, padding="max_length", return_tensors="pt"
        )
        text_input = text_tensor["input_ids"][0]
        attention_mask = text_tensor["attention_mask"][0]

        text_input[torch.sum(attention_mask)] = self.text_tokenizer.eos_token_id  # set the last token id to be eos id

        # make label
        prompt_tensor = self.text_tokenizer(
            prompt, max_length=self.max_seq, truncation=True, padding="max_length", return_tensors="pt"
        )
        prompt_length = torch.sum(prompt_tensor["attention_mask"][0])

        label = text_input.clone()
        label[label == self.text_tokenizer.pad_token_id] = -100
        # remove the additional special tokens from the label
        label[label >= self.voc_size] = -100
        label[:prompt_length] = -100  # only focus on answer part

        return {'lang_x': text_input,
                'vision_x': mask_img_tensors,
                'mask_x': mask_tensors,
                'region2area': region2area,
                'lesion_x': lesion_x,
                'lesion_slots': lesion_slots,
                'attention_mask': attention_mask,
                'label': label
                }

    # ------------------------------------------------------------------ GT v2
    def _finish_v2(self, img_file, instruction, region2area, slots_per_region, lesion_crops,
                   mask_img_tensors, mask_tensors, lesion_x, lesion_slots):
        volume = os.path.basename(img_file)
        type_spans = [] if self.weight_types else None
        prompt, combined_report, spans, _, _ = build_v2_text(
            self, volume, instruction, region2area, slots_per_region, lesion_crops, type_spans)
        self.text_tokenizer.padding_side = "right"
        full = prompt + ' ' + combined_report
        text_tensor = self.text_tokenizer(full, max_length=self.max_seq, truncation=True, padding="max_length",
                                          return_tensors="pt")
        text_input = text_tensor["input_ids"][0]
        attention_mask = text_tensor["attention_mask"][0]
        n_real = int(torch.sum(attention_mask))
        if n_real < self.max_seq:
            text_input[n_real] = self.text_tokenizer.eos_token_id  # same as v1: eos after the last token

        prompt_length = int(torch.sum(self.text_tokenizer(prompt, max_length=self.max_seq, truncation=True,
                                                          return_tensors="pt")["attention_mask"][0]))
        label = text_input.clone()
        label[label == self.text_tokenizer.pad_token_id] = -100
        label[label >= self.voc_size] = -100
        label[:prompt_length] = -100
        off = len(prompt) + 1
        masked = token_mask_for_spans(self.text_tokenizer, full, [(off + a, off + b) for a, b in spans],
                                      len(label), self.max_seq)
        label[masked] = -100
        extra = {}
        if self.balanced:
            from b4_balance import class_mask
            extra['type_mask'] = class_mask(
                self.text_tokenizer, full, [(off+a, off+b) for a, b in type_spans], label)
        elif type_spans is not None:
            extra['type_mask'] = token_mask_for_spans(
                self.text_tokenizer, full, [(off + a, off + b) for a, b in type_spans],
                len(label), self.max_seq) & label.ne(-100)

        return {**extra, 'lang_x': text_input,
                'vision_x': mask_img_tensors,
                'mask_x': mask_tensors,
                'region2area': region2area,
                'lesion_x': lesion_x,
                'lesion_slots': lesion_slots,
                'attention_mask': attention_mask,
                'label': label
                }

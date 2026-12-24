import transformers
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union, Optional, Dict, Sequence

@dataclass
class ModelArguments:
    lang_encoder_path: Optional[str] = field(
        default="/data/chenzhixuan/checkpoints/Llama-2-7b-chat-hf")
    tokenizer_path: str = field(default="/data/chenzhixuan/checkpoints/Llama-2-7b-chat-hf",
                                metadata={"help": "Path to the tokenizer data."})
    pretrained_visual_encoder: Optional[str] = field(
        default="/jhcnas5/chenzhixuan/MyOpenSource/huggingface/Reg2RG/RadFM_vit3d.pth")
    pretrained_adapter: Optional[str] = field(
        default="/jhcnas5/chenzhixuan/MyOpenSource/huggingface/Reg2RG/RadFM_perceiver_fc.pth")
    ckpt_path: Optional[str] = field(   
        default="/jhcnas5/chenzhixuan/MyOpenSource/huggingface/Reg2RG/pytorch_model.bin")
    # Must match the checkpoint's training arm, or load_state_dict(strict=True) fails.
    b4: bool = False
    probe_lesions: bool = False
    lesion_arch: str = field(default='gap', metadata={'help': 'gap | center | attn | vitq (3 tokens per nodule)'})

@dataclass
class DataArguments:
    data_folder: Optional[str] = field(default='/jhcnas5/chenzhixuan/data/RadGenome-ChestCT/dataset/valid_preprocessed')
    mask_folder: Optional[str] = field(default='/jhcnas5/chenzhixuan/data/RadGenome-ChestCT/dataset/valid_region_mask')
    report_file: Optional[str] = field(default='/jhcnas5/chenzhixuan/data/RadGenome-ChestCT/dataset/radgenome_files/validation_region_report.csv')
    monai_cache_dir: Optional[str] = field(default='/jhcnas5/chenzhixuan/data/RadGenome-ChestCT/cache')
    # Must match what the checkpoint was trained with: a model trained with lesion
    # tokens and evaluated without them (or the reverse) gets a prompt whose
    # <lesion*> ids point at zero embeddings, and nothing raises.
    nodule_metadata: Optional[str] = field(default='')
    # V3.1: lesion slots only for nodules whose match_tier is listed ('A,B,C,X' = the nodules the
    # report describes; see lesion_utils.load_nodule_boxes). Empty = every nodule with a mask (V2 / V3).
    lesion_tiers: Optional[str] = field(default='')
    # GT v2 / split C: point report_file at region_report_v2_<split>.csv (detected from its
    # nodule_ids / loss_mask columns) and nodule_metadata at nodule_metadata_v2.csv.
    # Sizes are [SIZE#k] placeholders filled from the masks; the B3c-B3g options below are v1-only.
    # Must match training too (B3c): same prediction csv, same order.
    lesion_pred_csv: Optional[str] = field(default='')
    lesion_order: str = field(default='truth', metadata={'help': 'truth | pred'})
    # B3d: 'cm' writes '(~0.7cm)' like the reports; 'mm' = B3c.
    lesion_size_unit: str = field(default='mm', metadata={'help': 'mm | cm'})
    # B3e: sizes in the report targets become '[SIZE]' (src/size_placeholder.py);
    # at inference they are filled from lesion_pred_csv. Needs lesion_pred_csv.
    size_placeholder: bool = field(default=False)
    # B3f: also write the encoder's predicted nodule type into the prompt,
    # '<lesionK> (~0.6cm, GGO)'. Needs a lesion_pred_csv with a pred_type column.
    lesion_type: bool = field(default=False)
    # B3g: write the type only when the encoder's confidence reaches this (0 = always, B3f)
    lesion_type_min_conf: float = field(default=0.0)
    # GT v3: per-nodule type predictions (evaluation/predict_types_v2.py) that fill [TYPE#..] in the
    # generated report; a type is written only when its confidence reaches type_fill_min_conf
    type_fill_csv: Optional[str] = field(default='')
    type_fill_min_conf: float = field(default=0.6)
    result_path: Optional[str] = field(default='/home/chenzhixuan/Workspace/Reg2RG/results/radgenome_combined_reports.csv')
from torch import nn
from transformers.models.llama import LlamaForCausalLM
from peft import get_peft_model, LoraConfig, TaskType
from .my_embedding_layer import MyEmbedding
from regions import lesion_token_names, tokens_per_lesion
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
import tqdm.auto as tqdm
import torch.nn as nn
import torch
from torch.utils.checkpoint import checkpoint
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np    
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer

class Reg2RG(nn.Module):
    def __init__(self, text_tokenizer_path, lang_model_path, pretrained_visual_encoder, pretrained_adapter, max_region_size=10, max_img_size = 1, image_num = 32,
                 lesion_arch='gap', lesion_encoder_ckpt=None, freeze_lesion_encoder=False, b4=False, type_loss_weight=1.0):
        super(Reg2RG, self).__init__()
        self.type_loss_weight = type_loss_weight
        if b4:
            from regions import REGIONS
            max_region_size = len(REGIONS)
        # tokenizer
        self.image_padding_tokens = []
        self.text_tokenizer = LlamaTokenizer.from_pretrained(
            text_tokenizer_path,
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
            for j in range(image_num+1):
                region_token = "<region"+str(i*image_num+j)+">"
                region_padding_tokens = region_padding_tokens + region_token
                special_token["additional_special_tokens"].append(
                    "<region"+str(i*image_num+j)+">")
            self.region_padding_tokens.append(region_padding_tokens)

        # docs/LESION_TOKENS.md §1: must be appended after every <region*> entry,
        # and this list must match the two Dataset classes' exactly (rule 1 there).
        special_token["additional_special_tokens"].extend(
            lesion_token_names(max_region_size, tokens_per_lesion(lesion_arch)))

        self.text_tokenizer.add_special_tokens(
            special_token
        )
        # treat the token with ID 0 as the pad token
        self.text_tokenizer.pad_token_id = 0
        # treat the token with ID 1 as the bos token
        self.text_tokenizer.bos_token_id = 1
        # treat the token with ID 2 as the eos token
        self.text_tokenizer.eos_token_id = 2

        self.lang_model = LlamaForCausalLM.from_pretrained(
            lang_model_path,
        )
        # NOTE: upstream hardcoded .half() and let DeepSpeed reconcile precision
        # (ds_configs/stage2.json sets "bf16": {"enabled": "auto"}). Running
        # without DeepSpeed, fp16 weights under HF Trainer's bf16 autocast give
        # NaN losses from the first step. Match the model dtype to the autocast
        # mode instead: bf16 on Ampere+, fp16 as a fallback.
        self.model_dtype = torch.bfloat16 if (
            torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        ) else torch.float16
        self.lang_model = self.lang_model.to(self.model_dtype)
        # # load partial weights from llava-med
        # lang_ckpt = torch.load(
        #     '/jhcnas1/chenzhixuan/checkpoints/LLM4CTRG/llava_partial_weights.pth', map_location='cpu')
        # self.lang_model.load_state_dict(lang_ckpt, strict=False)
        # print('load partial weights from llava-med')

        # use lora to wrap the model
        peft_config = LoraConfig(
            task_type="CAUSAL_LM", inference_mode=False, r=8, lora_alpha=32, lora_dropout=0.1
        )
        self.lang_model = get_peft_model(self.lang_model, peft_config)
        self.lang_model.print_trainable_parameters()

        self.lang_model.gradient_checkpointing_enable()
        self.lang_model.enable_input_require_grads()
        # self.lang_model.requires_grad_(False)
        # # frozen the lang model
        # for param in self.lang_model.parameters():
        #     param.requires_grad = False

        self.embedding_layer = MyEmbedding(pretrained_visual_encoder, pretrained_adapter,
                                           lesion_arch=lesion_arch,
                                           lesion_encoder_ckpt=lesion_encoder_ckpt,
                                           freeze_lesion_encoder=freeze_lesion_encoder, b4=b4)
        # The vision encoder loads in fp32; cast before tying the word embedding so
        # the whole input-embedding path is one dtype (the tie shares a Parameter
        # object, so casting after would silently re-cast the LLM's embedding too).
        self.embedding_layer = self.embedding_layer.to(self.model_dtype)
        self.embedding_layer.weight = self.lang_model.get_input_embeddings().weight
        self.loss_function = nn.CrossEntropyLoss()

        self.hidden_dim = 4096
        self.voc_size = 32000

    def forward(self, lang_x, vision_x, mask_x, region2area, attention_mask, labels, lesion_x=None, lesion_slots=None, type_mask=None):
        if labels.shape == lang_x.shape:
            # lang_x = lang_x.to(vision_x.dtype)
            # lang_x = lang_x + torch.zeros(1, dtype=lang_x.dtype, device=lang_x.device, requires_grad=True)
            # vision_x = vision_x + torch.zeros(1, dtype=vision_x.dtype, device=vision_x.device, requires_grad=True)
            # input_embedding = checkpoint(self.embedding_layer, lang_x, vision_x)

            input_embedding = self.embedding_layer(vision_x, mask_x, lang_x, region2area, lesion_x, lesion_slots)
            
            weighted = isinstance(self.type_loss_weight, tuple) or self.type_loss_weight > 1
            output = self.lang_model(
                inputs_embeds=input_embedding, attention_mask=attention_mask,
                labels=None if weighted else labels)
            if weighted:
                from .type_loss import weighted_causal_loss
                loss = weighted_causal_loss(output['logits'], labels, type_mask, self.type_loss_weight)
            else:
                loss = output['loss']

            logits = output['logits'][..., :-1, :].contiguous().detach()
            total = len(labels)
            predictions = torch.argmax(logits, dim=-1)
            labels = labels[..., 1:].contiguous()
            Acc = torch.sum(torch.all(torch.logical_or(
                predictions == labels, labels == -100), dim=-1))
            Accuracy = Acc / total

            # only rank 0 print
            # NOTE: guard the rank check so the model also runs outside torchrun.
            # Single-GPU training is launched with plain `python` to avoid the DDP
            # wrapper, which is incompatible with reentrant gradient checkpointing.
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print('lm_oss:', loss.item())

            return dict(
                logits=Accuracy,
                loss=loss,
            )

    def generate(self, lang_x, vision_x, mask_x, region2area, lesion_x=None, lesion_slots=None):
        with torch.no_grad():
            input_embedding = self.embedding_layer(vision_x, mask_x, lang_x, region2area, lesion_x, lesion_slots)
            # print(input_embedding.shape)
            # input_embedding = torch.zeros(1, 544, 4096).cuda()
            generation = self.lang_model.generate(
                inputs_embeds=input_embedding, max_new_tokens=500, top_k=30)
            report = self.text_tokenizer.batch_decode(
                generation, skip_special_tokens=True)

        return report

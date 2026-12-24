#!/bin/bash

# 检查是否提供了参数
if [ $# -eq 0 ]
then
    echo "Warning: The configuration file should be specified according to the device being used!"
    exit 1
fi

# 获取配置文件名
config_file="$1"

# 获取当前脚本名称
script_name=$(basename "$0" .sh)

# 导入配置文件
source "../configs/${script_name}/${config_file}.sh"

# 执行Python脚本，使用配置中的路径
CUDA_VISIBLE_DEVICES=$cuda_devices python ../src/${script_name}.py \
    --lang_encoder_path "$lang_encoder_path" \
    --tokenizer_path "$tokenizer_path" \
    --pretrained_visual_encoder "$pretrained_visual_encoder" \
    --pretrained_adapter "$pretrained_adapter" \
    --ckpt_path "$ckpt_path" \
    --data_folder "$data_folder" \
    --mask_folder "$mask_folder" \
    --report_file "$report_file" \
    --monai_cache_dir "$monai_cache_dir" \
    --nodule_metadata "$nodule_metadata" \
    --lesion_tiers "${lesion_tiers:-}" \
    --b4 "${b4:-False}" \
    --probe_lesions "${probe_lesions:-False}" \
    --lesion_arch "$lesion_arch" \
    --lesion_pred_csv "$lesion_pred_csv" \
    --lesion_order "$lesion_order" \
    --lesion_size_unit "$lesion_size_unit" \
    --size_placeholder "$size_placeholder" \
    --lesion_type "$lesion_type" \
    --lesion_type_min_conf "$lesion_type_min_conf" \
    --type_fill_csv "${type_fill_csv:-}" \
    --type_fill_min_conf "${type_fill_min_conf:-0.6}" \
    --result_path "$result_path"

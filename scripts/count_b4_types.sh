#!/bin/bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
source ../configs/train_radgenome/ncku_a100_b4_balanced.sh
python -B ../src/b4_balance.py --text_tokenizer "$tokenizer_path" \
    --data_folder "$data_folder" --mask_folder "$mask_folder" \
    --csv_file "$report_file" --nodule_metadata "$nodule_metadata" --seed "$seed"

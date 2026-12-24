# B4_base uses the existing V3 reports and splits.
DATA_ROOT="${DATA_ROOT:-/root/notebooks/groups/BME/reg2rg_nifti_ME_LDCT}"
experiment_name="${experiment_name:-Reg2RG_B4_base_E3s1}"
source "$(dirname "${BASH_SOURCE[0]}")/ncku_a100_v3.sh"
b4=True
lesion_arch=vitq
nodule_metadata="$DATA_ROOT/nodule_metadata_v2.csv"
lesion_tiers=""
lesion_encoder_ckpt="$REPO_ROOT/outputs/me3_vitq_E3_seed1/best.pt"
freeze_lesion_encoder=True

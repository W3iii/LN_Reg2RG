experiment_name="${experiment_name:-Reg2RG_B4_weighted_E3s1}"
source "$(dirname "${BASH_SOURCE[0]}")/ncku_a100_b4_base.sh"
type_loss_weight="${TYPE_LOSS_WEIGHT:-3.0}"

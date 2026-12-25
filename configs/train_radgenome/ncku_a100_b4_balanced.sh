experiment_name="${experiment_name:-Reg2RG_B4_balanced_E3s1}"
source "$(dirname "${BASH_SOURCE[0]}")/ncku_a100_b4_base.sh"
type_loss_weight=3.0
balance_types=True

#!/usr/bin/env bash
# Defaults to CSV validation. No training unless --train is passed explicitly.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:---check}
case "$mode" in --check|--train) ;; *) echo 'Expected --check or --train' >&2; exit 2;; esac
if (( $# > 1 )); then echo 'Use ARMS="E1 E2 E3" to select experiments' >&2; exit 2; fi
root=${DATA_ROOT:-/root/notebooks/groups/BME/reg2rg_nifti_ME_LDCT}
labels=${ME_TYPE_CSV:-"$(dirname "$root")/matching_v3/v32_3class/ME/nodules.csv"}
py=${PY:-${VENV:-/root/notebooks/automl/env}/bin/python}
arch=${ARCH:-vitq}
seed=${SEED:-0}
read -ra arms <<< "${ARMS:-E1 E2 E3}"
for arm in "${arms[@]}"; do
  case "$arm" in E1|E2|E3) ;; *) echo "Unknown ME arm $arm" >&2; exit 2;; esac
done
for arm in "${arms[@]}"; do
  name="me3_${arch}_${arm}_seed${seed}"
  cmd=("$py" -B evaluation/train_lesion_encoder.py --me_arm "$arm" --arch "$arch"
    --data_root "$root" --meta "$root/nodule_metadata_v2.csv" --type_csv "$labels"
    --epochs "${EPOCHS:-40}" --bs "${BS:-64}" --lr "${LR:-0.0003}" --seed "$seed"
    --workers "${WORKERS:-4}" --weak_weight "${WEAK_WEIGHT:-0.5}" --former_weight "${FORMER_WEIGHT:-0.5}"
    --w_mil "${W_MIL:-0.5}" --mil_warmup "${MIL_WARMUP:-10}" --out "outputs/$name")
  if [[ $mode == --check ]]; then
    "${cmd[@]}" --check_targets
  else
    mkdir -p outputs/seed_sweep_logs
    "${cmd[@]}" 2>&1 | tee "outputs/seed_sweep_logs/$name.log"
  fi
done

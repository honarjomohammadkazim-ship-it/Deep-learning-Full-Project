#!/usr/bin/env bash
# Runs every ECG experiment used in the report, one after another (CPU only).
# Main comparison: our SE-ResNet1D 25 epochs, other networks 15-20 epochs
# with early stopping. Ablations: all 10 epochs so they compare fairly.
set -e
cd "$(dirname "$0")/../.."
T=${THREADS:-3}
run() { python -m ml.ecg.train --threads $T "$@"; }
[ -f ml/runs/super_seresnet1d_all/result.json ] || run --model seresnet1d --task super --epochs 25
run --model cnn1d       --task super --epochs 20
run --model resnet1d    --task super --epochs 15
run --model transformer --task super --epochs 15
run --model bilstm      --task super --epochs 15
python -m ml.ecg.train_classical --task super
run --model seresnet1d  --task rhythm --epochs 15
for a in "--tag ablation_full" "--no-aug --tag ablation_noaug" "--no-se --tag ablation_nose" \
         "--leads limb --tag ablation_limb6" "--leads lead1 --tag ablation_lead1"; do
  run --model seresnet1d --task super --epochs 10 $a
done
echo ALL_DONE

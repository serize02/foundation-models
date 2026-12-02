#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

bash scripts/embed/embed_clip_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_linear_probing_clip_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_data_scarcity_clip_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_noise_stress_clip_cmor1.5-1.0_wesad_256_512_null_ecg.sh

bash scripts/embed/embed_dinov2_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_linear_probing_dinov2_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_data_scarcity_dinov2_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_noise_stress_dinov2_cmor1.5-1.0_wesad_256_512_null_ecg.sh

bash scripts/embed/embed_siglip2_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_linear_probing_siglip2_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_data_scarcity_siglip2_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_noise_stress_siglip2_cmor1.5-1.0_wesad_256_512_null_ecg.sh

bash scripts/embed/embed_lejepa_ViTS16_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_linear_probing_lejepa_ViTS16_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_data_scarcity_lejepa_ViTS16_cmor1.5-1.0_wesad_256_512_null_ecg.sh
bash scripts/eval_class/eval_class_noise_stress_lejepa_ViTS16_cmor1.5-1.0_wesad_256_512_null_ecg.sh

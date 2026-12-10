#!/usr/bin/env bash
# Chạy toàn bộ lưới thực nghiệm. Đặt đường dẫn các bộ dữ liệu bạn có; bộ nào không đặt thì bỏ qua.
#   SKIN8_ROOT=/data/skin8 PBC_ROOT=/data/pbc CHESTX_ROOT=/data/chestx bash scripts/run_all.sh
# Chạy một seed: SEEDS=1993 bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-1993,1994,1995}
MAIN="ranpac,edrp"                                    # Table 1
ABL="edrp_none,edrp_rp_only,edrp_edp_only"            # Table 3 (edrp đã có trong MAIN)
EXT="edrp_replayfree,edrp_centered,ranpac_buffer,ranpac_cos,edrp_rp_full,edrp_edp_full,edrp_randU"  # đối chứng, không có trong bài
KS="50,100,200,300,500,600,700"                       # Table 4
OUT=${OUT:-./results}

# Table 1 / Table 3 / mở rộng: MedMNIST-Sub tự tải về
python main.py --dataset medmnist_sub --seeds $SEEDS --methods "$MAIN,$ABL,$EXT" --diagnostics --out_dir $OUT

if [[ -n "${SKIN8_ROOT:-}" ]]; then
  # Table 1 + Table 3 + Table 4 (quét K) + phổ Fig. 4; feature đã cache nên quét K chạy nhanh
  python main.py --dataset skin8 --skin8_root "$SKIN8_ROOT" --seeds $SEEDS \
      --methods "$MAIN,$ABL,$EXT" --K_sweep $KS --diagnostics --out_dir $OUT
fi
if [[ -n "${PBC_ROOT:-}" ]]; then
  python main.py --dataset pbc --pbc_root "$PBC_ROOT" --seeds $SEEDS --methods "$MAIN" --out_dir $OUT
else
  echo "[info] PBC_ROOT unset -> running PBC via BloodMNIST (substitution, not comparable to Table 1)"
  python main.py --dataset pbc --pbc_from_bloodmnist --seeds $SEEDS --methods "$MAIN" --out_dir $OUT
fi
if [[ -n "${CHESTX_ROOT:-}" ]]; then
  python main.py --dataset chestx --chestx_root "$CHESTX_ROOT" --seeds $SEEDS --methods "$MAIN" --out_dir $OUT
fi
python aggregate.py --out_dir $OUT

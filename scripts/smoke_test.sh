#!/usr/bin/env bash
# Chạy thử 1-2 phút (CPU hoặc GPU): ViT-tiny khởi tạo ngẫu nhiên, ảnh giả, M nhỏ.
# Chỉ để kiểm tra pipeline chạy thông, không phải kết quả thật.
set -euo pipefail
cd "$(dirname "$0")/.."
python main.py --dataset fake --backbone vit_tiny_patch16_224 --no_pretrained --fsa_epochs 1 \
  --fsa_bs 16 --feat_bs 32 --workers 0 --M 512 --K 16 --seeds 0 \
  --methods ranpac,edrp,edrp_none,edrp_rp_only,edrp_edp_only,edrp_replayfree,edrp_centered,ranpac_buffer \
  --K_sweep 8,32 --diagnostics --cache_dir ./cache_smoke --out_dir ./results_smoke
python aggregate.py --out_dir ./results_smoke

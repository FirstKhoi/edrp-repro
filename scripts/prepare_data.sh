#!/usr/bin/env bash
# Tải và chuẩn bị dữ liệu, chạy MỘT lần trên pod CPU có gắn Network Volume ở /workspace:
#   cd /workspace/edrp_repro && bash scripts/prepare_data.sh
# Kết quả nằm trên volume nên pod GPU dùng lại được:
#   data/medmnist/*_224.npz   MedMNIST-Sub (4 file, 19,4 GB); BloodMNIST dùng luôn cho PBC thay thế
#   /workspace/data/skin8/    Skin8 thay thế = toàn bộ tập train ISIC 2019 (8 lớp), ảnh 224x224
# Bị ngắt giữa chừng thì chạy lại: phần nào xong rồi sẽ được bỏ qua.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-/workspace/data}
mkdir -p "$DATA" data/medmnist

# 1) Skin8 làm trước, để xoá file gốc ISIC (~18 GB khi đã giải nén) trước khi tải MedMNIST.
if [[ ! -f "$DATA/skin8.done" ]]; then
  ISIC=https://isic-archive.s3.amazonaws.com/challenges/2019
  wget --progress=dot:giga -O "$DATA/isic.zip" "$ISIC/ISIC_2019_Training_Input.zip"
  wget -q -O "$DATA/isic_gt.csv" "$ISIC/ISIC_2019_Training_GroundTruth.csv"
  rm -rf "$DATA/isic_raw" "$DATA/skin8"
  python3 -m zipfile -e "$DATA/isic.zip" "$DATA/isic_raw"
  rm "$DATA/isic.zip"
  SRC=$(dirname "$(find "$DATA/isic_raw" -name 'ISIC_*.jpg' -print -quit)")   # thư mục chứa ảnh trong file zip
  python3 scripts/make_skin8.py "$SRC" "$DATA/isic_gt.csv" "$DATA/skin8"
  rm -rf "$DATA/isic_raw" "$DATA/isic_gt.csv"
  touch "$DATA/skin8.done"
fi

# 2) MedMNIST 224. Tải vào file .part rồi mới đổi tên, để file tải dở không bị coi là đã xong.
for f in bloodmnist_224 organamnist_224 pathmnist_224 tissuemnist_224; do
  if [[ ! -f "data/medmnist/$f.npz" ]]; then
    wget --progress=dot:giga -O "data/medmnist/$f.npz.part" "https://zenodo.org/api/records/10519652/files/$f.npz/content"
    mv "data/medmnist/$f.npz.part" "data/medmnist/$f.npz"
  fi
done
du -sh data/medmnist "$DATA/skin8"

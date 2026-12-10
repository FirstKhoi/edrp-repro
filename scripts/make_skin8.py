"""Chuyển tập train ISIC 2019 (file nhãn CSV dạng one-hot) thành thư mục <lớp>/*.jpg mà code cần.
Ảnh được thu về 224x224 (đúng kích thước bài dùng) để lúc train không phải đọc ảnh gốc tới 1024px.

    python3 scripts/make_skin8.py <thư mục ảnh ISIC> <file CSV nhãn> <thư mục đích>
"""
import csv, os, sys
from PIL import Image

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def main(src, csv_path, dst):
    counts = dict.fromkeys(CLASSES, 0)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            label = [c for c in CLASSES if float(row[c]) == 1.0]
            assert len(label) == 1 and float(row["UNK"]) == 0, row  # mỗi ảnh đúng một nhãn
            out_dir = os.path.join(dst, label[0])
            os.makedirs(out_dir, exist_ok=True)
            img = Image.open(os.path.join(src, row["image"] + ".jpg")).convert("RGB")
            img.resize((224, 224), Image.BICUBIC).save(os.path.join(out_dir, row["image"] + ".jpg"), quality=95)
            counts[label[0]] += 1
    print(counts, "tổng:", sum(counts.values()))   # tập train ISIC 2019 phải ra 25331


if __name__ == "__main__":
    main(*sys.argv[1:4])

"""Lấy tập con Skin8 phân tầng theo lớp (giữ nguyên tỉ lệ lệch lớp), cỡ gần bằng Skin8 trong các bài.

    python3 scripts/make_skin8_subset.py <skin8 đầy đủ> <thư mục đích> [tổng số ảnh=4260] [seed=0]

4260 = 3555 train + 705 test (cỡ Skin8 theo arXiv 2411.00430; bài EDRP không ghi cỡ).
Chạy main.py với --test_ratio 0.165 để phần test ra khoảng 705 ảnh.
"""
import os, random, shutil, sys


def main(src, dst, total=4260, seed=0):
    rng = random.Random(seed)
    classes = sorted(d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d)))
    files = {c: sorted(os.listdir(os.path.join(src, c))) for c in classes}
    n_all = sum(len(f) for f in files.values())
    counts = {}
    for c in classes:
        n = max(1, round(len(files[c]) * total / n_all))   # cùng tỉ lệ cho mọi lớp
        os.makedirs(os.path.join(dst, c), exist_ok=True)
        for name in rng.sample(files[c], n):
            shutil.copy(os.path.join(src, c, name), os.path.join(dst, c, name))
        counts[c] = n
    print(counts, "tổng:", sum(counts.values()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:5]))

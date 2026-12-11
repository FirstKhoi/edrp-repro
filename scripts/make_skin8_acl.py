"""Tạo Skin8 theo đúng cách chia của ACL (3.555 train / 705 test), cách chia tác giả EDRP nói đã dùng.

    python3 scripts/make_skin8_acl.py <skin8 đầy đủ> <skin8_train_500.txt> <skin8_test_500.txt> <thư mục đích>

<skin8 đầy đủ> là thư mục <lớp>/<ISIC_id>.jpg do make_skin8.py tạo. Hai file txt lấy từ
github.com/GiantJun/CL_Pytorch (datasets/), mỗi dòng "Data/<lớp>/<ISIC_id>.jpg <nhãn>".
Thư mục lớp ở đích đặt tên "<nhãn>_<lớp>" để thứ tự a-z trùng nhãn của ACL; nhờ vậy thứ tự lớp
xáo theo seed (kiểu PILOT) trùng với của tác giả.
"""
import os, shutil, sys
from collections import Counter

EXPECTED = {"train": [524, 524, 200, 524, 524, 524, 524, 211], "test": [104, 104, 39, 104, 104, 104, 104, 42]}


def main(src, train_txt, test_txt, dst):
    where = {}   # tên file -> lớp của nó trong bộ đầy đủ
    for c in os.listdir(src):
        if os.path.isdir(os.path.join(src, c)):
            for name in os.listdir(os.path.join(src, c)):
                where[name] = c
    label_to_class, seen = {}, set()
    for split, txt in (("train", train_txt), ("test", test_txt)):
        counts = Counter()
        for line in open(txt):
            parts = line.split()
            if len(parts) != 2:
                continue
            _, cls, name = parts[0].split("/")
            label = int(parts[1])
            assert label_to_class.setdefault(label, cls) == cls, f"label {label} is both {label_to_class[label]} and {cls}"
            assert where.get(name) == cls, f"{name}: ACL says {cls}, our folder has {where.get(name)}"
            assert name not in seen, f"{name} appears twice (train/test overlap?)"
            seen.add(name)
            out = os.path.join(dst, split, f"{label}_{cls}")
            os.makedirs(out, exist_ok=True)
            shutil.copy(os.path.join(src, cls, name), out)
            counts[label] += 1
        got = [counts[k] for k in range(8)]
        assert got == EXPECTED[split], f"{split}: {got} != {EXPECTED[split]}"
        print(split, dict(zip([f"{k}_{label_to_class[k]}" for k in range(8)], got)), "tổng:", sum(got))


if __name__ == "__main__":
    main(*sys.argv[1:5])

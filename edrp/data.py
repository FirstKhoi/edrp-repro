"""Đọc dữ liệu và chia lớp thành các task cho bài toán học tăng dần theo lớp.

Thiết lập trong bài (EDRP Sec. 3.1):
  skin8        : 8 lớp, 4 task x 2 lớp   (thư mục ảnh bạn tự chuẩn bị)
  medmnist_sub : Blood(8) + OrganA(11) + Path(9) + Tissue(8) = 36 lớp, xáo lẫn giữa các bộ, 4 task x 9
  pbc          : 8 lớp, 4 task x 2       (thư mục ảnh tự chuẩn bị, hoặc --pbc_from_bloodmnist)
  chestx       : 6 lớp, 3 task x 2       (thư mục ảnh tự chuẩn bị)
  fake         : ảnh giả nhỏ, chỉ để chạy thử
Ảnh được resize về 224 x 224 (Sec. 3.1).

Mọi bộ dữ liệu ở đây có chung giao diện: len(ds), ds.get_pil(i) trả về ảnh PIL thứ i,
ds.labels (mảng nhãn gốc, int64) và ds.classes (danh sách tên lớp).
"""
import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

PRESETS = {
    "skin8": dict(n_classes=8, n_tasks=4),
    "medmnist_sub": dict(n_classes=36, n_tasks=4),
    "pbc": dict(n_classes=8, n_tasks=4),
    "chestx": dict(n_classes=6, n_tasks=3),
    "fake": dict(n_classes=8, n_tasks=4),
}
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class Base:
    """Giao diện chung: len(), get_pil(i), labels (nhãn gốc np.int64), classes (tên lớp)."""
    labels: np.ndarray
    classes: list

    def __len__(self):
        return len(self.labels)


# ---------------- thư mục ảnh theo lớp (Skin8, PBC, ChestX) ----------------
class FileList(Base):
    """Danh sách (đường dẫn ảnh, nhãn); ảnh chỉ được mở khi cần."""

    def __init__(self, samples, classes):
        self.paths = [path for path, _ in samples]
        self.labels = np.asarray([label for _, label in samples], dtype=np.int64)
        self.classes = classes

    def get_pil(self, i):
        return Image.open(self.paths[i]).convert("RGB")


def _scan_folder(root):
    """Quét root/<lớp>/**/ảnh. Lớp được đánh số theo thứ tự tên thư mục (sắp xếp a-z)."""
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    samples = []
    for label, class_name in enumerate(classes):
        for dirpath, _, filenames in os.walk(os.path.join(root, class_name)):
            for filename in sorted(filenames):
                if filename.lower().endswith(IMG_EXT):
                    samples.append((os.path.join(dirpath, filename), label))
    return samples, classes


def build_imagefolder(root, seed, test_ratio=0.2):
    """Đọc thư mục ảnh, trả về (tập train, tập test).

    Có sẵn root/train/<lớp>/* và root/test/<lớp>/* thì dùng luôn cách chia đó.
    Chỉ có root/<lớp>/* thì tự chia ngẫu nhiên trong từng lớp, `test_ratio` làm test
    (GIẢ ĐỊNH: bài không nói cách chia train/test).
    """
    train_dir, test_dir = os.path.join(root, "train"), os.path.join(root, "test")
    if os.path.isdir(train_dir) and os.path.isdir(test_dir):
        train_samples, train_classes = _scan_folder(train_dir)
        test_samples, test_classes = _scan_folder(test_dir)
        assert train_classes == test_classes, f"train/test class folders differ: {train_classes} vs {test_classes}"
        return FileList(train_samples, train_classes), FileList(test_samples, test_classes)

    samples, classes = _scan_folder(root)
    rng = np.random.default_rng(seed)
    labels = np.array([label for _, label in samples])
    train_idx, test_idx = [], []
    for c in range(len(classes)):
        idx_c = rng.permutation(np.where(labels == c)[0])
        n_test = int(round(test_ratio * len(idx_c)))
        test_idx += idx_c[:n_test].tolist()
        train_idx += idx_c[n_test:].tolist()
    return (FileList([samples[i] for i in sorted(train_idx)], classes),
            FileList([samples[i] for i in sorted(test_idx)], classes))


# ---------------- MedMNIST ----------------
class MedMNISTConcat(Base):
    """Ghép nhiều bộ MedMNIST 2D thành một. Nhãn của bộ sau được cộng thêm tổng số lớp
    của các bộ trước, để nhãn giữa các bộ không trùng nhau."""

    def __init__(self, flags, split, root, size):
        import medmnist
        from medmnist import INFO
        os.makedirs(root, exist_ok=True)
        self.sets, labels, self.classes = [], [], []
        offset = 0
        for flag in flags:
            info = INFO[flag]
            dataset_cls = getattr(medmnist, info["python_class"])
            kwargs = dict(split=split, download=True, root=root, as_rgb=True)
            if size != 28:
                kwargs["size"] = size
            ds = dataset_cls(**kwargs)
            n_classes = len(info["label"])
            self.sets.append(ds)
            labels.append(np.asarray(ds.labels).reshape(-1).astype(np.int64) + offset)
            self.classes += [f"{flag}:{info['label'][str(k)]}" for k in range(n_classes)]
            offset += n_classes
        self.start_index = np.cumsum([0] + [len(s) for s in self.sets])   # vị trí bắt đầu của từng bộ
        self.labels = np.concatenate(labels)

    def get_pil(self, i):
        k = int(np.searchsorted(self.start_index, i, side="right") - 1)   # ảnh i thuộc bộ thứ k
        img, _ = self.sets[k][int(i - self.start_index[k])]
        return img.convert("RGB")


# ---------------- ảnh giả cho smoke test ----------------
class FakeImages(Base):
    """Ảnh tổng hợp cố định (mỗi lớp một màu nền + nhiễu), chỉ dùng để chạy thử."""

    def __init__(self, n_per_class, n_classes, seed, size=64):
        self.n_classes, self.size, self.seed = n_classes, size, seed
        self.labels = np.repeat(np.arange(n_classes), n_per_class).astype(np.int64)
        self.classes = [f"c{k}" for k in range(n_classes)]

    def get_pil(self, i):
        rng = np.random.default_rng(self.seed * 100003 + i)
        c = self.labels[i]
        img = np.zeros((self.size, self.size, 3), np.float32)
        img[..., c % 3] = 0.3 + 0.08 * c
        img += rng.normal(0, 0.15, img.shape)
        return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def build_dataset(name, args, seed):
    """Trả về (tập train, tập test) của bộ dữ liệu `name`, kiểm tra luôn số lớp."""
    if name == "medmnist_sub":
        flags = ["bloodmnist", "organamnist", "pathmnist", "tissuemnist"]
        train_set = MedMNISTConcat(flags, "train", args.medmnist_root, args.medmnist_size)
        test_set = MedMNISTConcat(flags, "test", args.medmnist_root, args.medmnist_size)
    elif name == "pbc" and args.pbc_from_bloodmnist:
        # THAY THẾ: BloodMNIST làm từ bộ PBC (Acevedo et al. 2019) nhưng đã xử lý và chia lại,
        # nên kết quả không so sánh trực tiếp được với Table 1.
        train_set = MedMNISTConcat(["bloodmnist"], "train", args.medmnist_root, args.medmnist_size)
        test_set = MedMNISTConcat(["bloodmnist"], "test", args.medmnist_root, args.medmnist_size)
    elif name in ("skin8", "pbc", "chestx"):
        root = getattr(args, f"{name}_root")
        if not root:
            raise ValueError(f"--{name}_root is required for dataset {name}")
        train_set, test_set = build_imagefolder(root, seed, args.test_ratio)
    elif name == "fake":
        n_classes = PRESETS["fake"]["n_classes"]
        train_set = FakeImages(args.fake_per_class, n_classes, seed=1)
        test_set = FakeImages(max(2, args.fake_per_class // 2), n_classes, seed=2)
    else:
        raise ValueError(name)
    expected = PRESETS[name]["n_classes"]
    assert len(train_set.classes) == expected, \
        f"{name}: expected {expected} classes, found {len(train_set.classes)}: {train_set.classes}"
    return train_set, test_set


# ---------------- chia lớp thành task ----------------
def subsample_per_class(labels, max_per_class, seed):
    """Chỉ số các mẫu được giữ, tối đa `max_per_class` mẫu mỗi lớp (0 = giữ hết)."""
    if not max_per_class:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels):
        idx_c = np.where(labels == c)[0]
        keep.append(idx_c if len(idx_c) <= max_per_class else rng.choice(idx_c, max_per_class, replace=False))
    return np.sort(np.concatenate(keep))


def class_order_and_tasks(n_classes, n_tasks, seed):
    """Xáo thứ tự lớp theo seed rồi chia đều thành các task.

    Cách xáo giống PILOT (code tác giả dùng): np.random.seed(seed); np.random.permutation(n),
    nên với cùng seed và cùng cách đánh số nhãn gốc, thứ tự lớp trùng với của tác giả.

    Trả về:
      order      : order[k] = nhãn gốc của lớp đứng thứ k sau khi xáo
      raw_to_new : raw_to_new[nhãn gốc] = nhãn mới (0, 1, 2, ... theo thứ tự đã xáo)
      tasks      : danh sách nhãn mới của từng task, vd. [[0, 1], [2, 3], ...]
    """
    order = np.random.RandomState(seed).permutation(n_classes)
    raw_to_new = np.empty(n_classes, np.int64)
    raw_to_new[order] = np.arange(n_classes)
    tasks = [t.tolist() for t in np.array_split(np.arange(n_classes), n_tasks)]
    return order, raw_to_new, tasks


class TorchView(Dataset):
    """Dataset PyTorch trên một phần (`indices`) của bộ dữ liệu, trả về (ảnh đã transform, nhãn mới)."""

    def __init__(self, base, indices, new_labels, transform):
        self.base = base
        self.indices = np.asarray(indices)
        self.new_labels = new_labels
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = int(self.indices[j])
        return self.transform(self.base.get_pil(i)), int(self.new_labels[i])


def make_transforms(mean, std, img_size=224, train_aug=False, preprocess="timm"):
    """Biến đổi ảnh. train_aug=True dùng cho bước train adapter.

    preprocess="timm": resize + chuẩn hoá theo mean/std của backbone; train thêm crop và lật ngẫu nhiên.
    preprocess="crcl": như PILOT/CRCL (code tác giả dựa vào): chỉ Resize((224, 224)) + ToTensor, KHÔNG
      chuẩn hoá; train chỉ thêm lật ngang (train_trsf của Skin8 trong ACL/CRCL). GIẢ ĐỊNH, chờ code tác giả.
    """
    if preprocess == "crcl":
        flip = [T.RandomHorizontalFlip()] if train_aug else []
        return T.Compose(flip + [T.Resize((img_size, img_size)), T.ToTensor()])
    normalize = [T.ToTensor(), T.Normalize(mean, std)]
    if train_aug:
        # GIẢ ĐỊNH: augmentation nhẹ cho bước train adapter (cả hai bài đều không nói)
        return T.Compose([T.RandomResizedCrop(img_size, scale=(0.8, 1.0)), T.RandomHorizontalFlip()] + normalize)
    return T.Compose([T.Resize((img_size, img_size))] + normalize)

"""Chạy RanPAC / EDRP / các ablation cho một bộ dữ liệu với nhiều seed.

Với mỗi seed:
  1. Xáo thứ tự lớp rồi chia thành T task                           (EDRP Sec. 3.1)
  2. Train adapter trên task 1 (first-session adaptation, AdaptFormer) (RanPAC Phase 1, EDRP Sec. 3.1)
  3. Trích feature đã đóng băng cho mọi ảnh train/test và lưu cache   (mọi method dùng chung)
  4. Với từng method: học lần lượt từng task bằng nghiệm đóng, ghi độ chính xác a[t, i]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from torch.utils.data import DataLoader

from edrp.data import (PRESETS, build_dataset, subsample_per_class, class_order_and_tasks,
                       TorchView, make_transforms)
from edrp.models import build_backbone, first_session_adapt, extract_features
from edrp.analytic import AnalyticCIL, subspace_energy
from edrp.metrics import task_accuracies, summarize, confusion


# ---------------- cấu hình method ----------------
def method_config(name, args):
    """Tham số AnalyticCIL của một method. Bảng ánh xạ method -> bài báo: README mục 4."""
    M = args.M
    half = M // 2
    # Độ rộng của view còn lại khi tắt một view trong ablation Table 3 (bài không nói).
    ablation_width = half if args.ablation_budget == "half" else M
    defaults = dict(K=args.K, act=args.act, buffer_ratio=args.buffer_ratio, center_eig=False, eig_update="every")
    presets = {
        # --- method trong bài ---
        "ranpac":        dict(Mf=M, Ma=0, train_mode="gram", score="dot"),
        "edrp":          dict(Mf=half, Ma=M - half, train_mode="buffer", score="cosine"),
        # --- ablation Table 3: tắt RP và/hoặc EDP ---
        "edrp_rp_only":  dict(Mf=ablation_width, Ma=0, train_mode="buffer", score="cosine"),
        "edrp_edp_only": dict(Mf=0, Ma=ablation_width, train_mode="buffer", score="cosine"),
        "edrp_none":     dict(Mf=0, Ma=0, train_mode="buffer", score="cosine"),
        # --- mở rộng, KHÔNG có trong bài ---
        "edrp_replayfree": dict(Mf=half, Ma=M - half, train_mode="gram", score="cosine", eig_update="first"),
        "edrp_centered":   dict(Mf=half, Ma=M - half, train_mode="buffer", score="cosine", center_eig=True),
        "ranpac_buffer":   dict(Mf=M, Ma=0, train_mode="buffer", score="dot"),
        # --- đối chứng để tách nguồn gốc mức hơn của EDRP (không có trong bài) ---
        "ranpac_cos":      dict(Mf=M, Ma=0, train_mode="gram", score="cosine"),     # RanPAC + cosine
        "edrp_rp_full":    dict(Mf=M, Ma=0, train_mode="buffer", score="cosine"),   # = RanPAC + buffer + cosine
        "edrp_edp_full":   dict(Mf=0, Ma=M, train_mode="buffer", score="cosine"),   # chỉ EDP, rộng đủ M
        "edrp_randU":      dict(Mf=half, Ma=M - half, train_mode="buffer", score="cosine", eig_basis="random"),
    }
    if name.startswith("edrp_K"):              # quét K (Table 4): edrp_K50, edrp_K200, ...
        cfg = {**defaults, **presets["edrp"], "K": int(name[len("edrp_K"):])}
    else:
        cfg = {**defaults, **presets[name]}
    if args.score_override:
        cfg["score"] = args.score_override
    return cfg


# ---------------- feature (có cache) ----------------
def feature_cache_path(args, seed):
    """Đường dẫn file cache. Đổi format tên này thì cache cũ sẽ không được dùng lại."""
    tag = (f"{args.dataset}_{args.backbone.replace('/', '-')}_pt{int(not args.no_pretrained)}_fsa{args.fsa_epochs}"
           f"_b{args.adapter_dim}_s{seed}_mm{args.medmnist_size}_mpc{args.max_train_per_class}_tr{args.test_ratio}"
           f"_v2_pp{args.preprocess}_mtc{args.max_test_per_class}")   # v2: thứ tự lớp kiểu PILOT + head cosine
    return os.path.join(args.cache_dir, tag + ".pt")


def get_features(args, seed, device):
    """Feature của seed này: đọc từ cache nếu có, không thì tính rồi lưu cache."""
    path = feature_cache_path(args, seed)
    if os.path.exists(path) and not args.recompute_features:
        print(f"[cache] {path}")
        # Cache có mảng numpy, mà từ PyTorch 2.6 torch.load mặc định weights_only=True sẽ từ chối.
        return torch.load(path, weights_only=False)
    os.makedirs(args.cache_dir, exist_ok=True)
    features = compute_features(args, seed, device)
    torch.save(features, path)
    return features


def compute_features(args, seed, device):
    """Chia task, train adapter trên task 1, rồi trích feature cho toàn bộ ảnh train và test."""
    preset = PRESETS[args.dataset]
    order, raw_to_new, tasks = class_order_and_tasks(preset["n_classes"], preset["n_tasks"], seed)
    train_set, test_set = build_dataset(args.dataset, args, seed)
    train_idx = subsample_per_class(train_set.labels, args.max_train_per_class, seed)
    test_idx = subsample_per_class(test_set.labels, args.max_test_per_class, seed)
    print(f"[seed {seed}] class order (raw labels) {order.tolist()} = {[train_set.classes[o] for o in order]}")
    # Đổi nhãn gốc sang nhãn mới theo thứ tự lớp đã xáo (lớp đầu của task 1 thành 0, ...).
    train_labels = raw_to_new[train_set.labels]
    test_labels = raw_to_new[test_set.labels]

    use_adapter = args.fsa_epochs > 0
    model, mean, std = build_backbone(args.backbone, pretrained=not args.no_pretrained,
                                      adapter=use_adapter, bottleneck=args.adapter_dim)
    amp = not args.no_amp
    loader_kwargs = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    t0 = time.time()
    if use_adapter:
        task1_idx = train_idx[np.isin(train_labels[train_idx], tasks[0])]
        task1_data = TorchView(train_set, task1_idx, train_labels,
                               make_transforms(mean, std, train_aug=True, preprocess=args.preprocess))
        task1_loader = DataLoader(task1_data, batch_size=args.fsa_bs, shuffle=True,
                                  drop_last=len(task1_idx) > args.fsa_bs, **loader_kwargs)
        print(f"[FSA] task-1 samples {len(task1_idx)}, classes {tasks[0]}")
        first_session_adapt(model, task1_loader, len(tasks[0]), args.fsa_epochs, args.fsa_lr, args.fsa_wd,
                            0.9, device, amp=amp)

    eval_transform = make_transforms(mean, std, train_aug=False, preprocess=args.preprocess)
    train_data = TorchView(train_set, train_idx, train_labels, eval_transform)
    test_data = TorchView(test_set, test_idx, test_labels, eval_transform)
    z_train, y_train = extract_features(model, DataLoader(train_data, batch_size=args.feat_bs, **loader_kwargs),
                                        device, amp)
    z_test, y_test = extract_features(model, DataLoader(test_data, batch_size=args.feat_bs, **loader_kwargs),
                                      device, amp)
    # Giữ nguyên tên khoá (ztr, ytr, zte, yte, ...) để vẫn đọc được cache đã tạo trước đây.
    return dict(ztr=z_train, ytr=y_train, zte=z_test, yte=y_test, order=order, tasks=tasks,
                class_names=[train_set.classes[o] for o in order], feat_time_s=time.time() - t0)


# ---------------- chạy một method ----------------
def run_method(name, features, args, seed, device, out_dir):
    """Học lần lượt các task bằng một method, ghi <name>.json và <name>_confusion.npy vào out_dir."""
    cfg = method_config(name, args)
    z_train, y_train = features["ztr"], features["ytr"]
    z_test, y_test = features["zte"], features["yte"]
    tasks = features["tasks"]
    n_classes = sum(len(t) for t in tasks)
    n_tasks = len(tasks)
    clf = AnalyticCIL(d=z_train.shape[1], n_classes_total=n_classes, lam=args.lam, seed=seed, device=device,
                      gram_dtype=torch.float64 if args.gram_dtype == "float64" else torch.float32,
                      chunk=args.chunk, **cfg)

    acc = np.full((n_tasks, n_tasks), np.nan)   # acc[t, i] = độ chính xác trên task i sau khi học task t
    top1 = []   # như PILOT: độ chính xác trên mọi ảnh test của các lớp đã học (tính theo ảnh, không theo task)
    t0 = time.time()
    for t, task_classes in enumerate(tasks):
        in_task = torch.isin(y_train, torch.tensor(task_classes))
        lam = clf.learn_task(z_train[in_task], y_train[in_task], task_classes)
        # Chỉ đánh giá trên ảnh test thuộc các lớp đã học tới giờ.
        seen = torch.isin(y_test, torch.tensor(sum(tasks[:t + 1], [])))
        pred = clf.predict(z_test[seen])
        acc[t] = task_accuracies(pred.numpy(), y_test[seen].numpy(), tasks, t)
        top1.append(float((pred == y_test[seen]).float().mean()) * 100)
        print(f"  [{name}] task {t+1}/{n_tasks} lam={lam:.0e} acc_row={np.round(acc[t, :t+1], 2).tolist()}")

    result = dict(method=name, seed=seed, dataset=args.dataset, cfg=cfg, M=args.M, **summarize(acc),
                  AccLast_top1=top1[-1], AccAvg_top1=float(np.mean(top1)), preprocess=args.preprocess,
                  acc_matrix=acc.tolist(), lambdas=clf.lambdas, storage_mib=clf.storage_mib(),
                  train_time_s=time.time() - t0, n_train=int(len(z_train)), n_test=int(len(z_test)))
    cm = confusion(clf.predict(z_test).numpy(), y_test.numpy(), n_classes)
    np.save(os.path.join(out_dir, f"{name}_confusion.npy"), cm)
    if args.diagnostics and not clf.use_raw_features:
        result.update(diagnostics(clf, cm, z_train, y_train, n_classes, out_dir, name))

    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"  [{name}] AccLast {result['AccLast']:.2f}  AccAvg {result['AccAvg']:.2f}  "
          f"storage {result['storage_mib']['total']:.1f} MiB  ({result['train_time_s']:.1f}s)")
    return result


def diagnostics(clf, cm, z_train, y_train, n_classes, out_dir, name):
    """Phân tích thêm cho method có phép chiếu (bật bằng --diagnostics):
    - phổ giá trị kỳ dị của từng view (Fig. 4), lưu vào <name>_spectra.npz (mọi method có chiếu);
    - tỉ lệ năng lượng hiệu tâm lớp nằm trong K hướng chính, cho mọi cặp lớp và
      cho 10 cặp bị nhầm nhiều nhất (phân tích bổ sung, không có trong bài)."""
    spectra = clf.spectra()
    extra = {} if clf.eigvals is None else dict(eigvals=clf.eigvals.numpy())
    np.savez(os.path.join(out_dir, f"{name}_spectra.npz"), **extra, **spectra)
    res = {}
    res["sigma_min_all_d"] = {k: float(v.min()) for k, v in spectra.items()}
    if clf.U_eig is None:          # không có view EDP (vd. ranpac): chỉ có phổ của P_rand
        return res
    res["rank_P_eig"] = int((spectra["P_eig"] > 1e-6 * spectra["P_eig"].max()).sum())

    # Số lần nhầm của mỗi cặp lớp, cộng cả hai chiều (a đoán thành b và b đoán thành a).
    pair_confusions = cm + cm.T
    np.fill_diagonal(pair_confusions, 0)
    upper = np.triu_indices(n_classes, 1)
    top = np.argsort(pair_confusions[upper])[::-1][:10]
    confused_pairs = [(int(upper[0][k]), int(upper[1][k])) for k in top if pair_confusions[upper][k] > 0]

    all_pairs = subspace_energy(z_train, y_train, n_classes, clf.U_eig)
    top_pairs = subspace_energy(z_train, y_train, n_classes, clf.U_eig, confused_pairs) if confused_pairs else []
    res["energy_PiK_dmu_all_pairs_mean"] = float(np.mean([e for _, _, e in all_pairs]))
    res["energy_PiK_dmu_top_confused"] = [dict(a=a, b=b, ratio=e, confusions=int(pair_confusions[a, b]))
                                          for a, b, e in top_pairs]
    return res


# ---------------- tham số dòng lệnh ----------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(PRESETS))
    p.add_argument("--methods", default="ranpac,edrp", help="comma list; see method_config()")
    p.add_argument("--K_sweep", default="", help="e.g. 50,100,200,300,500,600,700 -> adds edrp_K* runs")
    p.add_argument("--seeds", default="1993,1994,1995")
    # classifier nghiệm đóng
    p.add_argument("--M", type=int, default=10000)                    # EDRP Sec. 3.1
    p.add_argument("--K", type=int, default=200)                      # GIẢ ĐỊNH: K tốt nhất ở Table 4
    p.add_argument("--buffer_ratio", type=float, default=0.8)         # EDRP Sec. 3.1
    p.add_argument("--act", default="relu", choices=["relu", "square", "identity"])
    p.add_argument("--lam", type=float, default=None, help="fixed lambda; default = RanPAC 80:20 sweep")
    p.add_argument("--ablation_budget", default="half", choices=["half", "full"],
                   help="width of the remaining view in Table-3 ablations (paper does not say)")
    p.add_argument("--score_override", default="", choices=["", "cosine", "dot"])
    p.add_argument("--gram_dtype", default="float64", choices=["float64", "float32"])
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--diagnostics", action="store_true", help="spectra (Fig. 4) + subspace-energy test")
    # backbone / first-session adaptation (RanPAC App. C, D)
    p.add_argument("--backbone", default="vit_base_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--fsa_epochs", type=int, default=20)
    p.add_argument("--fsa_lr", type=float, default=0.01)
    p.add_argument("--fsa_wd", type=float, default=5e-4)
    p.add_argument("--fsa_bs", type=int, default=48)
    p.add_argument("--adapter_dim", type=int, default=64)
    p.add_argument("--feat_bs", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no_amp", action="store_true")
    # dữ liệu
    p.add_argument("--skin8_root", default="")
    p.add_argument("--pbc_root", default="")
    p.add_argument("--chestx_root", default="")
    p.add_argument("--pbc_from_bloodmnist", action="store_true")
    p.add_argument("--medmnist_root", default="./data/medmnist")
    p.add_argument("--medmnist_size", type=int, default=224, choices=[28, 64, 128, 224])
    p.add_argument("--max_train_per_class", type=int, default=0)
    p.add_argument("--max_test_per_class", type=int, default=0, help="0 = keep all test images")
    p.add_argument("--preprocess", default="timm", choices=["timm", "crcl"],
                   help="crcl = Resize+ToTensor, no normalisation, flip-only FSA aug (PILOT/CRCL guess)")
    p.add_argument("--test_ratio", type=float, default=0.2)
    p.add_argument("--fake_per_class", type=int, default=24)
    p.add_argument("--cache_dir", default="./cache")
    p.add_argument("--out_dir", default="./results")
    p.add_argument("--recompute_features", action="store_true")
    p.add_argument("--device", default="")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    methods = [m for m in args.methods.split(",") if m]
    methods += [f"edrp_K{k}" for k in args.K_sweep.split(",") if k]
    print(f"device={device}  dataset={args.dataset}  methods={methods}")
    for seed in [int(s) for s in args.seeds.split(",")]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        features = get_features(args, seed, device)
        out_dir = os.path.join(args.out_dir, args.dataset, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        print(f"[seed {seed}] train {tuple(features['ztr'].shape)} test {tuple(features['zte'].shape)} "
              f"tasks {features['tasks']}")
        for method in methods:
            run_method(method, features, args, seed, device, out_dir)


if __name__ == "__main__":
    main()

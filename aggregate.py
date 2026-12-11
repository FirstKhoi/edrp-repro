"""Gom results/<dataset>/seed*/<method>.json thành bảng tổng hợp và hình.

Ghi vào --out_dir:
  all_runs.csv                         mỗi dòng là một lần chạy (dataset, method, seed)
  summary.csv, summary.md              trung bình ± độ lệch chuẩn qua các seed
  paired_<ref>.md                      hiệu so với method gốc <ref> trên từng seed (--ref, mặc định
                                       ranpac và edrp_rp_full)
  k_sweep_<dataset>.png                AccLast/AccAvg theo K (so với EDRP Table 4)
  <dataset>/seed*/<method>_spectra.png phổ giá trị kỳ dị (so với EDRP Fig. 4)
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd


def load_runs(out_dir):
    """Đọc mọi file kết quả <method>.json thành một DataFrame."""
    rows = []
    for path in glob.glob(os.path.join(out_dir, "*", "seed*", "*.json")):
        with open(path) as f:
            r = json.load(f)
        rows.append(dict(dataset=r["dataset"], method=r["method"], seed=r["seed"],
                         AccLast=r["AccLast"], AccAvg=r["AccAvg"], BWT=r["BWT"],
                         AccLast_top1=r.get("AccLast_top1", np.nan), AccAvg_top1=r.get("AccAvg_top1", np.nan),
                         storage_MiB=r["storage_mib"]["total"], K=r["cfg"].get("K"),
                         energy_all=r.get("energy_PiK_dmu_all_pairs_mean")))
    if not rows:
        raise SystemExit("no results found")
    return pd.DataFrame(rows)


def write_summary(runs, out_dir):
    """Ghi all_runs.csv, summary.csv, summary.md và in bảng markdown ra màn hình."""
    runs.to_csv(os.path.join(out_dir, "all_runs.csv"), index=False)
    summary = runs.groupby(["dataset", "method"]).agg(
        n_seeds=("seed", "count"),
        AccLast_mean=("AccLast", "mean"), AccLast_std=("AccLast", "std"),
        AccAvg_mean=("AccAvg", "mean"), AccAvg_std=("AccAvg", "std"),
        BWT_mean=("BWT", "mean"), storage_MiB=("storage_MiB", "mean"),
        top1Last_mean=("AccLast_top1", "mean"), top1Avg_mean=("AccAvg_top1", "mean")).reset_index()
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    # top-1 Last/Avg: độ chính xác tính theo ảnh như PILOT in ra (bài định nghĩa Acc theo task)
    lines = ["| dataset | method | seeds | AccLast (%) | AccAvg (%) | BWT | storage (MiB) | top-1 Last | top-1 Avg |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        # Chỉ có 1 seed thì std là NaN, ghi thành 0.00.
        lines.append(f"| {r.dataset} | {r.method} | {r.n_seeds} | "
                     f"{r.AccLast_mean:.2f} ± {np.nan_to_num(r.AccLast_std):.2f} | "
                     f"{r.AccAvg_mean:.2f} ± {np.nan_to_num(r.AccAvg_std):.2f} | "
                     f"{r.BWT_mean:.2f} | {r.storage_MiB:.1f} | {r.top1Last_mean:.2f} | {r.top1Avg_mean:.2f} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(text)
    print(text)


def write_paired(runs, out_dir, ref="ranpac"):
    """So từng method với `ref` theo cặp: cùng seed nghĩa là cùng thứ tự lớp và cùng feature,
    nên hiệu theo từng seed ít nhiễu hơn so hai trung bình. p là t-test một mẫu trên các hiệu."""
    try:
        from scipy.stats import ttest_1samp
    except ImportError:
        ttest_1samp = None
    lines = [f"| dataset | method | seeds | ΔAccLast vs {ref} | ΔAccAvg | thắng/tổng | p (AccLast) |",
             "|---|---|---|---|---|---|---|"]
    for dataset, sub in runs.groupby("dataset"):
        last = sub.pivot_table(index="seed", columns="method", values="AccLast")
        avg = sub.pivot_table(index="seed", columns="method", values="AccAvg")
        if ref not in last:
            continue
        for method in last.columns.drop(ref):
            d_last = (last[method] - last[ref]).dropna()
            d_avg = (avg[method] - avg[ref]).dropna()
            if d_last.empty:
                continue
            p = ttest_1samp(d_last, 0).pvalue if ttest_1samp and len(d_last) > 1 else float("nan")
            lines.append(f"| {dataset} | {method} | {len(d_last)} | "
                         f"{d_last.mean():+.2f} ± {np.nan_to_num(d_last.std()):.2f} | {d_avg.mean():+.2f} | "
                         f"{int((d_last > 0).sum())}/{len(d_last)} | {p:.3f} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, f"paired_{ref}.md"), "w") as f:
        f.write(text)
    print(text)


def plot_k_sweep(runs, out_dir, plt):
    """Một hình cho mỗi dataset có chạy edrp_K*: độ chính xác theo K, thanh lỗi là std qua seed."""
    k_runs = runs[runs.method.str.startswith("edrp_K")]
    for dataset, sub in k_runs.groupby("dataset"):
        stats = sub.groupby("K")[["AccLast", "AccAvg"]].agg(["mean", "std"]).sort_index()
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for col in ["AccLast", "AccAvg"]:
            ax.errorbar(stats.index, stats[(col, "mean")], yerr=stats[(col, "std")], marker="o", capsize=3, label=col)
        ax.set_xlabel("K (top principal components)")
        ax.set_ylabel("accuracy (%)")
        ax.set_title(f"K sweep, {dataset} (cf. EDRP Table 4)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"k_sweep_{dataset}.png"), dpi=150)


def plot_spectra(out_dir, plt):
    """Vẽ mỗi file *_spectra.npz thành một hình .png nằm cạnh nó."""
    for path in glob.glob(os.path.join(out_dir, "*", "seed*", "*_spectra.npz")):
        spectra = np.load(path)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for key in ["R", "P_rand", "P_eig", "dual"]:
            if key in spectra:
                ax.plot(np.sort(spectra[key])[::-1], label=key)
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_xlabel("index (all d singular values, zeros included)")
        ax.set_ylabel("singular value")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path.replace(".npz", ".png"), dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="./results")
    p.add_argument("--ref", default="ranpac,edrp_rp_full", help="method gốc để so theo cặp, cách nhau dấu phẩy")
    args = p.parse_args()
    runs = load_runs(args.out_dir)
    write_summary(runs, args.out_dir)
    for ref in args.ref.split(","):
        if ref in set(runs.method):
            write_paired(runs, args.out_dir, ref)

    import matplotlib
    matplotlib.use("Agg")   # vẽ ra file, không cần màn hình
    import matplotlib.pyplot as plt
    plot_k_sweep(runs, args.out_dir, plt)
    plot_spectra(args.out_dir, plt)


if __name__ == "__main__":
    main()

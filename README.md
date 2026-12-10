# EDRP reproduction (Wu et al., MICCAI — "Eigen-Directed Random Projection for Medical Image CIL")

Re-implementation from the paper text + RanPAC (McDonnell et al., NeurIPS 2023) for the details EDRP
leaves out. Không phải code chính thức của tác giả (repo tác giả: github.com/hmep313/EDRP_MICCAI, "will be released").

## 1. Cài đặt trên cloud GPU
```bash
tar xzf edrp_repro.tar.gz && cd edrp_repro
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # chọn đúng CUDA
pip install -r requirements.txt
bash scripts/smoke_test.sh          # ~1-2 phút, kiểm tra pipeline (ViT-tiny random, ảnh giả)
python tests_analytic.py            # unit check: gram == buffer(ratio=1), rank(P_eig)=K
```
GPU memory: ma trận Gram M×M với M=10,000 ở float64 = 800 MB; λ-sweep cần thêm eigh(M×M) → nên có ≥16 GB.
`--gram_dtype float32` để giảm một nửa (kém ổn định hơn khi λ nhỏ).

## 2. Dữ liệu
| dataset | cách lấy | layout |
|---|---|---|
| `medmnist_sub` | tự tải qua `medmnist` (Blood, OrganA, Path, Tissue) | `--medmnist_size 224` (file lớn; `128`/`64` để thử nhanh) |
| `skin8` | tự chuẩn bị | `ROOT/train/<class>/*`, `ROOT/test/<class>/*` hoặc `ROOT/<class>/*` (tự chia 80/20) |
| `pbc` | tự chuẩn bị, hoặc `--pbc_from_bloodmnist` (**thay thế**, không so sánh trực tiếp được với Table 1) | như trên |
| `chestx` | tự chuẩn bị 6 lớp | như trên |

Lưu ý: bài ghi Skin8 có **8 lớp** nhưng cite HAM10000 (**7 lớp**); 8 lớp khớp ISIC-2019 — cần xác nhận với tác giả.
ChestX: bài không nêu 6 lớp nào (theo [10] Menabue et al.). `--max_train_per_class N` để subsample.

## 3. Chạy
```bash
# toàn bộ lưới (Table 1, 3, 4 + diagnostics + extensions), 3 seeds:
SKIN8_ROOT=/data/skin8 PBC_ROOT=/data/pbc CHESTX_ROOT=/data/chestx bash scripts/run_all.sh
# hoặc từng phần:
python main.py --dataset medmnist_sub --methods ranpac,edrp --seeds 1993,1994,1995
python main.py --dataset skin8 --skin8_root /data/skin8 --methods edrp_none,edrp_rp_only,edrp_edp_only,edrp \
               --K_sweep 50,100,200,300,500,600,700 --diagnostics
python aggregate.py --out_dir ./results     # -> summary.csv, summary.md, paired_*.md, k_sweep_*.png, *_spectra.png
```
Feature được cache theo (dataset, backbone, FSA, seed) trong `./cache`, nên ablation/K-sweep chỉ chạy phần closed-form.

## 4. Ánh xạ tới bài
| method | ý nghĩa | nguồn |
|---|---|---|
| `ranpac` | h=ReLU(zP_rand), M=10k, Gram tích lũy, không buffer, score h·W | EDRP Eq.1; RanPAC Alg.1 |
| `edrp` | h=ReLU([zP_rand, zP_eig]), Mf=Ma=5k, K=200, buffer 80%/lớp, ridge trên [task hiện tại + buffer], score cosine | EDRP Eq.3–6, Fig.3, Sec.3.1 |
| `edrp_none` / `edrp_rp_only` / `edrp_edp_only` | Table 3 (×× / ✓× / ×✓) | EDRP Table 3 |
| `edrp_K{K}` | Table 4 | EDRP Table 4 |
| `--diagnostics` | toàn bộ d singular values của P_rand, R, P_eig, dual (Fig. 4, gồm cả số 0); năng lượng ‖Π_K Δμ‖²/‖Δμ‖² cho mọi cặp lớp và 10 cặp nhầm lẫn nhiều nhất | Fig. 4; **phân tích bổ sung** |
| `edrp_replayfree` | **mở rộng**: EDRP không buffer, U_K cố định từ task 1, Gram tích lũy | không có trong bài |
| `edrp_centered` | **mở rộng**: U_K từ covariance (trừ mean) thay vì Zᵀ Z | không có trong bài |
| `ranpac_buffer` | **mở rộng**: RanPAC nhưng huấn luyện trên buffer 80% như EDRP (tách hiệu ứng buffer khỏi hiệu ứng EDP) | không có trong bài |
| `ranpac_cos` | **đối chứng**: RanPAC (Gram, không buffer) nhưng chấm điểm cosine | không có trong bài |
| `edrp_rp_full` | **đối chứng**: chỉ RP rộng đủ M, buffer + cosine (= RanPAC + buffer + cosine) | Table 3 nếu bài giữ độ rộng M |
| `edrp_edp_full` | **đối chứng**: chỉ EDP rộng đủ M | Table 3 nếu bài giữ độ rộng M |
| `edrp_randU` | **đối chứng**: EDRP nhưng U_K là K hướng trực chuẩn ngẫu nhiên (cùng phổ P_eig, không dùng dữ liệu) | không có trong bài |

Metric (EDRP Sec. 3.1): AccLast = mean_i a_{T,i}; AccAvg = mean_t mean_{i≤t} a_{t,i}; thêm BWT. Std qua seeds (ddof=1).

## 5. Giả định (bài không nêu) — đều có flag để đổi
| mục | mặc định | flag | nguồn mặc định |
|---|---|---|---|
| backbone "ViT-B/16-IN1K" | `vit_base_patch16_224.augreg_in21k_ft_in1k` (timm) | `--backbone` | giả định |
| first-session adaptation | AdaptFormer dim 64, SGD bs48 lr0.01 wd5e-4 mom0.9 cosine, 20 ep | `--fsa_*`, `--adapter_dim`, `--fsa_epochs 0` để tắt | RanPAC App. C, D |
| augmentation lúc FSA | RandomResizedCrop(0.8–1)+HFlip | — | giả định |
| φ | ReLU | `--act` | RanPAC tr.7 |
| λ | sweep 1e-8…1e8 trên split 80:20 của task hiện tại | `--lam` | RanPAC App. C.1 |
| K ở main results | 200 | `--K` | đỉnh của Table 4 |
| R | N(0,1), không scale | — | giả định |
| cập nhật U_K | tính lại sau mỗi task từ buffer | preset `edrp_replayfree` dùng `first` | giả định |
| Zᵀ Z | không trừ mean (đúng Eq. 3) | preset `edrp_centered` | Eq. 3 |
| độ rộng view còn lại trong ablation | M/2 | `--ablation_budget full` | giả định |
| class order / seeds | hoán vị ngẫu nhiên theo seed 1993–1995 | `--seeds` | giả định |
| train/test split ImageFolder | 80/20 stratified nếu không có train/test | `--test_ratio` | giả định |
| storage | trạng thái lưu lâu dài, float32, MiB | — | so với Table 5 |

## 6. Kết quả đã chạy
5 seed (1993–1997) trên Colab A100, chạy bằng [`notebooks/edrp_baseline.ipynb`](notebooks/edrp_baseline.ipynb).
- `results/`: MedMNIST-Sub, PBC (BloodMNIST thay thế), Skin8 đầy đủ — `summary.md`, `all_runs.csv`, `paired_*.md`, log, và JSON/confusion/spectra theo seed.
- `results/skin8_small/`: Skin8 subset 3.558 / 702 ảnh (`scripts/make_skin8_subset.py`, `--test_ratio 0.165`).
- [`results/README.md`](results/README.md): so sánh nhanh với số trong bài (Table 1, 3, 4, 5, Fig. 4), bằng tiếng Anh.

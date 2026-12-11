# Results vs. the EDRP paper

Side-by-side check of this re-implementation against Wu et al., *Eigen-Directed Random Projection for
Medical Image Class Incremental Learning* (MICCAI 2026). Paper numbers are copied from its Tables 1, 3, 4
and 5. Our numbers are the mean ± sample std (ddof = 1) over 5 seeds (1993–1997), taken from
[`summary.md`](summary.md) (MedMNIST-Sub, PBC, full Skin8) and [`skin8_small/summary.md`](skin8_small/summary.md)
(Skin8 subset). The paper does not say what its ± is.

All accuracies are in %, all differences in percentage points.

> **Correction (Dec 2026): which run is the paper's RanPAC.** The authors built EDRP on
> [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT), whose RanPAC scores with a cosine classifier
> (`CosineLinear`). The paper's RanPAC row therefore corresponds to our `ranpac_cos`, not to `ranpac`
> (dot product). Read the EDRP − RanPAC gap from the `ranpac_cos` row in §3: −1.19 on full Skin8 and
> −1.90 on the subset, not +8.67 / +9.00 as in §2. Runs under the authors' protocol (ACL Skin8 split,
> K = 250 / 600, seeds 1995–1999) go to `results_author/`; see §7 of the [top-level README](../README.md).

## TL;DR

- **Skin8:** EDRP beats RanPAC on every seed, by more than the paper reports (+8.67 / +9.00 AccLast vs +3.17).
  But RanPAC with cosine scoring alone (`ranpac_cos`) is at least as good as EDRP, and a plain random projection
  of the same total width with buffer + cosine (`edrp_rp_full`) matches EDRP. The gain comes from the
  scoring rule, not from the eigen-direction view.
- **MedMNIST-Sub and PBC (BloodMNIST substitute):** EDRP is below RanPAC on every seed (0/5 wins,
  −0.86 and −0.18 AccLast). The paper reports +1.02 and +0.33. Neither difference survives the
  multiple-test correction.
- **Table 3 (components):** only partly reproduced. On the full split the dual view beats each view at half
  width, but not one view at the same total width; on the subset the four rows are within 2.4 points.
- **Table 4 (inverted U over K):** not reproduced. Across K = 50…700, AccLast moves by about 1.3 points,
  and no K differs significantly from K = 200.
- **Fig. 4 (σ_min):** reproduced if σ_min means the smallest of P_eig's K non-zero singular values: it stays
  above a half-width random projection at every K. But random directions give the same values, so the effect
  comes from the projection's rank, not from the principal directions, and σ_min does not track accuracy.
- **Table 5 (storage):** reproduced. RanPAC ≈ 411 MiB vs tens of MiB for EDRP.

## 1. Setup differences to keep in mind

Absolute accuracies are not directly comparable. Compare the gaps (§2, §3) first.

| item | paper | ours |
|---|---|---|
| Skin8 | "8 lesion categories", cited to HAM10000 (which has 7); size not given | ISIC-2019, 8 classes, two splits. **Full:** 20,264 train / 5,067 test (80/20 stratified). **Subset:** 3,558 / 702 (`scripts/make_skin8_subset.py`, `--test_ratio 0.165`), close to the 3,555 / 705 split of arXiv 2411.00430 |
| MedMNIST-Sub | Blood, OrganA, Path, Tissue; 4 tasks × 9 classes | same datasets at 224 px; train capped at 1,000 images per class (`--max_train_per_class 1000`, 35,694 train); full test set (75,659) |
| PBC | PBC dataset, 4 tasks × 2 classes | **BloodMNIST used as a substitute** (`--pbc_from_bloodmnist`, 11,959 / 3,421), so not directly comparable |
| ChestX (Table 2) | reported | not run |
| backbone | "ViT-B/16-IN1K" | timm `vit_base_patch16_224.augreg_in21k_ft_in1k` (assumed) |
| first-session adaptation | "same as RanPAC" | AdaptFormer (dim 64), 20 epochs, SGD, RanPAC's settings (assumed) |
| M, K, buffer | M = 10,000, Mf = Ma = 5,000, K = 200, 80 % of embeddings per class | same |
| width of a single view in the ablation | not stated | 5,000 = M/2 (`--ablation_budget half`); `edrp_rp_full` / `edrp_edp_full` use the full 10,000 |
| seeds | not stated | 1993–1997; the seed sets the class order, the random matrices, the buffer sampling and the FSA run |
| ± | not defined | sample std over the 5 seeds |
| storage unit | MB | MiB (persistent state as float32) |

All other assumptions are listed in §5 of the [top-level README](../README.md).

## 2. Main result: the EDRP − RanPAC gap (Table 1)

Δ = EDRP − RanPAC. For our runs it is paired by seed: mean ± std of the 5 per-seed differences, the number of
seeds where EDRP wins, and the p-value of a two-sided one-sample t-test.

| dataset | paper ΔLast | paper ΔAvg | ours ΔLast | ours ΔAvg | EDRP wins | p |
|---|---|---|---|---|---|---|
| Skin8, full split | +3.17 | +3.26 | +8.67 ± 2.56 | +5.47 | 5/5 | 0.002 |
| Skin8, subset | +3.17 | +3.26 | +9.00 ± 7.07 | +6.60 | 5/5 | 0.047 |
| MedMNIST-Sub | +1.02 | +0.94 | −0.86 ± 0.56 | −0.59 | 0/5 | 0.027 |
| PBC (ours: BloodMNIST) | +0.33 | +0.24 | −0.18 ± 0.10 | −0.10 | 0/5 | 0.015 |

With a Bonferroni correction over the 16 EDRP comparisons in §3 (threshold 0.05 / 16 ≈ 0.003), only full Skin8
remains significant.

Absolute numbers:

| dataset | method | paper AccLast | paper AccAvg | ours AccLast | ours AccAvg |
|---|---|---|---|---|---|
| Skin8, full split | RanPAC | 62.31 ± 2.86 | 73.05 ± 3.68 | 62.24 ± 4.41 | 76.91 ± 2.82 |
| | EDRP | 65.48 ± 0.96 | 76.31 ± 0.94 | 70.91 ± 5.55 | 82.38 ± 3.25 |
| Skin8, subset | RanPAC | 62.31 ± 2.86 | 73.05 ± 3.68 | 49.84 ± 1.88 | 65.38 ± 1.86 |
| | EDRP | 65.48 ± 0.96 | 76.31 ± 0.94 | 58.85 ± 7.64 | 71.98 ± 6.53 |
| MedMNIST-Sub | RanPAC | 79.75 ± 0.34 | 82.58 ± 1.62 | 73.63 ± 1.02 | 80.99 ± 3.14 |
| | EDRP | 80.77 ± 0.28 | 83.52 ± 1.51 | 72.77 ± 1.17 | 80.40 ± 3.18 |
| PBC (ours: BloodMNIST) | RanPAC | 96.84 ± 0.16 | 97.95 ± 0.20 | 98.75 ± 0.10 | 99.09 ± 0.26 |
| | EDRP | 97.17 ± 0.12 | 98.19 ± 0.42 | 98.58 ± 0.09 | 98.99 ± 0.27 |

## 3. Where the Skin8 gain comes from (controls not in the paper)

| method | what it is |
|---|---|
| `ranpac` | random projection, width 10,000, Gram matrix over all data, dot-product scoring |
| `ranpac_cos` | `ranpac` with cosine scoring |
| `edrp_rp_full` | random projection only, width 10,000, with EDRP's 80 % buffer and cosine scoring |
| `edrp_randU` | EDRP with U_K replaced by K random orthonormal directions (same P_rand and R, no data used) |
| `edrp` | full EDRP |

Δ = EDRP − X in AccLast: mean ± std over seeds (EDRP wins, p).

| X | Skin8, full split | Skin8, subset | MedMNIST-Sub | PBC (BloodMNIST) |
|---|---|---|---|---|
| `ranpac` | +8.67 ± 2.56 (5/5, 0.002) | +9.00 ± 7.07 (5/5, 0.047) | −0.86 ± 0.56 (0/5, 0.027) | −0.18 ± 0.10 (0/5, 0.015) |
| `ranpac_cos` | −1.19 ± 1.73 (1/5, 0.201) | −1.90 ± 3.18 (1/5, 0.252) | −0.48 ± 0.55 (1/5, 0.126) | −0.17 ± 0.10 (0/5, 0.022) |
| `edrp_rp_full` | +0.13 ± 0.95 (3/5, 0.769) | −0.98 ± 3.19 (2/5, 0.531) | −0.15 ± 0.25 (1/5, 0.242) | −0.13 ± 0.08 (0/5, 0.024) |
| `edrp_randU` | −0.16 ± 1.96 (4/5, 0.868) | +1.04 ± 0.91 (5/5, 0.063) | +0.09 ± 0.05 (5/5, 0.015) | +0.02 ± 0.09 (3/5, 0.592) |

- Switching RanPAC from dot product to cosine scoring accounts for the whole Skin8 gain:
  `ranpac_cos` reaches 72.10 ± 4.00 (full) and 60.75 ± 5.70 (subset), above EDRP's 70.91 and 58.85.
- Replacing the eigen-direction view with more random projection (`edrp_rp_full`) changes nothing measurable.
- Using the data's principal directions instead of random ones (`edrp` vs `edrp_randU`) adds at most about
  1 point on the Skin8 subset (5/5 wins, p = 0.063) and nothing on full Skin8.
- After correction (threshold ≈ 0.003), only the first cell of the table is significant.

The `ranpac_cos` row was computed from [`all_runs.csv`](all_runs.csv). The `paired_<ref>.md` files cover only
the references `ranpac`, `edrp_rp_full` and `edrp_randU`, and their sign is the other way round (Δ = method − ref).

## 4. Table 3: component ablation (Skin8)

AccLast / AccAvg. The paper's "RP ✓ EDP ×" row is `edrp_rp_only`, and so on. In our runs the single-view rows
use width 5,000; the "full width" rows use 10,000.

| RP | EDP | paper | ours, full split | ours, subset |
|---|---|---|---|---|
| × | × | 57.80 ± 1.10 / 69.94 ± 1.89 | 61.85 ± 4.75 / 75.63 ± 1.74 | 57.82 ± 5.76 / 70.87 ± 5.44 |
| ✓ | × | 59.78 ± 2.79 / 71.75 ± 2.20 | 68.58 ± 5.52 / 80.74 ± 3.43 | 58.36 ± 7.40 / 71.57 ± 6.01 |
| × | ✓ | 63.29 ± 0.64 / 74.27 ± 2.09 | 68.03 ± 6.06 / 80.54 ± 3.28 | 60.20 ± 5.75 / 72.02 ± 6.37 |
| ✓ | ✓ | 65.48 ± 0.96 / 76.31 ± 0.94 | 70.91 ± 5.55 / 82.38 ± 3.25 | 58.85 ± 7.64 / 71.98 ± 6.53 |
| ✓ full width | × | — | 70.78 ± 4.95 / 82.51 ± 3.61 | 59.82 ± 5.34 / 72.76 ± 6.40 |
| × | ✓ full width | — | 71.08 ± 5.80 / 82.52 ± 3.10 | 59.07 ± 6.26 / 71.65 ± 6.52 |

- **EDP vs RP alone:** in the paper EDP-only beats RP-only by 3.51 AccLast. Ours: −0.55 (full split), +1.84 (subset).
- **Full split:** both views together beat either view alone at half width, but not a single view at the
  same total width (70.78 and 71.08 vs 70.91).
- **Subset:** all four paper rows fall within 2.4 points, and EDP-only scores highest.

## 5. Table 4: number of principal components K (Skin8)

AccLast / AccAvg.

| K | paper | ours, full split | ours, subset |
|---|---|---|---|
| 50 | 64.67 / 76.51 | 71.42 / 82.11 | 58.41 / 72.06 |
| 100 | 65.97 / 77.09 | 71.91 / 82.55 | 58.50 / 72.22 |
| 200 | 66.67 / 77.87 | 70.91 / 82.38 | 58.85 / 71.98 |
| 300 | 65.85 / 77.44 | 70.79 / 82.62 | 59.10 / 72.30 |
| 500 | 64.96 / 76.55 | 70.59 / 82.43 | 58.86 / 73.21 |
| 600 | 64.54 / 75.83 | 70.61 / 82.39 | 58.82 / 73.16 |
| 700 | 63.31 / 74.79 | 70.65 / 82.35 | 59.63 / 73.47 |
| "w/o" | 62.41 / 73.76 | — | — |

- **Peak:** the paper peaks at K = 200, with a range of 3.36 AccLast. We peak at K = 100 (full split, range 1.32)
  and K = 700 (subset, range 1.22). Paired against K = 200 on the same seed,
  the largest average change is +1.00 ± 2.08 (full split, K = 100, p = 0.344) and +0.78 ± 1.33 (subset, K = 700,
  p = 0.259); no K has p < 0.05. We see no inverted U.
- **EDRP > RanPAC at every K:** holds in our runs too (5/5 seeds at every K on both splits; see `paired_ranpac.md`).
- **"w/o" row:** the paper does not define it, so it is not mapped to any of our methods.

| full split | subset |
|---|---|
| ![K sweep, full Skin8](k_sweep_skin8.png) | ![K sweep, Skin8 subset](skin8_small/k_sweep_skin8.png) |

## 6. Fig. 4: smallest singular value σ_min (Skin8)

"Smallest singular value" can be read two ways, and they give different answers, so both are shown. Values are
means over the 5 seeds from the `*_spectra.npz` files (full split; the subset agrees to within 0.2).

**(a) Smallest of P_eig's K non-zero singular values.** P_eig = U_K U_Kᵀ R has rank K, so this is its K-th largest value.

| K | 50 | 100 | 200 | 300 | 500 | 600 | 700 |
|---|---|---|---|---|---|---|---|
| P_eig, σ_K | 63.8 | 60.9 | 56.9 | 53.6 | 48.6 | 46.3 | 44.4 |
| √5000 − √K | 63.6 | 60.7 | 56.6 | 53.4 | 48.3 | 46.2 | 44.3 |

For reference: a random projection of half width (EDRP's P_rand view, 5,000 columns) has σ_min 43.2.
With random U_K (`edrp_randU`, K = 200), P_eig's σ_K is 56.7.

**(b) Smallest of all d = 768 singular values** (`sigma_min_all_d` in each run's JSON).

| projection | width | σ_min |
|---|---|---|
| random (`ranpac`, `edrp_rp_full`) | 10,000 | 72.5 |
| random, half width (EDRP's P_rand view) | 5,000 | 43.2 |
| P_eig alone | 5,000 | ≈ 0 (rank K < 768) |
| dual [P_rand, P_eig], K = 200 (`edrp`) | 10,000 | 46.3 |
| dual with random U_K (`edrp_randU`) | 10,000 | 46.4 |
| dual, K = 50 → 700 | 10,000 | 44.0 → 58.8 |

- **Paper's claim under reading (a):** holds. P_eig's σ_min stays above the half-width random projection at every K,
  though the margin shrinks to 1.2 at K = 700.
- **Source of the rise:** not the data's principal directions. Random directions give the same value
  (56.7 vs 56.9 at K = 200), and every value follows √5000 − √K, the expected smallest singular value of a
  K × 5,000 Gaussian matrix. The rise comes from projecting onto a K-dimensional subspace.
- **Reading (b), equal total width:** a plain random projection (72.5) has a larger σ_min than the dual view at every K.
- **σ_min vs accuracy:** they do not move together. `edrp_rp_full` has σ_min 72.5 under (b) and the same accuracy
  as EDRP, whose σ_min is 46.3; `ranpac` also has 72.5 and is 8.7 points below EDRP on full Skin8.

## 7. Table 5: storage

| dataset | paper RanPAC (MB) | ours RanPAC (MiB) | paper EDRP (MB) | ours EDRP (MiB) |
|---|---|---|---|---|
| Skin8 | 411.07 | 411.4 | 40.30 | 77.2 (full split) / 38.0 (subset) |
| MedMNIST-Sub | 414.13 | 413.5 | 120.60 | 114.5 |
| PBC (ours: BloodMNIST) | — | 411.4 | — | 57.7 |

Our MedMNIST-Sub EDRP figure is not comparable: the 1,000-per-class cap shrinks the 80 % buffer.

## 8. Places where the paper disagrees with itself

- **EDRP on Skin8 at the default K = 200:** 65.48 / 76.31 in Tables 1 and 3, but 66.67 / 77.87 in Table 4.
- **Skin8 baseline without EDP, four different values:** 62.31 for RanPAC (Table 1), 62.41 for the undefined "w/o"
  (Table 4), and 57.80 for × × or 59.78 for RP only (Table 3).
- **Skin8 class count:** described as 8 classes but cited to HAM10000, which has 7. The dataset size is not given.
- **Table 2 citation:** cites LoRanPAC as [9] (RanPAC's reference) instead of [11].

## 9. Near-matches with the paper's numbers

- Full-split RanPAC 62.24 vs the paper's 62.31.
- Subset `edrp_none` 57.82 vs the paper's Table 3 × × 57.80.
- Subset EDRP storage 38.0 MiB vs the paper's 40.30 MB (full split: 77.2 MiB).

The first points to the full split, the other two to the subset, so they do not settle which Skin8 split the paper used.

## 10. Files in this folder

| file | content |
|---|---|
| `summary.md`, `summary.csv` | every method: AccLast, AccAvg, BWT, storage (MedMNIST-Sub, PBC, full Skin8) |
| `skin8_small/summary.md`, `skin8_small/summary.csv` | the same for the Skin8 subset |
| `all_runs.csv`, `skin8_small/all_runs.csv` | one row per method and seed |
| `paired_<ref>.md` (both folders) | per-seed Δ = method − ref; the `thắng/tổng` column means wins/total |
| `k_sweep_skin8.png` (both folders) | Table 4 plot |
| `<dataset>/seed<N>/<method>.json` | per-run metrics, accuracy matrix, λ, storage, `sigma_min_all_d` |
| `<dataset>/seed<N>/<method>_confusion.npy`, `_spectra.npz`, `_spectra.png` | confusion matrix and singular-value spectra (Fig. 4) |
| `log_*.txt` | console logs of the runs |

`skin8/` here is the full split; `skin8_small/skin8/` is the subset. All runs were produced with
[`../notebooks/edrp_baseline.ipynb`](../notebooks/edrp_baseline.ipynb).

"""Bộ phân loại dạng nghiệm đóng (closed-form) trên feature đã đóng băng: RanPAC và EDRP.

Ký hiệu theo bài (vector hàng): z thuộc R^d là feature của một ảnh, P thuộc R^{d x M} là
ma trận chiếu, h = phi(z P) là feature sau khi chiếu.

  RanPAC  (EDRP Eq. 1):  h = phi(z P_rand)                 P_rand ngẫu nhiên N(0, 1)
  EDRP    (Eq. 3-5)   :  Z_buf^T Z_buf = U Lambda U^T       phân rã trị riêng trên buffer
                         P_eig = U_K (U_K^T R)              chiếu R lên K hướng chính
                         h = phi([z P_rand, z P_eig])       ghép hai "view"
  Ridge   (Eq. 6)     :  W* = (H^T H + lam I)^{-1} H^T Y
  Dự đoán (Fig. 3)    :  EDRP dùng cosine giữa h và từng cột của W*,
                         RanPAC (Eq. 5) dùng tích vô hướng h W*.

lam được chọn cho từng task như RanPAC App. C.1: chia task hiện tại 80:20, thử
lam trong {1e-8 ... 1e8}, giữ giá trị có MSE thấp nhất trên phần 20 %, rồi fit lại trên toàn bộ.
"""
import numpy as np
import torch

LAMBDA_GRID = [10.0 ** e for e in range(-8, 9)]

ACTIVATIONS = {
    "relu": torch.relu,
    "square": lambda x: x * x,
    "identity": lambda x: x,
}


class AnalyticCIL:
    """Học tăng dần theo lớp bằng hồi quy ridge trên feature đã chiếu.

    Mf, Ma      : số chiều của view ngẫu nhiên P_rand và của view theo hướng trị riêng P_eig.
                  Mf = Ma = 0 nghĩa là chạy ridge thẳng trên z (không chiếu, không phi).
    train_mode  : "gram"   cộng dồn G = H^T H và C = H^T Y qua các task, không giữ dữ liệu cũ
                           (RanPAC Alg. 1).
                  "buffer" giữ lại `buffer_ratio` feature của mỗi lớp; mỗi task dựng lại H từ
                           [toàn bộ task hiện tại + buffer các lớp cũ] (EDRP Eq. 6, Sec. 3.1).
    eig_update  : "every"  tính lại U_K từ buffer sau mỗi task (GIẢ ĐỊNH, bài không nói).
                  "first"  chỉ tính U_K ở task 1 rồi giữ cố định.
    center_eig  : False = dùng Z^T Z không trừ mean, đúng Eq. 3; True = dùng covariance (ablation).
    eig_basis   : "top"    K vector riêng lớn nhất (đúng bài).
                  "random" K hướng trực chuẩn ngẫu nhiên, cố định từ đầu (đối chứng, không có trong bài):
                           P_eig có cùng phổ giá trị kỳ dị nhưng không mang thông tin dữ liệu.
    score       : "cosine" (EDRP) hoặc "dot" (RanPAC).
    lam         : cố định lam; None = tự chọn lam cho từng task.
    """

    def __init__(self, d, n_classes_total, Mf, Ma, K=200, train_mode="buffer", eig_update="every",
                 center_eig=False, eig_basis="top", buffer_ratio=0.8, act="relu", score="cosine", lam=None,
                 lam_grid=LAMBDA_GRID, val_ratio=0.2, gram_dtype=torch.float64, chunk=4096,
                 seed=0, device="cuda"):
        if Ma > 0 and train_mode == "gram" and eig_update != "first":
            # Chế độ gram không lưu feature cũ, nên không dựng lại được H cũ theo cơ sở trị riêng mới.
            raise ValueError("gram mode + EDP needs eig_update='first': past H cannot be rebuilt "
                             "under a new eigenbasis without stored features.")
        self.d = d
        self.n_classes_total = n_classes_total
        self.Mf, self.Ma = Mf, Ma
        self.K = min(K, d)
        self.train_mode = train_mode
        self.eig_update = eig_update
        self.center_eig = center_eig
        self.eig_basis = eig_basis
        self.buffer_ratio = buffer_ratio
        self.act = ACTIVATIONS[act]
        self.score = score
        self.fixed_lam = lam
        self.lam_grid = lam_grid
        self.val_ratio = val_ratio
        self.gram_dtype = gram_dtype
        self.chunk = chunk
        self.device = torch.device(device)

        self.use_raw_features = (Mf + Ma == 0)
        self.M = d if self.use_raw_features else Mf + Ma

        # P_rand và R sinh từ cùng một generator, P_rand trước rồi tới R.
        gen = torch.Generator().manual_seed(seed)
        self.P_rand = torch.randn(d, Mf, generator=gen).to(self.device) if Mf > 0 else None
        self.R = torch.randn(d, Ma, generator=gen).to(self.device) if Ma > 0 else None  # GIẢ ĐỊNH: R ~ N(0, 1)
        self.U_eig = None      # K hướng chính, d x K (tính trong _fit_eigbasis)
        self.P_eig = None      # U_K U_K^T R, d x Ma
        self.eigvals = None    # mọi trị riêng của Z^T Z, giảm dần
        if eig_basis == "random":
            # Generator riêng để P_rand và R giống hệt method "edrp" cùng seed; chỉ U_K khác.
            gen_u = torch.Generator().manual_seed(seed + 1_000_003)
            self.U_random = torch.linalg.qr(torch.randn(d, self.K, generator=gen_u))[0].to(self.device)

        self.rng = np.random.default_rng(seed)   # dùng để chia fit/val và chọn mẫu vào buffer
        if self.train_mode == "gram":
            self.G = torch.zeros(self.M, self.M, dtype=gram_dtype, device=self.device)
            self.C = torch.zeros(self.M, n_classes_total, dtype=gram_dtype, device=self.device)
        self.buffer_z = torch.empty(0, d)
        self.buffer_y = torch.empty(0, dtype=torch.long)
        self.n_seen = 0          # số lớp đã học tới giờ
        self.lambdas = []        # lam đã chọn ở từng task
        self.W = None            # trọng số ridge, M x n_seen

    # ---------------- feature ----------------
    def features(self, z):
        """Chiếu feature z (n x d) thành h (n x M)."""
        z = z.to(self.device, torch.float32)
        if self.use_raw_features:
            return z
        views = []
        if self.P_rand is not None:
            views.append(z @ self.P_rand)
        if self.R is not None:
            views.append(z @ self.P_eig)
        return self.act(torch.cat(views, 1))

    def _gram(self, z, y):
        """G = H^T H (M x M) và C = H^T Y (M x số lớp), tính theo từng khúc `chunk` mẫu cho đỡ tốn bộ nhớ."""
        G = torch.zeros(self.M, self.M, dtype=self.gram_dtype, device=self.device)
        C = torch.zeros(self.M, self.n_classes_total, dtype=self.gram_dtype, device=self.device)
        for start in range(0, len(z), self.chunk):
            h = self.features(z[start:start + self.chunk]).to(self.gram_dtype)
            G.addmm_(h.T, h)
            # Y one-hot nên H^T Y = cộng h của mỗi mẫu vào cột lớp của mẫu đó.
            C.index_add_(1, y[start:start + self.chunk].to(self.device), h.T)
        return G, C

    def _fit_eigbasis(self, Z):
        """Eq. 3-4: lấy K vector riêng lớn nhất của Z^T Z rồi chiếu R lên đó để được P_eig."""
        Z = Z.to(self.device, torch.float64)
        if self.center_eig:
            Z = Z - Z.mean(0, keepdim=True)
        evals, evecs = torch.linalg.eigh(Z.T @ Z)            # trị riêng tăng dần
        self.eigvals = evals.flip(0).float().cpu()
        if self.eig_basis == "random":
            self.U_eig = self.U_random
        else:
            self.U_eig = evecs[:, -self.K:].flip(1).float()  # K vector lớn nhất, xếp giảm dần
        self.P_eig = self.U_eig @ (self.U_eig.T @ self.R)    # Eq. (4)

    # ---------------- ridge ----------------
    def _select_lambda(self, G_fit, C_fit, z_val, y_val):
        """Chọn lam có tổng bình phương sai số nhỏ nhất trên phần val (RanPAC App. C.1).

        Phân rã G_fit = V diag(s) V^T một lần; khi đó W(lam) = V diag(1 / (s + lam)) V^T C
        với mọi lam, nên thử cả lưới lam mà không phải giải lại hệ phương trình.
        """
        if self.fixed_lam is not None:
            return float(self.fixed_lam)
        s, V = torch.linalg.eigh(G_fit)
        s = s.clamp_min(0)
        Q = V.T @ C_fit[:, :self.n_seen]
        lams = torch.tensor(self.lam_grid, dtype=self.gram_dtype, device=self.device)
        sq_err = torch.zeros(len(lams), dtype=self.gram_dtype, device=self.device)
        for start in range(0, len(z_val), self.chunk):
            hV = self.features(z_val[start:start + self.chunk]).to(self.gram_dtype) @ V
            Y = torch.nn.functional.one_hot(y_val[start:start + self.chunk].to(self.device),
                                            self.n_seen).to(self.gram_dtype)
            for j in range(len(lams)):
                sq_err[j] += ((hV @ (Q / (s + lams[j])[:, None]) - Y) ** 2).sum()
        del V, Q
        return float(lams[int(torch.argmin(sq_err))])

    def _update_buffer(self, z, y, new_classes):
        """Chế độ buffer: thêm `buffer_ratio` mẫu của mỗi lớp mới vào buffer, cập nhật P_eig
        nếu cần, rồi tính G, C của buffer CŨ (các lớp trước task này).

        Trả về (G_past, C_past), hoặc (None, None) ở task đầu tiên.
        """
        keep = []
        for c in new_classes:
            idx_c = np.where(y.numpy() == c)[0]
            n_keep = max(1, int(round(self.buffer_ratio * len(idx_c))))
            keep.append(self.rng.choice(idx_c, n_keep, replace=False))
        keep = torch.as_tensor(np.concatenate(keep))
        past_z, past_y = self.buffer_z, self.buffer_y
        self.buffer_z = torch.cat([self.buffer_z, z[keep]])
        self.buffer_y = torch.cat([self.buffer_y, y[keep]])
        if self.R is not None and (self.eig_update == "every" or self.P_eig is None):
            self._fit_eigbasis(self.buffer_z)   # U_K tính trên buffer đã có lớp mới
        if len(past_z) == 0:
            return None, None
        # Tính sau khi cập nhật P_eig, nên H của dữ liệu cũ dùng cơ sở trị riêng mới.
        return self._gram(past_z, past_y)

    def learn_task(self, z, y, new_classes):
        """Học một task mới. z: feature n x d (float32, trên CPU); y: nhãn đã đánh lại số."""
        z, y = z.float(), y.long()

        # 1) Chia task hiện tại: 80 % để fit, 20 % để chọn lam.
        n = len(z)
        perm = self.rng.permutation(n)
        n_val = int(round(self.val_ratio * n))
        val_idx, fit_idx = torch.as_tensor(perm[:n_val]), torch.as_tensor(perm[n_val:])

        # 2) Phần đóng góp của dữ liệu cũ vào G, C.
        if self.train_mode == "buffer":
            G_past, C_past = self._update_buffer(z, y, new_classes)
        else:
            if self.R is not None and self.P_eig is None:
                self._fit_eigbasis(z)      # feature task 1 chỉ dùng tạm ở đây rồi bỏ
            G_past, C_past = self.G, self.C
        self.n_seen = max(new_classes) + 1

        # 3) Cộng phần fit của task hiện tại, rồi chọn lam trên phần val.
        G, C = self._gram(z[fit_idx], y[fit_idx])
        if G_past is not None:
            G.add_(G_past)
            C.add_(C_past)
        if n_val > 0:
            lam = self._select_lambda(G, C, z[val_idx], y[val_idx])
        else:
            lam = self.fixed_lam or 1.0

        # 4) Cộng nốt phần val, rồi giải ridge trên toàn bộ dữ liệu.
        G_val, C_val = self._gram(z[val_idx], y[val_idx])
        G.add_(G_val)
        C.add_(C_val)
        del G_val, C_val, G_past, C_past
        if self.train_mode == "gram":
            self.G, self.C = G.clone(), C      # lưu trước khi cộng lam I
        G.diagonal().add_(lam)
        self.W = torch.linalg.solve(G, C[:, :self.n_seen]).float()
        del G
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.lambdas.append(lam)
        return lam

    @torch.no_grad()
    def predict(self, z):
        """Lớp dự đoán cho từng hàng của z."""
        W = self.W
        if self.score == "cosine":
            # Chỉ cần chuẩn hoá cột của W: chuẩn hoá h không làm đổi argmax.
            W = W / W.norm(dim=0, keepdim=True).clamp_min(1e-12)
        preds = []
        for start in range(0, len(z), self.chunk):
            scores = self.features(z[start:start + self.chunk]) @ W
            preds.append(scores.argmax(1).cpu())
        return torch.cat(preds)

    # ---------------- thống kê / chẩn đoán ----------------
    def storage_mib(self):
        """Bộ nhớ lưu lâu dài (MiB), tính như float32 (so với EDRP Table 5). P_eig tính là d x Ma."""
        bytes_per_float = 4
        d = self.d
        sizes = {}
        if self.P_rand is not None:
            sizes["P_rand"] = d * self.Mf * bytes_per_float
        if self.R is not None:
            sizes["P_eig"] = d * self.Ma * bytes_per_float
        if self.train_mode == "gram":
            sizes["Gram_MxM"] = self.M * self.M * bytes_per_float
            sizes["C_MxC"] = self.M * self.n_classes_total * bytes_per_float
        else:
            # nhãn lưu dạng int64 nên 8 byte mỗi nhãn
            sizes["feature_buffer"] = len(self.buffer_z) * d * bytes_per_float + len(self.buffer_y) * 8
        sizes["W_MxC"] = self.M * self.n_seen * bytes_per_float
        sizes = {k: v / 2 ** 20 for k, v in sizes.items()}
        sizes["total"] = sum(sizes.values())
        return sizes

    @torch.no_grad()
    def spectra(self):
        """Toàn bộ d giá trị kỳ dị của từng view, kể cả các số 0 (so với EDRP Fig. 4)."""
        def singular_values(P):
            return torch.linalg.svdvals(P.double()).float().cpu().numpy()

        res = {}
        if self.P_rand is not None:
            res["P_rand"] = singular_values(self.P_rand)
        if self.R is not None:
            res["R"] = singular_values(self.R)
            res["P_eig"] = singular_values(self.P_eig)
        if self.P_rand is not None and self.R is not None:
            res["dual"] = singular_values(torch.cat([self.P_rand, self.P_eig], 1))
        return res


def subspace_energy(z, y, n_classes, U, pairs=None):
    """Tỉ lệ ||Pi_K dmu||^2 / ||dmu||^2: phần hiệu giữa hai tâm lớp nằm trong K hướng chính U.

    Gần 1 nghĩa là K hướng chính giữ được thông tin phân biệt hai lớp đó.
    Đây là phân tích bổ sung, không có trong bài. Trả về danh sách (lớp a, lớp b, tỉ lệ).
    """
    z = z.double()
    class_means = torch.stack([z[y == c].mean(0) for c in range(n_classes)])
    U = U.double().cpu()
    if pairs is None:
        pairs = [(a, b) for a in range(n_classes) for b in range(a + 1, n_classes)]
    rows = []
    for a, b in pairs:
        diff = class_means[a] - class_means[b]
        rows.append((a, b, float((diff @ U).pow(2).sum() / diff.pow(2).sum())))
    return rows

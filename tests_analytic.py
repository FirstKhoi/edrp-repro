"""Kiểm tra nhanh edrp/analytic.py trên feature giả (chạy CPU, vài giây).

1) Chế độ gram và chế độ buffer với buffer_ratio=1 phải cho cùng W.
2) P_eig phải có hạng đúng bằng K.
3) Độ chính xác trên chính tập train của ranpac / edrp / ridge thô, để so tương đối.
4) Nếu đã chạy smoke test: in rank_P_eig và sigma_min đọc từ file kết quả.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from edrp.analytic import AnalyticCIL

torch.manual_seed(0)
rng = np.random.default_rng(0)
d, n_classes, n = 48, 8, 1600
class_means = rng.standard_normal((n_classes, d)) * 0.6
y = rng.integers(0, n_classes, n)
z = torch.tensor(class_means[y] + rng.standard_normal((n, d)), dtype=torch.float32)
y = torch.tensor(y)
tasks = [[0, 1], [2, 3], [4, 5], [6, 7]]


def run(**kwargs):
    model = AnalyticCIL(d, n_classes, device="cpu", seed=3, lam=10.0, **kwargs)
    for classes in tasks:
        in_task = torch.isin(y, torch.tensor(classes))
        model.learn_task(z[in_task], y[in_task], classes)
    return model


def train_acc(model):
    return float((model.predict(z) == y).float().mean())


ranpac = run(Mf=256, Ma=0, train_mode="gram", score="dot")
ranpac_buffer = run(Mf=256, Ma=0, train_mode="buffer", score="dot", buffer_ratio=1.0)
print("1) gram == buffer(ratio=1):", torch.allclose(ranpac.W, ranpac_buffer.W, atol=1e-4))

edrp = run(Mf=128, Ma=128, K=6, train_mode="buffer", score="cosine")
sv = torch.linalg.svdvals(edrp.P_eig.double())
print("2) rank P_eig =", int((sv > 1e-5 * sv.max()).sum()), "(K=6); sigma_min =", float(sv.min()))

raw = run(Mf=0, Ma=0, train_mode="buffer")
print("3) train acc ranpac %.3f  edrp %.3f  raw %.3f" % (train_acc(ranpac), train_acc(edrp), train_acc(raw)))

for path in glob.glob("results_smoke/fake/seed0/edrp.json"):
    with open(path) as f:
        r = json.load(f)
    print("4) smoke json: rank_P_eig", r["rank_P_eig"], "sigma_min_all_d", r["sigma_min_all_d"])

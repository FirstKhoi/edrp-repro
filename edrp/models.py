"""Backbone ViT-B/16 đóng băng + adapter kiểu AdaptFormer cho bước first-session adaptation.

Theo RanPAC (App. C/D): chỉ train adapter trên task 1 bằng SGD (bs 48, lr 0.01, wd 5e-4,
momentum 0.9, cosine về 0, khoảng 20 epoch, cross-entropy trên các lớp của task 1);
AdaptFormer với chiều nút cổ chai 64. Head tạm bị bỏ đi và backbone đóng băng sau đó.
EDRP Sec. 3.1 dùng cùng cách này.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from tqdm import tqdm


class Adapter(nn.Module):
    """Nhánh nhỏ down -> ReLU -> up, nhân với `scale`. Lớp up khởi tạo bằng 0 nên lúc đầu
    adapter cho ra 0 và mô hình y hệt backbone gốc."""

    def __init__(self, dim, bottleneck=64, scale=0.1):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        self.act = nn.ReLU()
        self.scale = scale
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(self.act(self.down(x))) * self.scale


class AdaptedBlock(nn.Module):
    """Một Block ViT của timm, thêm adapter chạy song song với nhánh MLP (AdaptFormer, scale 0.1)."""

    def __init__(self, block, dim, bottleneck):
        super().__init__()
        self.block = block
        self.adapter = Adapter(dim, bottleneck)

    def forward(self, x, attn_mask=None, **kwargs):
        blk = self.block
        if attn_mask is None:
            attn_out = blk.attn(blk.norm1(x))
        else:
            attn_out = blk.attn(blk.norm1(x), attn_mask=attn_mask)
        x = x + blk.drop_path1(blk.ls1(attn_out))
        # MLP và adapter cùng nhận x, kết quả cộng vào nhánh residual
        x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x)))) + self.adapter(x)
        return x


def build_backbone(name, pretrained=True, adapter=True, bottleneck=64):
    """Tạo backbone timm (đóng băng, trả về feature trước lớp phân loại) và mean/std chuẩn hoá ảnh."""
    model = timm.create_model(name, pretrained=pretrained, num_classes=0)
    for p in model.parameters():
        p.requires_grad = False
    if adapter:
        # Adapter tạo sau khi đóng băng nên chỉ adapter còn requires_grad = True.
        model.blocks = nn.Sequential(*[AdaptedBlock(b, model.embed_dim, bottleneck) for b in model.blocks])
    cfg = timm.data.resolve_model_data_config(model)
    return model, cfg["mean"], cfg["std"]


def _autocast(device, amp):
    """Mixed precision trên GPU (bf16 nếu GPU hỗ trợ, không thì fp16); trên CPU thì tắt."""
    if amp and device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return torch.autocast("cpu", enabled=False)


def first_session_adapt(model, loader, n_cls, epochs, lr, wd, momentum, device, amp=True):
    """Train adapter trên task 1 với một head phân loại tạm, rồi đóng băng toàn bộ mô hình.

    Head là cosine có hệ số sigma học được, như CosineLinear của RanPAC/PILOT."""
    model.to(device).train()
    head = nn.Linear(model.num_features, n_cls, bias=False).to(device)
    sigma = nn.Parameter(torch.ones(1, device=device))
    params = [p for p in model.parameters() if p.requires_grad] + [head.weight, sigma]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        total_loss, n_correct, n_samples = 0.0, 0, 0
        for x, y in tqdm(loader, desc=f"FSA ep{epoch+1}/{epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with _autocast(device, amp):
                logits = sigma * F.linear(F.normalize(model(x), dim=1), F.normalize(head.weight, dim=1))
                loss = loss_fn(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            n_correct += (logits.argmax(1) == y).sum().item()
            n_samples += len(y)
        scheduler.step()
        print(f"  [FSA] epoch {epoch+1}/{epochs} loss {total_loss/n_samples:.4f} train-acc {n_correct/n_samples:.4f}")
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.no_grad()
def extract_features(model, loader, device, amp=True):
    """Chạy model qua toàn bộ loader, trả về (feature float32 trên CPU, nhãn)."""
    model.to(device).eval()
    feats, labels = [], []
    for x, y in tqdm(loader, desc="extract", leave=False):
        with _autocast(device, amp):
            f = model(x.to(device, non_blocking=True))
        feats.append(f.float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels).long()

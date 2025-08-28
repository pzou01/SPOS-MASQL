import torch
import math

def svgd_kernel(xs, ys=None, h_min=1e-3):
    if ys is None:
        ys = xs
    B, Kx, D = xs.shape
    _, Ky, _ = ys.shape

    # 1) 计算 pairwise 差 diff 和平方距离 dist_sq
    diff    = xs.unsqueeze(2) - ys.unsqueeze(1)   # [B,Kx,Ky,D]
    dist_sq = (diff**2).sum(dim=-1)               # [B,Kx,Ky]

    # 2) 剔除对角再算中位数
    if xs.data_ptr() == ys.data_ptr() and Kx == Ky:
        idx  = torch.arange(Kx, device=xs.device)
        mask = ~(idx.view(1,-1) == idx.view(-1,1))  # [Kx,Kx]
        flat = dist_sq[:, mask].view(B, -1)          # [B, Kx*(Kx-1)]
    else:
        flat = dist_sq.view(B, -1)

    med_sq = torch.median(flat, dim=1).values       # [B]
    h      = med_sq / math.log(Kx + 1.0)            # [B]
    h      = torch.clamp(h, min=h_min).detach()    # [B]
    h      = h.view(B,1,1)                          # [B,1,1]

    # 3) 核矩阵
    kappa = torch.exp(-dist_sq / (2*h))             # [B,Kx,Ky]

    # 4) 核梯度 ∇_{xi} k
    h4        = h.view(B,1,1,1)                     # [B,1,1,1]
    kappa4    = kappa.unsqueeze(-1)                 # [B,Kx,Ky,1]
    grad_kappa= - diff / h4 * kappa4                # [B,Kx,Ky,D]

    return kappa, grad_kappa

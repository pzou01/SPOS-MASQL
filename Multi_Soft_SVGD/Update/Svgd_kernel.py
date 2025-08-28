import torch
import torch.nn.functional as F
import math

def svgd_kernel(x: torch.Tensor, h_min: float = 1e-6):
    """
    批量版 SVGD RBF Kernel（向量化）
    输入:
        x: [K, D] 或 [B, K, D]
    输出:
        若输入 [K, D] :
            kappa:      [K, K]
            grad_kappa: [K, K, D]           (对 x_i 的梯度 ∂k/∂x_i)
        若输入 [B, K, D] :
            kappa:      [B, K, K]
            grad_kappa: [B, K, K, D]
    说明:
        - 带宽 h 使用 median heuristic，逐 batch 估计：h_b = median(dist^2) / (2*log(K+1))
        - 对角线不参与带宽估计，避免 0 影响
        - 数值稳定：h ≥ h_min
    """
    if x.dim() == 2:
        # 升维到 [1,K,D]
        x = x.unsqueeze(0)
        squeeze_out = True
    elif x.dim() == 3:
        squeeze_out = False
    else:
        raise ValueError(f"x must be [K,D] or [B,K,D], got shape {tuple(x.shape)}")

    B, K, D = x.shape
    device  = x.device
    dtype   = x.dtype

    # pairwise diffs: [B, K, K, D]
    diff = x.unsqueeze(2) - x.unsqueeze(1)
    # squared distances: [B, K, K]
    dist2 = (diff ** 2).sum(dim=-1)

    # ---- median heuristic per batch（排除对角线）----
    eye = torch.eye(K, device=device, dtype=torch.bool).unsqueeze(0)   # [B,K,K]
    # 为了取 median：把对角线位置用一个“无穷大替身”填充，防止被选中
    big = torch.full_like(dist2, float('inf'))
    dist2_no_diag = torch.where(eye, big, dist2)  # [B,K,K]

    # 如果 K 很小时可能存在全部为 inf 的极端情况：fallback 用原 dist2
    # 取每个 batch 的 median
    # 将 [B,K,K] reshape 为 [B, K*K] 再在 dim=1 取 median（忽略 inf 会自动挑有限值）
    flat = dist2_no_diag.view(B, -1)
    med = torch.nanmedian(flat, dim=1).values  # [B]
    # 若整行都是 inf，nanmedian 可能给 inf；再做一次兜底
    need_fallback = ~torch.isfinite(med)
    if need_fallback.any():
        med_fb = dist2.view(B, -1).median(dim=1).values
        med = torch.where(need_fallback, med_fb, med)

    # h = median / (2*log(K+1))
    denom = 2.0 * math.log(K + 1.0)
    h = med / denom
    h = torch.clamp(h, min=h_min)   # [B]

    # reshape 便于广播
    h_b = h.view(B, 1, 1)                       # [B,1,1]

    # ---- kernel & gradient ----
    # kappa[i,j] = exp(-||x_i-x_j||^2 / h)
    kappa = torch.exp(-dist2 / h_b)             # [B,K,K]

    # ∂k/∂x_i = -(2/h) * (x_i - x_j) * kappa
    grad_kappa = -(2.0 / h_b).unsqueeze(-1) * diff * kappa.unsqueeze(-1)  # [B,K,K,D]

    if squeeze_out:
        # 返回原来的 2D/3D 形状
        kappa      = kappa.squeeze(0)           # [K,K]
        grad_kappa = grad_kappa.squeeze(0)      # [K,K,D]

    return kappa, grad_kappa

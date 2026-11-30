# coding: utf-8
"""Lightweight in-training validation metrics (P0-2 of the v3 plan).

Computes SSIM / SF / SD / VIF on a small validation subset so model selection
follows the acceptance metrics instead of the training loss. VIF here is the
standard pixel-domain VIFP (Sheikh) — implementation-consistent across epochs,
which is what model selection needs (absolute agreement with the offline
toolbox is not required).
"""
import torch
import torch.nn.functional as F

from util import ssim as _ssim_loss  # returns 1 - SSIM


def _gray(x):
    if x.shape[1] == 1:
        return x
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _sf(g):
    dh = g[..., 1:, :] - g[..., :-1, :]
    dw = g[..., :, 1:] - g[..., :, :-1]
    return float(torch.sqrt((dh ** 2).mean() + (dw ** 2).mean()) * 255.0)


def _gauss_kernel(ks, sigma, device):
    ax = torch.arange(ks, dtype=torch.float32, device=device) - (ks - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = torch.outer(g, g)
    return (k / k.sum()).view(1, 1, ks, ks)


def _vifp(ref, dist):
    """Pixel-domain VIF on (1,1,H,W) tensors in [0,255]."""
    sigma_nsq = 2.0
    num = ref.new_zeros(())
    den = ref.new_zeros(())
    r, d = ref, dist
    for scale in range(1, 5):
        ks = 2 ** (4 - scale + 1) + 1
        k = _gauss_kernel(ks, ks / 5.0, ref.device)
        if scale > 1:
            r = F.conv2d(r, k, padding=ks // 2)[..., ::2, ::2]
            d = F.conv2d(d, k, padding=ks // 2)[..., ::2, ::2]
        mu1 = F.conv2d(r, k, padding=ks // 2)
        mu2 = F.conv2d(d, k, padding=ks // 2)
        sigma1_sq = (F.conv2d(r * r, k, padding=ks // 2) - mu1 * mu1).clamp_min(0)
        sigma2_sq = (F.conv2d(d * d, k, padding=ks // 2) - mu2 * mu2).clamp_min(0)
        sigma12 = F.conv2d(r * d, k, padding=ks // 2) - mu1 * mu2
        g = sigma12 / (sigma1_sq + 1e-10)
        sv_sq = sigma2_sq - g * sigma12
        g = torch.where(sigma1_sq < 1e-10, torch.zeros_like(g), g)
        sv_sq = torch.where(sigma1_sq < 1e-10, sigma2_sq, sv_sq)
        sigma1_sq = torch.where(sigma1_sq < 1e-10, torch.zeros_like(sigma1_sq), sigma1_sq)
        g = torch.where(sigma2_sq < 1e-10, torch.zeros_like(g), g)
        sv_sq = torch.where(sigma2_sq < 1e-10, torch.zeros_like(sv_sq), sv_sq)
        sv_sq = torch.where(g < 0, sigma2_sq, sv_sq)
        g = g.clamp_min(0)
        sv_sq = sv_sq.clamp_min(1e-10)
        num = num + torch.log10(1 + g * g * sigma1_sq / (sv_sq + sigma_nsq)).sum()
        den = den + torch.log10(1 + sigma1_sq / sigma_nsq).sum()
    return float(num / (den + 1e-10))


@torch.no_grad()
def quick_scores(fused, vi, ir):
    """fused/vi/ir: (1,C,H,W) in [0,1]. Returns dict of ssim/sf/sd/vif."""
    gf, gv, gi = _gray(fused), _gray(vi), _gray(ir)
    ssim_v = 0.5 * ((1.0 - float(_ssim_loss(gf, gv, window_size=11)))
                    + (1.0 - float(_ssim_loss(gf, gi, window_size=11))))
    vif_v = 0.5 * (_vifp(gv * 255.0, gf * 255.0) + _vifp(gi * 255.0, gf * 255.0))
    return {"ssim": ssim_v, "sf": _sf(gf), "sd": float(gf.std() * 255.0), "vif": vif_v}


# acceptance-line targets used to normalize the model-selection score
SCORE_TARGETS = {"ssim": 0.71, "sf": 13.7, "sd": 45.5, "vif": 1.12}


def selection_score(metrics):
    return sum(metrics[k] / t for k, t in SCORE_TARGETS.items())

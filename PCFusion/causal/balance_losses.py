# coding: utf-8
"""Stage-2 balance losses: direct pressure on SD (contrast) and SF/AG/EI
(local sharpness). All terms match the fused image's statistics to the MAX of
the two source images — the same "take the stronger source" principle as
GradientMaxLoss, so they raise contrast/texture without inventing content
(which would show up in Nabf).

Terms:
  contrast_ratio — local (window) std vs element-wise max of the sources
  sharp_ratio    — laplacian magnitude vs element-wise max of the sources
  global_ratio   — whole-image std vs per-image max of the sources, hinge
      (deficit only). Added after the R2 trial: with freq_decouple on, the
      local-std term could not hold global dynamic range (val SD trended DOWN
      — MSRS night scenes' flat dark regions dominate the local target), so SD
      gets its own definition, whole-image std, as the optimization target.

Enabled by default in train_pcfusion.py (--contrast_ratio 2.0 --sharp_ratio 1.0
--global_ratio 2.0); pass 0 to disable a term (see CausalFuse_再平衡方案_v2.md).
"""
import torch
import torch.nn.functional as F

from util import std1

_LAPLACIAN = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)


def _gray(x):
    if x.shape[1] == 1:
        return x
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _lap_mag(g):
    return F.conv2d(g, _LAPLACIAN.to(g.device), padding=1).abs()


def texture_balance_loss(vi, ir, fused, contrast_ratio=0.0, sharp_ratio=0.0,
                         global_ratio=0.0, global_scale=1.0):
    g_vi, g_ir, g_f = _gray(vi), _gray(ir), _gray(fused)
    loss = fused.new_zeros(())
    if contrast_ratio > 0:
        # local std of fused should reach the stronger source (drives SD/EN)
        target = torch.max(std1(g_vi), std1(g_ir)).detach()
        loss = loss + contrast_ratio * F.l1_loss(std1(g_f), target)
    if sharp_ratio > 0:
        # laplacian magnitude should reach the stronger source (drives SF/AG/EI)
        target = torch.max(_lap_mag(g_vi), _lap_mag(g_ir)).detach()
        loss = loss + sharp_ratio * F.l1_loss(_lap_mag(g_f), target)
    if global_ratio > 0:
        # whole-image std is SD's own definition; hinge so fusion may exceed
        # the target without being pulled back. global_scale > 1 sets the
        # target BEYOND source parity: R3 (90ep) showed a parity target stalls
        # SD at ~39.6 = the sources' own std level, while the baseline reaches
        # 47.9 by amplifying past the sources.
        std_f = g_f.flatten(1).std(dim=1)
        target = global_scale * torch.max(g_vi.flatten(1).std(dim=1),
                                          g_ir.flatten(1).std(dim=1)).detach()
        loss = loss + global_ratio * F.relu(target - std_f).mean()
    return loss

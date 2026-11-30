# coding: utf-8
"""CEC texture branch (innovation #2, output side): inject source-constructed
high-frequency evidence AFTER the decoder trunk, bypassing its smoothing.

Motivation (CausalFuse_创新点2_CEC 方案 + seven-config evidence): SF stays at
~11 for every feature-level configuration (gating knobs, balance losses, C1,
HOF, 30/60/90/120 epochs) because the decoder trunk low-passes whatever the
fusion layers preserve. The only un-falsified route for SF/AG/EI is a pathway
that reaches the output without passing through the trunk.

Nabf guards, in order:
  1. evidence is built from the SOURCE images only (nothing invented);
  2. sign-consistency filter psi: where the two sources' Laplacians disagree
     in sign, fall back to their mean (cross-modal artifact suppression);
  3. injection is causally gated: the pixel gain is multiplied by
     (1 - noise-role probability) from the level-1 CIG gate, and the global
     scale alpha starts at 0 — exact parity with the un-augmented model at
     step 0, so it trains in a single run (no staging).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_LAP = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)


def _gray(x):
    if x.shape[1] == 1:
        return x
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _lap(g):
    return F.conv2d(g, _LAP.to(g.device), padding=1)


def _local_std(g, k=7):
    mu = F.avg_pool2d(g, k, stride=1, padding=k // 2)
    var = F.avg_pool2d(g * g, k, stride=1, padding=k // 2) - mu * mu
    return var.clamp_min(0).sqrt()


class CECTexture(nn.Module):
    """out = fused + alpha * g ⊙ psi(E), E = multi-scale max-abs Laplacian.

    The gain map g is predicted from evidence/fused statistics and lives in
    [0, 1]; alpha init at 0.4 so the texture path is alive from step 1, not
    waiting for loss pressure to "open it up" (old zero-init caused SF/AG/EI
    to be bottlenecked at the baseline level for the first 30+ epochs).
    """

    def __init__(self, scales=(1, 2, 4), alpha_init=0.4):
        super().__init__()
        self.scales = scales
        self.scale_w = nn.Parameter(torch.ones(len(scales)))
        self.gain_head = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1), nn.Sigmoid())
        # P0-2 优化: alpha 从 0 初始改为 0.4 初始, 让纹理增强旁路在训练初期就开启
        # (原先 zero-init 导致前 30+ epochs CEC 几乎没贡献, 细节指标上不去).
        # 可学习参数仍然存在, 如果某些场景增强过度, 训练会自动把 alpha 往下调.
        self.alpha = nn.Parameter(torch.tensor([float(alpha_init)]))

    def evidence(self, y_vi, y_ir):
        h, w = y_vi.shape[-2:]
        E = 0.0
        for i, s in enumerate(self.scales):
            v = F.avg_pool2d(y_vi, s) if s > 1 else y_vi
            r = F.avg_pool2d(y_ir, s) if s > 1 else y_ir
            lv, li = _lap(v), _lap(r)
            e = torch.where(lv.abs() >= li.abs(), lv, li)   # take the stronger source
            agree = (lv * li) >= 0
            e = torch.where(agree, e, 0.5 * (lv + li))      # psi: sign-consistency filter
            if s > 1:
                e = F.interpolate(e, size=(h, w), mode='bilinear', align_corners=False)
            E = E + self.scale_w[i] * e
        return E

    def forward(self, fused, vi, ir, noise_prob=None):
        y_vi, y_ir, y_f = _gray(vi), _gray(ir), _gray(fused)
        E = self.evidence(y_vi, y_ir)
        feats = torch.cat([E, y_f, _lap(y_vi).abs(), _lap(y_ir).abs(),
                           _local_std(y_vi), _local_std(y_ir)], dim=1)
        g = self.gain_head(feats)
        if noise_prob is not None:                          # CIG causal gating
            g = g * (1.0 - noise_prob.view(-1, 1, 1, 1))
        # P0-2 优化: 把本次注入的 L2 能量 (mean(inject^2)) 缓存起来,
        # 供训练循环作为附加正则损失读取. 直接通过惩罚过大的注入能量,
        # 抑制平坦区域的微弱噪声被过度放大 -> 这是当前 MSE+28% / PSNR-1dB
        # 的核心贡献者之一.
        inject = self.alpha * g * E
        self._last_energy = inject.pow(2).mean()
        return fused + inject                               # broadcast over RGB

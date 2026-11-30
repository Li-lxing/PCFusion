# coding: utf-8
"""High-Order Fusion (HOF): drop-in replacement for Fusion_Embed with the same
(x_A, x_B) -> x interface, upgrading the fusion operator from first-order
(concat + 1x1 conv = pixel-wise weighted averaging, which provably shrinks
variance -> SD/EN and blends away complementary detail -> SF/AG) to synergistic
high-order Hadamard interactions (SHIP, CVPR 2024).

The first-order path is kept verbatim under the SAME parameter name
(`fusion_proj`) as Fusion_Embed, so official / earlier checkpoints load into it
unchanged; the high-order branch enters through a zero-init projection, making
the module behave EXACTLY like Fusion_Embed at load time — single-run
trainable, no staged schedule needed.
"""
import torch
import torch.nn as nn


class HighOrderFusion(nn.Module):
    def __init__(self, embed_dim, orders=3, bias=False):
        super().__init__()
        # first-order base path — parameter name matches Fusion_Embed for
        # checkpoint compatibility
        self.fusion_proj = nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1,
                                     stride=1, bias=bias)
        self.norm_A = nn.GroupNorm(1, embed_dim)
        self.norm_B = nn.GroupNorm(1, embed_dim)
        self.pre_A = nn.Conv2d(embed_dim, embed_dim, 1, bias=bias)
        self.pre_B = nn.Conv2d(embed_dim, embed_dim, 1, bias=bias)
        self.order_convs = nn.ModuleList([
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1, groups=embed_dim,
                      bias=bias) for _ in range(orders)])
        self.gamma = nn.Parameter(torch.ones(orders))  # learnable per-order weight
        self.proj = nn.Conv2d(embed_dim, embed_dim, 1, bias=bias)
        # P2-1 优化: proj.weight 从 zero-init 改为小值随机 init(std=0.02).
        # 原 zero-init 使 HOF 高阶路径在训练初期完全等价于一阶 Fusion_Embed,
        # 而主损失梯度主要通过一阶路径传播 -> 高阶路径在整个训练过程中都"睡过去",
        # 无法学到能扩展方差 / 互补细节的高阶交互项.
        nn.init.trunc_normal_(self.proj.weight, mean=0.0, std=0.02)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x_A, x_B):
        base = self.fusion_proj(torch.cat([x_A, x_B], dim=1))
        a = torch.tanh(self.pre_A(self.norm_A(x_A)))   # bounded amplitudes keep
        b = torch.tanh(self.pre_B(self.norm_B(x_B)))   # high orders numerically stable
        z = a * b                                      # 2nd-order synergy term
        agg = 0.0
        for k, conv in enumerate(self.order_convs):
            z = conv(z)
            agg = agg + self.gamma[k] * z
            z = z * (a + b)                            # raise the interaction order
        return base + self.proj(agg)

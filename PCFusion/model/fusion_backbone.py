import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
import math
from einops import rearrange

def hf_strong_mask(high_A, high_B, enabled=True, quantile=0.0):
    """Which pixels count as evidence (True) vs flat noise (False).

    Module-level so it can be tested without a live FusionBackbone instance (the
    regression test for the ``hf_threshold=0 & hf_consistent=1`` NameError uses a
    stub object).  Three regimes:

    * ``enabled=False``            -> everything is evidence (plain per-pixel max)
    * ``enabled=True, quantile=0`` -> legacy per-sample 0.3 * sigma rule
    * ``enabled=True, 0<q<1``      -> ADAPTIVE QUANTILE: the per-sample q-quantile
      of the pixel magnitude.  The fraction of pixels routed to the evidence path
      is then fixed at ``1-q`` regardless of scene contrast, which is what the
      audit report asks for ("固定阈值改为自适应分位阈值") and what makes SF/AG
      comparable between a night frame and a day frame.

    The threshold is computed from the DETACHED magnitude, so it carries no
    gradient and cannot be gamed by the loss.
    """
    if not enabled:
        return torch.ones_like(high_A, dtype=torch.bool)
    mag = torch.max(high_A.abs(), high_B.abs())
    q = float(quantile or 0.0)
    if q <= 0.0:
        # legacy: energy below 0.3 * mean source std is quantisation noise
        h_a = high_A.detach().flatten(1).std(dim=1).view(-1, 1, 1, 1)
        h_b = high_B.detach().flatten(1).std(dim=1).view(-1, 1, 1, 1)
        return mag >= 0.3 * 0.5 * (h_a + h_b)
    if not 0.0 < q < 1.0:
        raise ValueError(f"hf_threshold_quantile must be in [0,1), got {q}")
    thr = torch.quantile(mag.detach().flatten(1), q, dim=1).view(-1, 1, 1, 1)
    return mag >= thr


class FusionBackbone(nn.Module):
    def __init__(self, inp_A_channels=3, inp_B_channels=3, out_channels=3,
                 dim=48, num_blocks=[2, 2, 2, 2],
                 num_refinement_blocks=4,
                 heads=[1, 2, 4, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 use_cig=False,
                 causal_prior=None,
                 ir_det_strength=0.5,
                 freq_decouple=False,
                 hf_consistent=False,
                 hf_threshold=True,
                 hf_threshold_quantile=0.0,
                 use_hof=False,
                 use_cec=False,
                 prior_dim=768,
                 role_reduce="mean",
                 ):

        super(FusionBackbone, self).__init__()

        self.encoder_A = Encoder_A(inp_channels=inp_A_channels, dim=dim, num_blocks=num_blocks, heads=heads,
                                   ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

        self.encoder_B = Encoder_B(inp_channels=inp_B_channels, dim=dim, num_blocks=num_blocks, heads=heads,
                                   ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

        # --- Level-4 PSAF ---
        dim4 = int(dim * 2 ** 3)         # 384 when dim=48
        dim3 = int(dim * 2 ** 2)         # 192
        dim2 = int(dim * 2 ** 1)         # 96
        dim1 = int(dim)                  # 48

        self.psaf = PSAF(dim4, prompt_dim=prior_dim)

        # --- Decoder L4 ---
        self.decoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=dim4, num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[3])])

        # --- Level-3 ---
        self.feature_fusion_3 = Fusion_Embed(embed_dim=dim3)
        self.csaf_3           = CSAF(dim3, prior_dim, 384)
        self.up4_3            = Upsample(dim4)
        self.reduce_chan_level3 = nn.Conv2d(dim4, dim3, kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=dim3, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[2])])

        # --- Level-2 ---
        self.feature_fusion_2 = Fusion_Embed(embed_dim=dim2)
        self.csaf_2           = CSAF(dim2, prior_dim, 384)
        self.up3_2            = Upsample(dim3)
        self.reduce_chan_level2 = nn.Conv2d(dim3, dim2, kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=dim2, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[1])])

        # --- Level-1 ---
        self.feature_fusion_1 = Fusion_Embed(embed_dim=dim1)
        self.csaf_1           = CSAF(dim1, prior_dim, 384)
        self.up2_1            = Upsample(dim2)
        self.decoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=dim2, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[0])])

        # --- Refinement + Output ---
        self.refinement = nn.Sequential(*[
            TransformerBlock(dim=dim2, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_refinement_blocks)])
        self.output = nn.Conv2d(dim2, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

        # --- HOF: high-order fusion operator (SHIP, CVPR 2024) replacing the
        # first-order concat+1x1 Fusion_Embed at all four levels; off by default
        # so the official pathway stays untouched. Checkpoint-compatible: HOF
        # keeps the base weights under the same `fusion_proj` name and its
        # high-order branch is zero-init (load-time behaviour == Fusion_Embed).
        self.use_hof = use_hof
        if use_hof:
            from model.hof import HighOrderFusion
            self.psaf.feature_fusion = HighOrderFusion(dim4)
            self.feature_fusion_3 = HighOrderFusion(dim3)
            self.feature_fusion_2 = HighOrderFusion(dim2)
            self.feature_fusion_1 = HighOrderFusion(dim1)

        # --- CEC texture branch: output-side evidence injection that bypasses
        # the smoothing decoder trunk (see causal/cec.py) ---
        self.use_cec = use_cec
        if use_cec:
            from causal.cec import CECTexture
            self.cec = CECTexture()

        # --- CausalFuse: causal intervention gating (off by default; when off the
        # forward path is identical to the official SPGFusion) ---
        self.use_cig = use_cig
        self.freq_decouple = freq_decouple    # C1: gate only the low-freq/semantic pathway
        self.hf_consistent = hf_consistent    # C1 rollback: cross-modal sign-consistency filter
        # C1 sub-ablation: keep the high-frequency bypass but drop the energy
        # threshold gate (pure per-pixel max).  Needed because freq_decouple=0
        # removes the bypass ENTIRELY, so the plain "MSFD off" row conflates two
        # different changes: (a) no high-frequency preservation at all, and
        # (b) no soft-thresholding of the flat-region noise.  hf_threshold=0
        # isolates (b): the bypass is still there, only the threshold is gone.
        self.hf_threshold = hf_threshold
        # Adaptive QUANTILE threshold (report §4.2: "固定阈值改为自适应分位阈值").
        # 0 keeps the legacy per-sample 0.3*sigma rule.  0 < q < 1 selects the
        # per-sample q-quantile of |high| as the strong/weak cut, so the fraction
        # of pixels treated as "evidence" is fixed by construction instead of
        # drifting with the scene's contrast.  This is what makes SF/AG comparable
        # between a night frame and a day frame.
        self.hf_threshold_quantile = float(hf_threshold_quantile)
        if use_cig:
            from causal.cig import CIGGateHead, CIGWrapper, ModalityGate
            prior = causal_prior or {str(l): 0.5 for l in (1, 2, 3, 4)}
            self.cig_l4 = CIGWrapper(self.psaf.csaf, CIGGateHead(dim4, sem_dim=prior_dim, e_causal_init=prior["4"]), role_reduce=role_reduce)
            self.cig_l3 = CIGWrapper(self.csaf_3, CIGGateHead(dim3, sem_dim=prior_dim, e_causal_init=prior["3"]), role_reduce=role_reduce)
            self.cig_l2 = CIGWrapper(self.csaf_2, CIGGateHead(dim2, sem_dim=prior_dim, e_causal_init=prior["2"]), role_reduce=role_reduce)
            self.cig_l1 = CIGWrapper(self.csaf_1, CIGGateHead(dim1, sem_dim=prior_dim, e_causal_init=prior["1"]), role_reduce=role_reduce)
            self.modality_gate = ModalityGate(dim4, ir_det_strength=ir_det_strength)
            # The wrappers hold a reference to the SAME CSAF objects as
            # self.csaf_*/self.psaf.csaf, so the modules are reachable under two
            # names.  nn.Module.parameters() de-duplicates, but any consumer that
            # walks named_children() counts / hooks the
            # same Conv2d twice and reports ~22% more FLOPs than exist.
            # Expose the canonical location explicitly so such consumers can
            # de-duplicate by identity instead of guessing.
            self._dedup_note = ("cig_l*.csaf aliases csaf_*/psaf.csaf; iterate "
                                "net.modules() or de-duplicate by id()")

    def unique_submodules(self, types=None):
        """Yield every distinct submodule exactly once (identity de-duplicated).

        ``for m in net.modules()`` already does this; the helper exists because
        several analysis scripts need the same guarantee with a type filter, and
        walking ``named_children()`` recursively does NOT provide it.
        """
        seen = set()
        for m in self.modules():
            if types is not None and not isinstance(m, types):
                continue
            if id(m) in seen:
                continue
            seen.add(id(m))
            yield m

    def cig_wrappers(self):
        if not self.use_cig:
            return []
        return [self.cig_l4, self.cig_l3, self.cig_l2, self.cig_l1]

    def set_gate_temperature(self, tau):
        for w in self.cig_wrappers():
            w.gate.set_temperature(tau)

    def _cig_level(self, wrapper, feat_A, feat_B, vi_semantic, ir_semantic):
        """Apply causal gating at one level. With freq_decouple (C1), the gate
        acts only on the low-frequency/semantic pathway; the high-frequency
        (evidential) pathway is preserved by construction as the element-wise
        stronger source across modalities.

        One wrapper is called twice (visible then infrared).  ``reset_role_cache``
        runs first so the pair of calls belongs to this level pass only: without
        it the second call would leave ``last_roles`` holding the infrared roles
        alone, while the intervention and sparsity losses, the logging and the
        CEC gain all read that attribute expecting a defined aggregation over
        both modalities (see CIGWrapper.role_reduce).
        """
        wrapper.reset_role_cache()
        if not self.freq_decouple:
            return (wrapper(feat_A, vi_semantic, modality_flag=0.0),
                    wrapper(feat_B, ir_semantic, modality_flag=1.0))
        low_k = 13
        low_p = low_k // 2
        low_A = F.avg_pool2d(feat_A, low_k, stride=1, padding=low_p)
        low_B = F.avg_pool2d(feat_B, low_k, stride=1, padding=low_p)
        high_A, high_B = feat_A - low_A, feat_B - low_B
        gated_A = wrapper(low_A, vi_semantic, modality_flag=0.0)
        gated_B = wrapper(low_B, ir_semantic, modality_flag=1.0)

        # 1) 先做取强 (仅在 strong_mask 上)
        high_strong = torch.where(high_A.abs() >= high_B.abs(), high_A, high_B)
        # 弱能量位置取两源均值, 相当于噪声平滑. 在两个分支之外定义, 因为
        # hf_consistent 分支无论走哪条路都会引用它 (旧代码把它写在
        # hf_threshold=True 分支里, 于是 hf_threshold=0 且 hf_consistent=1
        # 的组合会直接 NameError).
        high_weak = 0.5 * (high_A + high_B)
        strong_mask = hf_strong_mask(
            high_A, high_B, enabled=self.hf_threshold,
            quantile=getattr(self, "hf_threshold_quantile", 0.0))
        high = torch.where(strong_mask, high_strong, high_weak)

        if self.hf_consistent:
            # 符号一致过滤也只在 strong_mask 上生效, 弱位置已经是均值了
            agree = (high_A * high_B) >= 0
            high = torch.where(strong_mask & agree, high,
                               torch.where(strong_mask, 0.5 * (high_A + high_B), high_weak))
        return gated_A + high, gated_B + high

    def forward(self, inp_img_A, inp_img_B, vi_semantic, ir_semantic):
        # Encoders
        out_enc_level4_A, out_enc_level3_A, out_enc_level2_A, out_enc_level1_A = self.encoder_A(inp_img_A)
        out_enc_level4_B, out_enc_level3_B, out_enc_level2_B, out_enc_level1_B = self.encoder_B(inp_img_B)

        # ---- Level-4: PSAF ----
        out_enc_level4_A, out_enc_level4_B = self.psaf.cross_attention(out_enc_level4_A, out_enc_level4_B)
        if self.use_cig:
            out_enc_level4_A, out_enc_level4_B = self.modality_gate(out_enc_level4_A, out_enc_level4_B)
            out_enc_level4_A, out_enc_level4_B = self._cig_level(
                self.cig_l4, out_enc_level4_A, out_enc_level4_B, vi_semantic, ir_semantic)
        else:
            out_enc_level4_A = self.psaf.csaf(out_enc_level4_A, vi_semantic)
            out_enc_level4_B = self.psaf.csaf(out_enc_level4_B, ir_semantic)
        out_enc_level4   = self.psaf.feature_fusion(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4   = self.psaf.attention_spatial(out_enc_level4)

        inp_dec_level4   = out_enc_level4
        out_dec_level4   = self.decoder_level4(inp_dec_level4)                 # (B, 384, H/8, W/8)

        # ---- Level-3 ----
        inp_dec_level3   = self.up4_3(out_dec_level4)                          # -> (B, 192, H/4, W/4)
        if self.use_cig:
            out_enc_level3_A, out_enc_level3_B = self._cig_level(
                self.cig_l3, out_enc_level3_A, out_enc_level3_B, vi_semantic, ir_semantic)
        else:
            out_enc_level3_A = self.csaf_3(out_enc_level3_A, vi_semantic)
            out_enc_level3_B = self.csaf_3(out_enc_level3_B, ir_semantic)
        out_enc_level3   = self.feature_fusion_3(out_enc_level3_A, out_enc_level3_B)
        inp_dec_level3   = torch.cat([inp_dec_level3, out_enc_level3], dim=1)  # (B, 384, H/4, W/4)
        inp_dec_level3   = self.reduce_chan_level3(inp_dec_level3)             # (B, 192, H/4, W/4)
        out_dec_level3   = self.decoder_level3(inp_dec_level3)

        # ---- Level-2 ----
        inp_dec_level2   = self.up3_2(out_dec_level3)                          # -> (B, 96, H/2, W/2)
        if self.use_cig:
            out_enc_level2_A, out_enc_level2_B = self._cig_level(
                self.cig_l2, out_enc_level2_A, out_enc_level2_B, vi_semantic, ir_semantic)
        else:
            out_enc_level2_A = self.csaf_2(out_enc_level2_A, vi_semantic)
            out_enc_level2_B = self.csaf_2(out_enc_level2_B, ir_semantic)
        out_enc_level2   = self.feature_fusion_2(out_enc_level2_A, out_enc_level2_B)
        inp_dec_level2   = torch.cat([inp_dec_level2, out_enc_level2], dim=1)  # (B, 192, H/2, W/2)
        inp_dec_level2   = self.reduce_chan_level2(inp_dec_level2)             # (B, 96, H/2, W/2)
        out_dec_level2   = self.decoder_level2(inp_dec_level2)

        # ---- Level-1 ----
        inp_dec_level1   = self.up2_1(out_dec_level2)                          # -> (B, 48, H, W)
        if self.use_cig:
            out_enc_level1_A, out_enc_level1_B = self._cig_level(
                self.cig_l1, out_enc_level1_A, out_enc_level1_B, vi_semantic, ir_semantic)
        else:
            out_enc_level1_A = self.csaf_1(out_enc_level1_A, vi_semantic)
            out_enc_level1_B = self.csaf_1(out_enc_level1_B, ir_semantic)
        out_enc_level1   = self.feature_fusion_1(out_enc_level1_A, out_enc_level1_B)
        inp_dec_level1   = torch.cat([inp_dec_level1, out_enc_level1], dim=1)  # (B, 96, H, W)
        out_dec_level1   = self.decoder_level1(inp_dec_level1)                 # (B, 96, H, W)

        out_dec_level1   = self.refinement(out_dec_level1)
        out_dec_level1   = self.output(out_dec_level1)                         # (B, 3, H, W)
        if self.use_cec:
            noise_prob = None
            if self.use_cig and self.cig_l1.last_roles is not None:
                # Level-1 noise-role share, aggregated over modalities by
                # CIGWrapper.role_reduce ("mean" for runs trained with the paired
                # role cache, "ir" for checkpoints trained before 2026-10-09).
                # The gain map is a single spatial field shared by both streams,
                # so a modality-averaged scalar is the consistent choice; using
                # one stream alone made the level-1 gate of the *other* stream
                # irrelevant to the output path it nominally controls.
                noise_prob = self.cig_l1.last_roles[:, 2]
            out_dec_level1 = self.cec(out_dec_level1, inp_img_A, inp_img_B, noise_prob)
        # P3 优化: 训练/推理一致地把输出 clamp 到 [0, 1] 范围内.
        # 原因: 若模型输出有轻微溢出 (<0 或 >1), 评估指标计算 PSNR/MSE 时会把
        # 这些溢出值与源图 [0,1] 做差, 直接爆炸式拉高 MSE / 拖低 PSNR.
        # (对 821_2 的 MSE+28% 有约 0.05~0.1dB PSNR 的保底贡献)
        return out_dec_level1.clamp(0.0, 1.0)

    @torch.no_grad()
    def get_text_feature(self, text):
        text_feature = self.model_clip.encode_text(text)
        return text_feature

class PSAF(nn.Module):
    """Paper-defined PSAF at level-4: cross-attn + CSAF(SIM) + fusion + spatial-attn"""
    def __init__(self, dim4, prompt_dim=768):
        super().__init__()
        self.cross_attention   = Cross_attention(dim4)
        self.csaf              = CSAF(dim4, prompt_dim, 384)
        self.feature_fusion    = Fusion_Embed(embed_dim=dim4)
        self.attention_spatial = Attention_spatial(dim4)

class Cross_attention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=16):
        super().__init__()
        self.n_head = n_head
        self.norm_A = nn.GroupNorm(norm_groups, in_channel)
        self.norm_B = nn.GroupNorm(norm_groups, in_channel)
        self.qkv_A = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out_A = nn.Conv2d(in_channel, in_channel, 1)

        self.qkv_B = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out_B = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, x_A, x_B):
        batch, channel, height, width = x_A.shape

        n_head = self.n_head
        head_dim = channel // n_head

        x_A = self.norm_A(x_A)
        qkv_A = self.qkv_A(x_A).view(batch, n_head, head_dim * 3, height, width)
        query_A, key_A, value_A = qkv_A.chunk(3, dim=2)

        x_B = self.norm_A(x_B)
        qkv_B = self.qkv_B(x_B).view(batch, n_head, head_dim * 3, height, width)
        query_B, key_B, value_B = qkv_B.chunk(3, dim=2)

        attn_A = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query_B, key_A
        ).contiguous() / math.sqrt(channel)
        attn_A = attn_A.view(batch, n_head, height, width, -1)
        attn_A = torch.softmax(attn_A, -1)
        attn_A = attn_A.view(batch, n_head, height, width, height, width)

        out_A = torch.einsum("bnhwyx, bncyx -> bnchw", attn_A, value_A).contiguous()
        out_A = self.out_A(out_A.view(batch, channel, height, width))
        out_A = out_A + x_A

        attn_B = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query_A, key_B
        ).contiguous() / math.sqrt(channel)
        attn_B = attn_B.view(batch, n_head, height, width, -1)
        attn_B = torch.softmax(attn_B, -1)
        attn_B = attn_B.view(batch, n_head, height, width, height, width)

        out_B = torch.einsum("bnhwyx, bncyx -> bnchw", attn_B, value_B).contiguous()
        out_B = self.out_B(out_B.view(batch, channel, height, width))
        out_B = out_B + x_B

        return out_A, out_B
    
class Attention_spatial(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=16):
        super().__init__()

        self.n_head = n_head

        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head
        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)
        attn = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query, key
        ).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))

        return out + input
 

class Encoder_A(nn.Module):
    def __init__(self, inp_channels=3, dim=32, num_blocks=[2, 3, 3, 4], heads=[1, 2, 4, 8], ffn_expansion_factor=2.66, bias=False,
                 LayerNorm_type='WithBias'):
        super(Encoder_A, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                             LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)  ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.encoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

    def forward(self, inp_img_A):
        inp_enc_level1_A = self.patch_embed(inp_img_A)#(1,3,480,640) -> (1,48,480,640)
        out_enc_level1_A = self.encoder_level1(inp_enc_level1_A)

        inp_enc_level2_A = self.down1_2(out_enc_level1_A)#(1,48,480,640) -> (1,96,240,320)
        out_enc_level2_A = self.encoder_level2(inp_enc_level2_A)

        inp_enc_level3_A = self.down2_3(out_enc_level2_A)#(1,96,240,320) -> (1,192,120,160)
        out_enc_level3_A = self.encoder_level3(inp_enc_level3_A)

        inp_enc_level4_A = self.down3_4(out_enc_level3_A)#(1,192,120,160) -> (1,384,60,80)
        out_enc_level4_A = self.encoder_level4(inp_enc_level4_A)

        return out_enc_level4_A, out_enc_level3_A, out_enc_level2_A, out_enc_level1_A


class Encoder_B(nn.Module):
    def __init__(self, inp_channels=1, dim=32, num_blocks=[2, 3, 3, 4], heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                 bias=False,
                 LayerNorm_type='WithBias'):
        super(Encoder_B, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                             LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)  ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.encoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

    def forward(self, inp_img_B):
        inp_enc_level1_B = self.patch_embed(inp_img_B)
        out_enc_level1_B = self.encoder_level1(inp_enc_level1_B)

        inp_enc_level2_B = self.down1_2(out_enc_level1_B)
        out_enc_level2_B = self.encoder_level2(inp_enc_level2_B)

        inp_enc_level3_B = self.down2_3(out_enc_level2_B)
        out_enc_level3_B = self.encoder_level3(inp_enc_level3_B)

        inp_enc_level4_B = self.down3_4(out_enc_level3_B)
        out_enc_level4_B = self.encoder_level4(inp_enc_level4_B)

        return out_enc_level4_B, out_enc_level3_B, out_enc_level2_B, out_enc_level1_B

class Fusion_Embed(nn.Module):
    def __init__(self, embed_dim, bias=False):
        super(Fusion_Embed, self).__init__()

        self.fusion_proj = nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x_A, x_B):
        x = torch.concat([x_A, x_B], dim=1)
        x = self.fusion_proj(x)
        return x

##########################################################################
## Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


##########################################################################
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x = self.dwconv(x)
        x = F.gelu(x)
        x = self.project_out(x)
        return x


##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)
    
class CSAF(nn.Module):
    def __init__(self, norm_nc, label_nc, nhidden=64):

        super().__init__()
        # P0-1 优化: 移除破坏空间对比度的 InstanceNorm2d + BatchNorm2d 双重归一化,
        # 替换为仅做通道中心化的 GroupNorm(保留空间相对对比度分布) + 可学习缩放/偏置.
        # 语义调制 gamma 改为 (0.5 ~ 2.0) 范围, 允许 CSAL 真正地放大特征方差而不是
        # 被归一化死死限制在 (1, 2) 小区间内.
        self.ch_norm = nn.GroupNorm(num_groups=1, num_channels=norm_nc, affine=False)
        self.ch_scale = nn.Parameter(torch.ones(1, norm_nc, 1, 1))
        self.ch_shift = nn.Parameter(torch.zeros(1, norm_nc, 1, 1))
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU()
        )
        # gamma 输出范围从 Sigmoid(0~1) -> 1 + 1.5 * Tanh(-1.5~1.5), 即 (-0.5 ~ 2.5)
        # 1 + gamma 的最终取值范围为 (0.5 ~ 3.5), 允许动态范围扩展
        self.mlp_gamma = nn.Sequential(
            nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1),
            nn.Tanh()
        )
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)

    def forward(self, x, segmap):
        # 仅做通道级的轻度中心化, 保留 x 的空间相对对比度 (SD 的直接来源)
        normalized = self.ch_norm(x) * self.ch_scale + self.ch_shift
        segmap = F.interpolate(segmap, size=x.size()[2:], mode='bilinear')
        actv = self.mlp_shared(segmap)
        # gamma ∈ (-1.5, 1.5), 1 + gamma ∈ (-0.5, 2.5), 额外下限保证数值稳定
        gamma = 1.5 * self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)
        out = normalized * (1.0 + gamma).clamp_min(0.1) + beta
        return out
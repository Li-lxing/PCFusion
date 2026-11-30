# coding: utf-8
"""PPR (association rung): analytic physical imaging prior, 16 channels.

WHAT THIS IS, AND WHAT IT IS NOT
--------------------------------
This module computes a fixed, closed-form function of the source image:
``Pi = phi(I)``.  It has **no parameters** (``state_dict()`` is empty), **no
pretrained weights**, and **no stochasticity**, so training and inference evaluate
the identical function.

It is *not* a recovery of radiance, temperature or scene illumination.  The
channels are imaging-mechanism-inspired *statistics*: observable proxies, not
physical quantities.  In particular, this prior is **not** claimed to be
"causally upstream" of a semantic prior.  Both the DINO/CLIP semantic map and
this analytic map are deterministic-ish descendants of the same source images:

    semantic prior   S_hat = f_est(I; theta(D))     depends on corpus D + encoder
    analytic prior   Pi    = phi(I)                 depends on I only

The design question the paper acts on is therefore *what the injected quantity
depends on and what it costs* — not which one is "upstream".  Removing the
encoder removes the corpus's inductive bias and the runtime cost of a ViT/CLIP
forward; it does not, and is not claimed to, perform a backdoor adjustment or
d-separation of a specified confounding path.  That stronger claim was withdrawn
from the manuscript (see PCFusion.tex header note); the earlier docstring here
still asserted it and is corrected above.

CHANNELS (16, all zero-parameter, deterministic)
------------------------------------------------
    [ 0- 2] illumination      multiscale blur k in {15, 31, 63}
    [ 3- 5] local contrast    multiscale local std k in {5, 11, 21}
    [ 6- 8] texture density   multiscale mean |Laplacian| k in {3, 7, 15}
    [ 9-12] directional grad  |Gx|, |Gy|, |G45|, |G135| (Sobel)
    [13   ] intensity salience  sigmoid-normalised luminance
    [14   ] bright channel      local max (over-exposed sky)
    [15   ] dark channel        local min (shadowed vehicles)

Every channel except the sigmoid salience is normalised by its own per-image
maximum, so each channel lies in [0, 1] and is comparable across images.

ABLATION / FORGERY HOOKS (report §4.1)
--------------------------------------
``PhysicalPrior(mode=...)`` implements the three controls the audit report asks
for, so a single training flag can produce each cell:

    "normal"   the prior as defined above
    "shuffle"  each channel spatially permuted with a SEEDED per-image permutation
               (keeps every marginal distribution exactly, destroys all spatial
               alignment with the image -> tests whether the *content* matters,
               not just the channel statistics)
    "noise"    matched-scale Gaussian noise: per channel, resample from
               N(mean, std) estimated on that image, then clamp to the image's own
               [min, max] for that channel -> keeps first two moments, destroys
               the structure
    "zero"     all channels zero (the do(Pi = empty) intervention, also used by
               the intervention-consistency loss)
    "drop:<i>" zero a single channel index i (leave-one-dimension-out)

``channels`` selects a subset (used for the grouped ablation:
illumination / contrast / texture / gradient / salience).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_LAP = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)
_SOB_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
_SOB_Y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
# 45 度 / 135 度方向 Sobel
_SOB_D1 = torch.tensor([[ 0.,  1.,  2.], [-1.,  0.,  1.], [-2., -1.,  0.]]).view(1, 1, 3, 3)
_SOB_D2 = torch.tensor([[-2., -1.,  0.], [-1.,  0.,  1.], [ 0.,  1.,  2.]]).view(1, 1, 3, 3)


def _gray(x):
    if x.shape[1] == 1:
        return x
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _norm_max(x, eps=1e-6):
    return x / (x.amax(dim=(2, 3), keepdim=True) + eps)


class PhysicalPrior(nn.Module):
    """16-channel analytic imaging prior.  Zero parameters, deterministic."""

    PRIOR_DIM = 16

    # channel index -> (name, group).  Groups are the unit of the grouped
    # ablation; they are low-correlation blocks, unlike individual channels
    # inside the illumination / contrast / texture triples (r > 0.95 there).
    CHANNEL_NAMES = [
        "illum_k15", "illum_k31", "illum_k63",
        "contrast_k5", "contrast_k11", "contrast_k21",
        "texture_k3", "texture_k7", "texture_k15",
        "grad_Gx", "grad_Gy", "grad_G45", "grad_G135",
        "intensity_sal", "bright_channel", "dark_channel",
    ]
    CHANNEL_GROUPS = {
        "illumination": [0, 1, 2],
        "contrast": [3, 4, 5],
        "texture": [6, 7, 8],
        "gradient": [9, 10, 11, 12],
        "salience": [13, 14, 15],
    }
    MODES = ("normal", "shuffle", "noise", "zero")

    def __init__(self, mode="normal", channels=None, seed=None):
        """
        Args:
            mode:     "normal" | "shuffle" | "noise" | "zero" | "drop:<i>"
            channels: iterable of channel indices to *keep* (None = all 16).
                      Dropped channels are emitted as zeros so the tensor shape
                      stays (B, 16, H, W) and CSAF needs no rebuild.
            seed:     seed for the shuffle / noise modes.  Fixed seed makes the
                      control reproducible run-to-run; the shuffle is then the
                      SAME permutation for every image, which is the strictest
                      version (a per-image permutation would partly average out).
        """
        super().__init__()
        self.illum_scales = (15, 31, 63)
        self.contrast_scales = (5, 11, 21)
        self.texture_scales = (3, 7, 15)
        self.bd_k = 11  # bright/dark channel 核大小

        mode = str(mode or "normal").lower()
        self.drop_channel = None
        if mode.startswith("drop"):
            _, _, idx = mode.partition(":")
            self.drop_channel = int(idx)
            mode = "normal"
            self._zero_dropped = True
        else:
            self._zero_dropped = False
        if mode not in self.MODES:
            raise ValueError(f"PhysicalPrior mode {mode!r} not in {self.MODES} (+ drop:<i>)")
        self.mode = mode
        self.keep = None if channels is None else sorted({int(c) for c in channels})
        if self.keep is not None:
            for c in self.keep:
                if not 0 <= c < self.PRIOR_DIM:
                    raise ValueError(f"prior channel {c} out of range 0..{self.PRIOR_DIM - 1}")
        self._seed = None if seed is None else int(seed)
        self._gen = None if seed is None else torch.Generator().manual_seed(int(seed))

    # ------------------------------------------------------------------ utils
    def _gen_for(self, ref):
        """A generator on ``ref``'s device that restarts from the stored seed.

        ``torch.Generator.seed()`` returns the seed of the NEXT draw, so it must
        never be used to re-seed: that would make the control different on every
        forward.  The seed is stored once and re-applied.
        """
        if self._seed is None:
            return None
        if self._gen is not None and self._gen.device == ref.device:
            self._gen.manual_seed(self._seed)
            return self._gen
        return torch.Generator(device=ref.device).manual_seed(self._seed)

    def _shuffle(self, out):
        """Seeded spatial permutation per channel (marginals preserved exactly).

        Identical permutation across the batch so the control is one fixed
        re-wiring of the prior map, not a per-sample average that partly washes
        out.
        """
        b, c, h, w = out.shape
        flat = out.flatten(2)                                  # (B,C,HW)
        key = torch.rand((c, h * w), generator=self._gen_for(out), device=out.device,
                         dtype=out.dtype)
        perm = torch.argsort(key, dim=1)                       # (C,HW) shared over batch
        return torch.gather(flat, 2, perm.unsqueeze(0).expand(b, c, -1)).view(b, c, h, w)

    def _noise(self, out):
        """Matched-moment Gaussian noise, clamped to each channel's own range."""
        mu = out.mean(dim=(2, 3), keepdim=True)
        sd = out.std(dim=(2, 3), keepdim=True)
        g = torch.randn(out.shape, generator=self._gen_for(out), device=out.device,
                        dtype=out.dtype)
        return (mu + sd * g).clamp(0.0, 1.0)

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, img):
        y = _gray(img.clamp(0, 1))
        eps = 1e-6
        dev = y.device
        chans = []

        # [0,1,2] illumination 三尺度
        for k in self.illum_scales:
            chans.append(F.avg_pool2d(y, k, stride=1, padding=k // 2))

        # [3,4,5] local contrast 三尺度 (局部std, max归一)
        for k in self.contrast_scales:
            mu = F.avg_pool2d(y, k, stride=1, padding=k // 2)
            var = F.avg_pool2d(y * y, k, stride=1, padding=k // 2) - mu * mu
            std = var.clamp_min(0).sqrt()
            chans.append(_norm_max(std, eps))

        # [6,7,8] texture density 三尺度 (|Laplacian| 平滑后 max 归一)
        lap = F.conv2d(y, _LAP.to(dev), padding=1).abs()
        for k in self.texture_scales:
            t = F.avg_pool2d(lap, k, stride=1, padding=k // 2)
            chans.append(_norm_max(t, eps))

        # [9,10,11,12] 四方向梯度
        gx = F.conv2d(y, _SOB_X.to(dev), padding=1).abs()
        gy = F.conv2d(y, _SOB_Y.to(dev), padding=1).abs()
        gd1 = F.conv2d(y, _SOB_D1.to(dev), padding=1).abs()
        gd2 = F.conv2d(y, _SOB_D2.to(dev), padding=1).abs()
        chans += [_norm_max(gx, eps), _norm_max(gy, eps),
                  _norm_max(gd1, eps), _norm_max(gd2, eps)]

        # [13] intensity salience
        std = y.flatten(1).std(dim=1).view(-1, 1, 1, 1)
        sal = torch.sigmoid((y - y.mean(dim=(2, 3), keepdim=True)) / (std + eps))
        chans.append(sal)

        # [14] bright-channel salience (局部 max)
        bc = F.max_pool2d(y, self.bd_k, stride=1, padding=self.bd_k // 2)
        chans.append(_norm_max(bc, eps))

        # [15] dark-channel salience (局部 min)
        dc = -F.max_pool2d(-y, self.bd_k, stride=1, padding=self.bd_k // 2)
        chans.append(_norm_max(dc, eps))

        out = torch.cat(chans, dim=1)
        assert out.shape[1] == self.PRIOR_DIM, \
            f"PhysicalPrior dim mismatch: got {out.shape[1]} expect {self.PRIOR_DIM}"

        # ---- controls (report §4.1: forgery test / per-dimension ablation) ----
        if self.mode == "zero":
            return torch.zeros_like(out)
        if self.mode == "shuffle":
            out = self._shuffle(out)
        elif self.mode == "noise":
            out = self._noise(out)

        if self.keep is not None or self._zero_dropped:
            mask = torch.zeros(self.PRIOR_DIM, 1, 1, device=out.device, dtype=out.dtype)
            keep = self.keep if self.keep is not None else list(range(self.PRIOR_DIM))
            for c in keep:
                mask[c] = 1.0
            if self._zero_dropped:
                mask[self.drop_channel] = 0.0
            out = out * mask
        return out


def build_prior(mode="normal", channels=None, seed=None):
    """Convenience factory used by the training / evaluation entry points."""
    return PhysicalPrior(mode=mode, channels=channels, seed=seed)

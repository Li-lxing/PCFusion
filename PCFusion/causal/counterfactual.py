# coding: utf-8
"""Counterfactual robustness: sensor degradation simulator + intervention losses.

All degradations act on input images -> model-agnostic. Losses operate in
output/feature space (NOT pixel-space JS divergence, fixing prior review P1).
"""
import torch
import torch.nn.functional as F


class SensorDegradation:
    """Callable degradation simulator. mode in
    {ir_overexposure, ir_failure, vi_dark_noise, occlusion, thermal_crosstalk}.

    Each operator perturbs exactly ONE modality (``MODE_TARGET``), which is what
    makes the counterfactual factorised rather than confounded.  Callers that
    build contrastive pairs must know which stream was touched: the untouched
    stream is bit-identical to the positive source, and offering it as a
    negative puts the same content on both sides of the InfoNCE numerator and
    denominator.  Use :meth:`random_with_mode` to obtain that metadata.
    """

    # modality of the imaging variable each operator replaces
    MODE_TARGET = {
        "ir_overexposure": ("ir",),
        "ir_failure": ("ir",),
        "vi_dark_noise": ("vi",),
        "occlusion": ("vi",),
        "thermal_crosstalk": ("ir",),
    }

    def __init__(self, seed=None):
        self.gen = torch.Generator()
        if seed is not None:
            self.gen.manual_seed(seed)

    def _rand_region(self, h, w, ratio):
        rh = max(1, int(h * ratio ** 0.5))
        rw = max(1, int(w * ratio ** 0.5))
        y = int(torch.randint(0, h - rh + 1, (1,), generator=self.gen))
        x = int(torch.randint(0, w - rw + 1, (1,), generator=self.gen))
        return y, x, rh, rw

    def __call__(self, vi, ir, mode, ratio=0.3, gamma=2.0, sigma=0.1, mix=0.2):
        """Returns (vi', ir', region_mask) — mask is 1 inside the degraded region
        (full-frame degradations return an all-ones mask)."""
        vi, ir = vi.clone(), ir.clone()
        b, _, h, w = ir.shape
        mask = torch.zeros(b, 1, h, w, device=ir.device)
        if mode == "ir_overexposure":
            y, x, rh, rw = self._rand_region(h, w, ratio)
            ir[:, :, y:y + rh, x:x + rw] = (ir[:, :, y:y + rh, x:x + rw] * gamma).clamp(0, 1)
            mask[:, :, y:y + rh, x:x + rw] = 1
        elif mode == "ir_failure":
            y, x, rh, rw = self._rand_region(h, w, ratio)
            ir[:, :, y:y + rh, x:x + rw] = ir.mean()
            mask[:, :, y:y + rh, x:x + rw] = 1
        elif mode == "vi_dark_noise":
            vi = vi.pow(gamma)  # gamma>1 darkens
            vi = (vi + sigma * torch.randn(vi.shape, generator=self.gen).to(vi.device)).clamp(0, 1)
            mask += 1
        elif mode == "occlusion":
            y, x, rh, rw = self._rand_region(h, w, ratio)
            vi[:, :, y:y + rh, x:x + rw] = 0
            mask[:, :, y:y + rh, x:x + rw] = 1
        elif mode == "thermal_crosstalk":
            g = vi.mean(dim=1, keepdim=True)
            edge = (g - F.avg_pool2d(g, 3, stride=1, padding=1)).abs()
            ir = (ir + mix * edge.expand_as(ir)).clamp(0, 1)
            mask += 1
        else:
            raise ValueError(mode)
        return vi, ir, mask

    ALL_MODES = ["ir_overexposure", "ir_failure", "vi_dark_noise",
                 "occlusion", "thermal_crosstalk"]

    def random(self, vi, ir):
        i = int(torch.randint(0, len(self.ALL_MODES), (1,), generator=self.gen))
        return self(vi, ir, self.ALL_MODES[i])

    def random_with_mode(self, vi, ir):
        """Like :meth:`random`, but also returns (mode, touched_modalities).

        ``touched_modalities`` is a tuple drawn from {"vi", "ir"} and names the
        streams the operator actually modified; the untouched stream is
        identical to the input, so it must not be used as a negative.
        """
        i = int(torch.randint(0, len(self.ALL_MODES), (1,), generator=self.gen))
        mode = self.ALL_MODES[i]
        vi_d, ir_d, mask = self(vi, ir, mode)
        return vi_d, ir_d, mask, mode, self.MODE_TARGET[mode]


def intervention_consistency_loss(model, vi, ir, vi_sem, ir_sem, fused_ref, margin=0.02,
                                  match_gumbel=True):
    """do(semantic = null): re-run the model with zeroed semantic maps.

    For samples whose gates say 'noise' the output must be invariant (L1 -> 0);
    for 'anchor' samples the output must change by at least `margin` (hinge).
    Per-sample weighting uses the gate roles stashed during the reference pass.

    ``match_gumbel`` replays the reference pass's Gumbel draws in the paired
    forward.  Without it the measured change is
        (effect of zeroing the prior) + (effect of a fresh gate-noise draw),
    which at tau ~ 0.3 is not negligible, and the loss then also punishes /
    rewards the gate for a difference the prior did not cause.  Replaying the
    noise leaves the gate free to *recompute* its logits under the intervention
    (the total effect) while removing the sampling variance.  Note this is not
    the "gate frozen" path effect: freezing the roles answers a different
    question and should be its own ablation.
    """
    roles = [w.last_roles for w in model.cig_wrappers() if w.last_roles is not None]
    if not roles:
        return fused_ref.new_zeros(())
    from causal.cig import snapshot_gumbel, set_gumbel_replay, clear_gumbel_replay
    # (B,3): mean over levels, and over modalities via CIGWrapper.role_reduce
    roles = torch.stack(roles, dim=0).mean(dim=0)
    if match_gumbel:
        snap = snapshot_gumbel(model)
        set_gumbel_replay(model, snap)
    try:
        fused_do = model(vi, ir, torch.zeros_like(vi_sem), torch.zeros_like(ir_sem))
    finally:
        clear_gumbel_replay(model)     # never leave replay armed for the next step
    delta = (fused_do - fused_ref).abs().mean(dim=(1, 2, 3))   # (B,)
    w_anchor, w_noise = roles[:, 0], roles[:, 2]
    loss_noise = (w_noise * delta).mean()                       # noise-> invariance
    loss_anchor = (w_anchor * F.relu(margin - delta)).mean()    # anchor-> sensitivity
    return loss_noise + loss_anchor


def gate_sparsity_loss(model):
    """Negative entropy of mean role distribution -> prevents collapse to all-anchor."""
    roles = [w.last_roles for w in model.cig_wrappers() if w.last_roles is not None]
    if not roles:   # use_cig=0: keep the zero on the model's device
        return torch.zeros((), device=next(model.parameters()).device)
    # mean over levels (dim 0) and over batch (dim 1); the modality aggregation
    # is already applied by CIGWrapper.role_reduce
    p = torch.stack(roles, dim=0).mean(dim=(0, 1)).clamp_min(1e-8)  # (3,)
    return (p * p.log()).sum()  # = -H(p); minimising maximises entropy

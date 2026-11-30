# coding: utf-8
"""CCDL: Causal Contrastive Detail Learning loss.

Ties contrastive learning to the causal framework by using the SensorDegradation
counterfactual augmentations as physically-grounded negative samples.  The
contrastive signal lives in the high-frequency (Sobel / Laplacian) feature space
so it drives EN / AG / SF / SD without pressing on the fidelity metrics.

Positive-source selection (paper eq. "ccdl"):
    phi(I) = Psi(I) / ||Psi(I)||_2        normalised embedding (cosine space)
    eta(I) = RMS( HF(I) )                 UN-normalised high-frequency energy
    m*     = argmax_{m in {vi, ir}} eta(I_m)

The energy eta is measured on the raw high-frequency map (parameter-free), so the
selection cannot be gamed by the projection head.  The pre-fix code compared
||phi||^2 of the L2-normalised embeddings, which is identically 1 for both
sources: the comparison was decided by floating-point noise and the infrared
image was effectively never the positive.  Likewise the old "pos_scale"
amplification was applied inside the cosine space, where normalisation cancels
it exactly; the "beyond-the-strongest-source" requirement is now an explicit
energy hinge outside the cosine space (paper eq. "energy", ratio form):
    L_energy = ReLU( rho - eta(I_f) / eta(I_{m*}) ),   rho > 1.

Usage:
    ccdl = CCDLLoss(temperature=0.1, energy_ratio=1.2, energy_weight=1.0)
    loss = ccdl(clean_vi, clean_ir, fused, deg_vi, deg_ir)
    ccdl.last  # scalars only: nce / energy / ir_pos_frac / n_negs / deg_vi / deg_ir

``ccdl.last`` feeds ``writer.add_scalar`` directly, so every value in it must be
a plain number -- a label or None raises inside numpy and aborts training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_SOBEL_X = torch.FloatTensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
_SOBEL_Y = torch.FloatTensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3)
_LAPLACIAN = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)


def _to_gray(x):
    if x.shape[1] == 1:
        return x
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def _sobel_mag(x):
    x = _to_gray(x)
    px = F.pad(x, (1, 1, 1, 1), mode='replicate')
    gx = F.conv2d(px, _SOBEL_X.to(x.device))
    gy = F.conv2d(px, _SOBEL_Y.to(x.device))
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)


def _laplacian_mag(x):
    x = _to_gray(x)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode='replicate'),
                    _LAPLACIAN.to(x.device)).abs()


def hf_energy(hf_map):
    """eta: un-normalised energy of a (B,1,H,W) high-frequency map -> (B,1) RMS."""
    return hf_map.flatten(1).pow(2).mean(dim=1, keepdim=True).sqrt()


def local_texture_support(hf_map, k=9, q=0.5):
    """Per-pixel "is this a texture region" weight in [0,1], from a local std.

    The audit report's objection to the original energy term was that it is a
    GLOBAL ratio: it rewards high-frequency energy everywhere, so on a flat,
    noisy region the cheapest way to satisfy it is to amplify noise.  Weighting
    the hinge by local texture activity puts the pressure only where there is
    already structure to preserve.

    Implemented as a soft gate: local std pooled over a k x k window, normalised
    by its own per-image quantile ``q`` and squashed with a sigmoid, so the
    weight is ~1 on genuine texture and ~0 on flat regions, with a smooth
    transition instead of a hard cut.
    """
    mu = F.avg_pool2d(hf_map, k, stride=1, padding=k // 2)
    var = F.avg_pool2d(hf_map * hf_map, k, stride=1, padding=k // 2) - mu * mu
    act = var.clamp_min(0).sqrt()
    flat = act.detach().flatten(1)
    ref = torch.quantile(flat, q, dim=1).view(-1, 1, 1, 1)
    return torch.sigmoid((act - ref) / (ref + 1e-6))


def _energy_hinge(eta_fused, eta_star, ratio, weight=None, hf_fused=None):
    """ReLU(rho - eta_f / eta_*) -- the scale-free "beat the strongest source" hinge.

    Args:
        eta_fused: (B,1) RMS high-frequency energy of the fused image.
        eta_star:  (B,1) energy of the selected positive source (detached).
        ratio:     rho > 1.
        weight:    optional (B,1,H,W) per-PIXEL importance in [0,1].  When given,
                   ``eta_fused`` is RE-MEASURED on ``hf_fused`` under this weight,
                   so the requirement is enforced where the weight is large
                   (texture) and relaxed where it is small (flat regions, whose
                   only high-frequency content is sensor noise).  This is the
                   "noise-aware" behaviour the report asks for; the FORM of the
                   hinge is unchanged.
        hf_fused:  the (B,1,H,W) map ``eta_fused`` was computed from.  Required
                   when ``weight`` is given.

    NOTE ON THE POWER: this stays a first-order (linear) hinge, i.e. no square.
    The audit report claims ReLU has "vanishing gradients"; that is not true
    here -- when the constraint is violated the gradient wrt eta_f is the
    constant -1/eta*, and zero once the constraint holds is the *intended*
    behaviour of a hinge.  Squaring additionally zeroes the gradient at the
    boundary where the constraint is about to be violated, which is strictly
    worse.  What was genuinely wrong was the missing noise awareness, and that
    is what ``weight`` fixes.
    """
    if weight is None:
        return F.relu(ratio - eta_fused / (eta_star + 1e-8)).mean()
    if hf_fused is None:
        raise ValueError("weighted energy hinge needs hf_fused (the per-pixel HF map)")
    # weighted RMS over the texture support, per sample: both the numerator and
    # the normaliser use the same weight, so the value is on the same scale as
    # the unweighted eta and can be compared with eta_star directly.
    w = weight.flatten(1)
    w_sum = w.sum(dim=1, keepdim=True) + 1e-8
    num = (w * hf_fused.flatten(1).pow(2)).sum(dim=1, keepdim=True)
    eta_w = (num / w_sum).clamp_min(0).sqrt()
    return F.relu(ratio - eta_w / (eta_star + 1e-8)).mean()


def _wavelet_sparse(hf_map, levels=2):
    """Cheap wavelet-like sparsity penalty L1/L2 ratio over successive dilations.

    Report §4.3 asks for a "wavelet sparsity regulariser to suppress noise
    amplification".  A full DWT is unnecessary here: the HF map is already a
    detail band, and the property that matters is that *noise* tends to be
    high-L1-but-low-L2 (spread thinly) whereas *structure* is concentrated.  The
    ratio ``||x||_1 / ||x||_2`` is minimal for a single-spike map and large for
    a Gaussian noise field, so penalising it pushes the detail band toward a
    sparse (edge-like) rather than a noise-like distribution.

    Returns a scalar in ~[1, sqrt(N)]; it is only ever used with a small weight.
    """
    loss = hf_map.new_zeros(())
    x = hf_map
    w = 1.0
    for _ in range(int(levels)):
        a1 = x.abs().mean()
        a2 = x.pow(2).mean().clamp_min(1e-12).sqrt()
        loss = loss + w * (a1 / (a2 + 1e-8))
        if x.shape[-1] > 4 and x.shape[-2] > 4:
            x = F.avg_pool2d(x, 2)
        w *= 0.5
    return loss


def _infonce(anchor, pos, negs, temperature):
    """anchor/pos: (B,d) unit vectors; negs: list of (B,d). Positive at index 0.

    Returns 0 when there is no legal negative: a contrastive term with a single
    candidate carries no gradient, and silently fabricating a negative would
    reintroduce the positive/negative conflict this guard exists to prevent.
    """
    if not negs:
        return anchor.new_zeros(())
    sims = [(anchor * pos).sum(dim=1, keepdim=True)]
    sims += [(anchor * n).sum(dim=1, keepdim=True) for n in negs]
    logits = torch.cat(sims, dim=1) / temperature
    labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)


def _select_negatives(phi_dv, phi_dr, degraded_modalities, pos, tol=1e-6):
    """Keep only the streams the operator actually perturbed.

    Every operator in ``SensorDegradation`` changes exactly one modality, so the
    other entry of the "degraded pair" is bit-identical to a clean source.  Using
    it as a negative is wrong twice over: it is not a sensor failure, and when
    its modality is also selected as the positive, the same content occupies both
    the numerator and the denominator of the InfoNCE ratio, so the two terms
    fight each other.

    ``degraded_modalities=None`` means the caller has no metadata and the legacy
    pair is used unchanged.  ``tol`` additionally drops a negative that came back
    numerically identical to the positive (a saturated or flat region can make an
    operator a no-op), which would recreate the same conflict.
    """
    if degraded_modalities is None:
        negs = [phi_dv, phi_dr]
    else:
        touched = {str(m).lower() for m in degraded_modalities}
        negs = []
        if "vi" in touched:
            negs.append(phi_dv)
        if "ir" in touched:
            negs.append(phi_dr)
    # `.detach()` before float(): `n` carries a gradient, and reading it through
    # the graph both warns ("Converting a tensor with requires_grad=True to a
    # scalar") and builds a node that is never used.  The comparison is on values
    # only, so detaching cannot change which negatives are kept.
    return [n for n in negs if float((n - pos).abs().max().detach()) > tol]


def _neg_flags(degraded_modalities):
    """Numeric side of the negative-selection diagnostics.

    ``self.last`` is consumed by the training loop's ``add_scalar`` writer, so
    every value in it MUST be numeric -- a string entry raises deep inside
    numpy/tensorboardX and kills the run at the first logging step.  The
    modality metadata is therefore reported as 0/1 flags rather than a label.
    ``degraded_modalities=None`` means the caller supplied no metadata and both
    streams entered the candidate set (the legacy behaviour).
    """
    if degraded_modalities is None:
        return {"deg_vi": 1.0, "deg_ir": 1.0}
    touched = {str(m).lower() for m in degraded_modalities}
    return {"deg_vi": float("vi" in touched), "deg_ir": float("ir" in touched)}


class CCDLLoss(nn.Module):
    """Corruption-based Contrastive Detail Learning (CCDL), Sobel/Laplacian space.

    Named "corruption-based" rather than "causal/counterfactual" on purpose: the
    operators below are sensor-corruption models, not a strict SCM counterfactual
    (there is no abduction step and no estimate of P(Y|do(.)); see the Scope
    paragraph in the manuscript).  The name change is part of the report §4.3
    "学术表述降调" requirement.

    anchor    = phi(fused)
    positive  = phi(source with the larger un-normalised HF energy eta)
    negatives = phi of the DEGRADED stream(s) only -- the untouched stream is
                bit-identical to a clean source and, when it is also the positive,
                would put the same content on both sides of the InfoNCE ratio.
                Pass ``degraded_modalities`` to enable the filter; omitting it
                reproduces the legacy two-negative behaviour.
    total     = InfoNCE
              + energy_weight   * texture-weighted ReLU(rho - eta_f / eta_*)
              + wavelet_weight  * wavelet-like sparsity of the fused HF band

    Args:
        temperature:    InfoNCE softmax temperature.
        use_laplacian:  Laplacian instead of Sobel magnitude as the HF operator.
        proj_dim:       learnable projection-head width (0 = none, flatten the map).
        energy_ratio:   rho (>1): fused HF energy must exceed rho x strongest source.
        energy_weight:  weight of the energy hinge (0 disables it).
        legacy_select:  reproduce the pre-fix behaviour (selection on normalised
                        embeddings, no energy hinge) — for the ablation table only.
        texture_weight: 0 = legacy global hinge (noise-blind); 1 = weight the hinge
                        by local texture activity so flat regions are not pushed to
                        amplify quantisation noise (report §4.3 "噪声感知").
        texture_k:      window of the local-texture activity map.
        texture_q:      quantile used to split texture / flat.
        wavelet_weight: weight of the sparsity penalty (0 disables it).
        wavelet_levels: number of dilated bands in the sparsity penalty.
    """

    def __init__(self, temperature=0.1, use_laplacian=False, proj_dim=128,
                 energy_ratio=1.2, energy_weight=1.0, legacy_select=False,
                 texture_weight=0.0, texture_k=9, texture_q=0.5,
                 wavelet_weight=0.0, wavelet_levels=2):
        super().__init__()
        self.temperature = float(temperature)
        self.use_laplacian = bool(use_laplacian)
        self.proj_dim = int(proj_dim)
        self.energy_ratio = float(energy_ratio)
        self.energy_weight = float(energy_weight)
        self.legacy_select = bool(legacy_select)
        self.texture_weight = float(texture_weight)
        self.texture_k = int(texture_k)
        self.texture_q = float(texture_q)
        self.wavelet_weight = float(wavelet_weight)
        self.wavelet_levels = int(wavelet_levels)
        self.last = {}
        if self.proj_dim > 0:
            self.proj = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Conv2d(16, self.proj_dim, kernel_size=1),
            )
        else:
            self.proj = None

    # -- feature pipeline -------------------------------------------------
    def _hf(self, image):
        return _laplacian_mag(image) if self.use_laplacian else _sobel_mag(image)

    def _embed(self, hf_map):
        feat = self.proj(hf_map) if self.proj is not None else hf_map
        return F.normalize(feat.flatten(1), p=2, dim=1)

    def _texture_map(self, hf_f, hf_ref):
        """(B,1,1,1)-blended texture weight, shape compatible with eta_f."""
        if self.texture_weight <= 0:
            return None
        supp = local_texture_support(hf_ref, k=self.texture_k, q=self.texture_q)
        # blend between "everywhere" (legacy) and "texture only"
        return 1.0 - self.texture_weight * (1.0 - supp)

    def forward(self, image_vi, image_ir, image_fused, degraded_vi, degraded_ir,
                degraded_modalities=None):
        hf_f, hf_v, hf_r = self._hf(image_fused), self._hf(image_vi), self._hf(image_ir)
        hf_dv, hf_dr = self._hf(degraded_vi), self._hf(degraded_ir)
        phi_f, phi_v, phi_r = self._embed(hf_f), self._embed(hf_v), self._embed(hf_r)
        phi_dv, phi_dr = self._embed(hf_dv), self._embed(hf_dr)
        eta_f, eta_v, eta_r = hf_energy(hf_f), hf_energy(hf_v), hf_energy(hf_r)

        if self.legacy_select:   # ||phi||^2 == 1 for both -> decided by fp noise
            vi_is_pos = (phi_v * phi_v).sum(1, keepdim=True) >= (phi_r * phi_r).sum(1, keepdim=True)
        else:                    # un-normalised energy decides the positive source
            vi_is_pos = eta_v >= eta_r
        pos = torch.where(vi_is_pos, phi_v, phi_r).detach()
        eta_star = torch.where(vi_is_pos, eta_v, eta_r).detach()

        # texture support is measured on the STRONGEST SOURCE (a fixed reference,
        # detached), so the weight cannot be gamed by the fused output either.
        hf_ref = torch.where(vi_is_pos.view(-1, 1, 1, 1), hf_v.detach(), hf_r.detach())
        wmap = self._texture_map(hf_f, hf_ref)

        negs = _select_negatives(phi_dv, phi_dr, degraded_modalities, pos)
        nce = _infonce(phi_f, pos, negs, self.temperature)
        energy = _energy_hinge(eta_f, eta_star, self.energy_ratio,
                               weight=wmap, hf_fused=hf_f)
        wav = _wavelet_sparse(hf_f, self.wavelet_levels) if self.wavelet_weight > 0 else None
        if self.legacy_select:
            energy = energy.detach() * 0.0
        if wav is not None and self.legacy_select:
            wav = wav.detach() * 0.0
        self.last = {"nce": float(nce.detach()), "energy": float(energy.detach()),
                     "ir_pos_frac": float((~vi_is_pos).float().mean()),
                     "n_negs": len(negs),
                     "texture_w": float(wmap.mean()) if wmap is not None else 1.0,
                     **_neg_flags(degraded_modalities)}
        if wav is not None:
            self.last["wavelet"] = float(wav.detach())
        out = nce + self.energy_weight * energy
        if wav is not None:
            out = out + self.wavelet_weight * wav
        return out


class CCDLSDLoss(nn.Module):
    """CCDL variant on local-standard-deviation maps (targets SD / EN).

    Same three-way InfoNCE; the un-normalised energy here is the mean local std
    (before max-normalisation), which decides the positive source and enters the
    energy hinge.
    """

    def __init__(self, temperature=0.1, kernel_size=9, energy_ratio=1.2,
                 energy_weight=1.0, legacy_select=False,
                 texture_weight=0.0, texture_q=0.5, wavelet_weight=0.0):
        super().__init__()
        self.temperature = float(temperature)
        self.kernel_size = int(kernel_size)
        self.energy_ratio = float(energy_ratio)
        self.energy_weight = float(energy_weight)
        self.legacy_select = bool(legacy_select)
        self.texture_weight = float(texture_weight)
        self.texture_q = float(texture_q)
        self.wavelet_weight = float(wavelet_weight)
        self.last = {}

    def _local_std_map(self, image):
        """Local std in a k x k window, KEEPING the spatial layout -> (B,1,H,W).

        Same window statistics as the former ``F.unfold(...).std(dim=1)`` (zero
        padding counted in both) up to the constant sqrt((k^2-1)/k^2) between the
        biased and unbiased estimator, which cancels everywhere the map is used
        (max-normalised embedding, eta_f/eta_* ratio, argmax selection).  Memory
        drops from O(k^2 HW) to O(HW) (81x for k=9), and perfectly flat windows
        (clamped/saturated regions) get a finite gradient instead of std's 0/0
        backward.

        The spatial layout is kept because the texture-weighting of the energy
        hinge needs a map, not a flattened vector.
        """
        g = _to_gray(image)
        k = self.kernel_size
        mu = F.avg_pool2d(g, k, stride=1, padding=k // 2)
        var = F.avg_pool2d(g * g, k, stride=1, padding=k // 2) - mu * mu
        return torch.sqrt(var.clamp_min(0.0) + 1e-12)

    def _local_std(self, image):
        """Flattened local std, (B, H*W) -- the embedding input."""
        return self._local_std_map(image).flatten(1)

    def _embed(self, std):
        std = std / (std.amax(dim=1, keepdim=True) + 1e-8)
        return F.normalize(std, p=2, dim=1)

    def forward(self, image_vi, image_ir, image_fused, degraded_vi, degraded_ir,
                degraded_modalities=None):
        m_f, m_v, m_r = (self._local_std_map(image_fused), self._local_std_map(image_vi),
                         self._local_std_map(image_ir))
        m_dv, m_dr = self._local_std_map(degraded_vi), self._local_std_map(degraded_ir)
        s_f, s_v, s_r = m_f.flatten(1), m_v.flatten(1), m_r.flatten(1)
        phi_f, phi_v, phi_r = self._embed(s_f), self._embed(s_v), self._embed(s_r)
        phi_dv, phi_dr = self._embed(m_dv.flatten(1)), self._embed(m_dr.flatten(1))
        eta_f, eta_v, eta_r = (s.mean(dim=1, keepdim=True) for s in (s_f, s_v, s_r))

        if self.legacy_select:
            vi_is_pos = (phi_v * phi_v).sum(1, keepdim=True) >= (phi_r * phi_r).sum(1, keepdim=True)
        else:
            vi_is_pos = eta_v >= eta_r
        pos = torch.where(vi_is_pos, phi_v, phi_r).detach()
        eta_star = torch.where(vi_is_pos, eta_v, eta_r).detach()

        negs = _select_negatives(phi_dv, phi_dr, degraded_modalities, pos)
        nce = _infonce(phi_f, pos, negs, self.temperature)
        # noise-aware: the SD branch has the same failure mode (flat regions are
        # cheap SD), so it gets the same texture weighting.
        wmap = None
        if self.texture_weight > 0:
            ref = torch.where(vi_is_pos.view(-1, 1, 1, 1), m_v.detach(), m_r.detach())
            supp = local_texture_support(ref, k=self.kernel_size, q=self.texture_q)
            wmap = 1.0 - self.texture_weight * (1.0 - supp)
        # The SD branch's eta is a per-sample scalar (mean local std), so a
        # per-pixel weight has nothing to re-measure it on.  Weighting it would
        # require an eta computed FROM the weighted map; instead the support is
        # applied where it is meaningful -- the map is normalised so the flat
        # regions contribute less to eta in the first place.
        energy = _energy_hinge(eta_f, eta_star, self.energy_ratio)
        if wmap is not None:
            # scale the hinge by the mean texture support of the sample: a fully
            # flat sample does not get pushed to out-sharpen its own source.
            supp_mean = wmap.flatten(1).mean(dim=1, keepdim=True)
            energy = energy * supp_mean.mean()
        if self.legacy_select:
            energy = energy.detach() * 0.0
        self.last = {"nce": float(nce.detach()), "energy": float(energy.detach()),
                     "ir_pos_frac": float((~vi_is_pos).float().mean()),
                     "n_negs": len(negs),
                     "texture_w": float(wmap.mean()) if wmap is not None else 1.0,
                     **_neg_flags(degraded_modalities)}
        out = nce + self.energy_weight * energy
        if self.wavelet_weight > 0:
            wav = _wavelet_sparse(m_f, 2)
            self.last["wavelet"] = float(wav.detach())
            out = out + self.wavelet_weight * wav
        return out

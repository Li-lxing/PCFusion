# coding: utf-8
"""CIG: Causal Intervention Gating.

CIGGateHead  : 3-way (anchor / assoc / noise) Gumbel-Softmax gate per level,
               conditioned on pooled feature stats, pooled semantic stats and a
               causal-strength embedding e_causal (initialised from the MCGD graph).
CIGWrapper   : wraps an existing CSAF module; blends the semantic-injected output
               with the un-injected feature according to the gate role.
ModalityGate : level-4 modality-branch gate after PSAF cross attention,
               modulated by the IR_highfreq->Detection causal strength.
"""
import json
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F

ASSOC_ALPHA = 0.3  # down-weight factor for the "association" role

# --------------------------------------------------------------------------- #
# Structure version
# --------------------------------------------------------------------------- #
# Bumped whenever the *forward computation* changes in a way that makes
# checkpoints from different versions numerically incompatible.  It is stored in
# every checkpoint and in the run's config.json, and evaluation refuses to report
# numbers from a checkpoint whose version does not match the implementation that
# loads it: a partially-loaded checkpoint is not a reproduction.
#
#   1  up to 2026-10-08   gate roles resolved to the last modality call;
#                         high_weak defined only inside the hf_threshold branch;
#                         CCDL negatives were always the full degraded pair.
#   2  2026-10-09         paired per-modality role cache with an explicit
#                         aggregation (CIGWrapper.role_reduce); paired
#                         intervention replays the reference Gumbel draws;
#                         CCDL keeps only genuinely perturbed negatives;
#                         high_weak hoisted out of the conditional.
STRUCTURE_VERSION = 2


class CIGGateHead(nn.Module):
    """3-way role gate.  role = softmax( (logits + gumbel) / tau  +  b(e) ).

    The causal-strength prior b(e) = anchor_bias * [e, 0, -e] is added AFTER
    the temperature division (``bias_post_tau=True``).  With the original
    formulation softmax((logits + b(e)) / tau) the fixed prior was amplified by
    1/tau as well, so at the annealing end point (tau = 0.1, anchor_bias = 2,
    e = 0.5) the anchor/noise logit gap became 20 and every level collapsed to
    anchor ~ 1.000 / noise ~ 0.000 regardless of the input: CIG degenerated to
    plain CSAF and the do()-intervention loss (enabled while tau ~ 0.4) had no
    gradient path to the noise branch.  Annealing must sharpen only the learned
    evidence, never the prior.  ``bias_post_tau=False`` reproduces the legacy
    behaviour for the ablation table.
    """

    def __init__(self, feat_dim, sem_dim=768, hidden=64, e_causal_init=0.5, anchor_bias=1.0,
                 bias_post_tau=True):
        super().__init__()
        self.e_causal = nn.Parameter(torch.tensor([float(e_causal_init)]))
        self.anchor_bias = anchor_bias  # scales the causal-strength bias toward the anchor role
        self.bias_post_tau = bool(bias_post_tau)
        # feature GAP + semantic GAP + modality flag + e_causal
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim + sem_dim + 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )
        self.register_buffer("tau", torch.tensor(1.0))
        # Runtime-only state: never saved in the model state_dict.
        self.last_gumbel_by_modality = {}
        self.replay_gumbel_by_modality = None

    def set_temperature(self, tau):
        self.tau.fill_(float(tau))

    def prior_bias(self, e):
        """b(e): favour anchor / disfavour noise in proportion to causal strength."""
        return self.anchor_bias * torch.cat([e, torch.zeros_like(e), -e], dim=1)

    def forward(self, feat, semantic, modality_flag):
        """feat: (B,C,H,W); semantic: (B,768,h,w); modality_flag: 0.=vi, 1.=ir
        Returns role weights (B,3) ordered [anchor, assoc, noise]."""
        b = feat.shape[0]
        f = feat.mean(dim=(2, 3))
        s = semantic.mean(dim=(2, 3))
        m = torch.full((b, 1), float(modality_flag), device=feat.device, dtype=feat.dtype)
        e = self.e_causal.expand(b, 1)
        logits = self.mlp(torch.cat([f, s, m, e], dim=1))
        bias = self.prior_bias(e)
        tau = float(self.tau)
        if self.training:
            key = float(modality_flag)
            if self.replay_gumbel_by_modality is not None:
                gumbel = self.replay_gumbel_by_modality.get(key)
                if (gumbel is None or gumbel.shape != logits.shape
                        or gumbel.device != logits.device or gumbel.dtype != logits.dtype):
                    raise RuntimeError("Paired intervention requires matching reference "
                                       "Gumbel noise for each level and modality.")
            else:
                gumbel = -torch.empty_like(logits).exponential_().log()
                self.last_gumbel_by_modality[key] = gumbel.detach()
            if self.bias_post_tau:
                return F.softmax((logits + gumbel) / tau + bias, dim=1)
            return F.softmax((logits + bias + gumbel) / tau, dim=1)
        if self.bias_post_tau:
            return F.softmax(logits / tau + bias, dim=1)
        return F.softmax((logits + bias) / tau, dim=1)


class CIGWrapper(nn.Module):
    """out = w_anchor * CSAF(x, sem) + w_assoc * alpha * CSAF(x, sem)
           + (w_assoc*(1-alpha) + w_noise) * x

    One wrapper serves BOTH modalities: ``_cig_level`` calls it once for the
    visible stream (modality_flag=0.0) and once for the infrared stream
    (modality_flag=1.0).  The two calls must be kept apart, because every
    consumer of the roles (intervention loss, sparsity loss, logging, CEC gain)
    needs a defined aggregation over modalities rather than "whichever call
    happened to run last".

    Role caching
    ------------
    ``last_roles_by_modality``  dict modality_flag -> (B,3), always both keys
                                after a full level pass.
    ``last_roles``              (B,3) aggregated view, selected by
                                ``role_reduce``:

        "mean" (default)  mean of the visible and infrared role distributions.
                          This is what the manuscript describes ("role weights
                          averaged over levels and modalities").
        "ir" / "vi"       single-modality view.  "ir" reproduces the behaviour
                          of the pre-2026-10-09 code, where the second call
                          silently overwrote the first.

    The cache must be cleared once per level pass; ``reset_role_cache()`` is
    called by ``_cig_level`` for exactly that purpose.  Do not read
    ``last_roles`` across a forward boundary.
    """

    def __init__(self, csaf, gate_head, assoc_alpha=ASSOC_ALPHA, min_inject=0.0,
                 scale_preserve=0.0, role_reduce="mean"):
        super().__init__()
        self.csaf = csaf
        self.gate = gate_head
        self.assoc_alpha = assoc_alpha
        self.min_inject = min_inject   # floor on the semantic-injection weight
        self.scale_preserve = scale_preserve  # C3: undo CSAF's IN/BN contrast dilution (0=off, 1=full)
        self.role_reduce = str(role_reduce)
        self.last_roles = None  # (B,3) aggregated, stashed for logging / intervention loss
        self.last_roles_by_modality = {}  # {0.0: (B,3) vi, 1.0: (B,3) ir}

    def reset_role_cache(self):
        """Clear the per-level role cache and the reference-pass Gumbel noise.

        Called by ``_cig_level`` at the start of every level pass so that both
        modality calls belong to the same forward and no stale tensor from the
        previous forward (or from the paired do() pass) leaks in.
        """
        self.last_roles_by_modality.clear()
        self.last_roles = None
        self.gate.last_gumbel_by_modality.clear()

    def _reduce_roles(self):
        """Aggregate the per-modality roles into the (B,3) view consumers read."""
        if not self.last_roles_by_modality:
            return None
        if self.role_reduce in ("ir", "vi"):
            key = 1.0 if self.role_reduce == "ir" else 0.0
            # legacy fallback: if the requested stream never ran, use the one that did
            return self.last_roles_by_modality.get(key, list(self.last_roles_by_modality.values())[-1])
        return torch.stack(list(self.last_roles_by_modality.values()), dim=0).mean(dim=0)

    def forward(self, x, semantic, modality_flag=0.0):
        z = self.csaf(x, semantic)
        if self.scale_preserve > 0:
            # C3 scale preservation: realign injected-branch std to the input's,
            # per sample and channel, compensating CSAF's InstanceNorm+BN
            std_x = x.std(dim=(2, 3), keepdim=True) + 1e-6
            std_z = z.std(dim=(2, 3), keepdim=True) + 1e-6
            z = z * (1.0 + self.scale_preserve * (std_x / std_z - 1.0))
        w = self.gate(x, semantic, modality_flag)          # (B,3)
        self.last_roles_by_modality[float(modality_flag)] = w
        self.last_roles = self._reduce_roles()
        w = w.view(-1, 3, 1, 1, 1)
        inject = w[:, 0] + self.assoc_alpha * w[:, 1]      # semantic-injected weight
        if self.min_inject > 0:
            inject = inject.clamp_min(self.min_inject)
        keep = 1.0 - inject
        return inject * z + keep * x


class ModalityGate(nn.Module):
    """Level-4 branch weighting after PSAF cross-attention (do-calculus modality
    selection). ir branch weight is modulated by the IR_highfreq->Detection edge."""

    def __init__(self, dim, ir_det_strength=0.5):
        super().__init__()
        self.ir_det = nn.Parameter(torch.tensor([float(ir_det_strength)]))
        self.mlp = nn.Sequential(nn.Linear(dim * 2, dim // 4), nn.GELU(),
                                 nn.Linear(dim // 4, 2))
        self.last_weights = None

    def forward(self, feat_vi, feat_ir):
        b = feat_vi.shape[0]
        pooled = torch.cat([feat_vi.mean(dim=(2, 3)), feat_ir.mean(dim=(2, 3))], dim=1)
        logits = self.mlp(pooled)
        logits = logits + torch.cat([torch.zeros(b, 1, device=logits.device),
                                     self.ir_det.expand(b, 1)], dim=1)
        w = torch.sigmoid(logits) + 0.5                    # in (0.5, 1.5)
        # C2 amplitude conservation: redistribute between modalities with the
        # pair mean pinned to 1 — do-calculus modality selection reallocates,
        # never globally dims (fixes systematic SD shrinkage at level 4)
        w = 2.0 * w / w.sum(dim=1, keepdim=True)
        self.last_weights = w
        return feat_vi * w[:, 0].view(-1, 1, 1, 1), feat_ir * w[:, 1].view(-1, 1, 1, 1)


def load_causal_prior(graph_json_path):
    """Returns (level_gate_prior dict, ir_det_strength) from an MCGD output json."""
    with open(graph_json_path, "r", encoding="utf-8") as f:
        g = json.load(f)
    prior = g.get("level_gate_prior", {str(l): 0.5 for l in (1, 2, 3, 4)})
    ir_det = 0.5
    nodes = g.get("nodes", [])
    if "IR_highfreq" in nodes and "Detection_logit" in nodes:
        ir_det = float(g["edge_strength"][nodes.index("IR_highfreq")][nodes.index("Detection_logit")])
    return prior, ir_det


# --------------------------------------------------------------------------- #
# Paired-intervention Gumbel control
# --------------------------------------------------------------------------- #
# The intervention loss compares two forwards of the same model: a reference
# pass and a do(Pi = empty) pass.  In training mode the gate draws Gumbel noise,
# so a naive comparison measures
#       (effect of zeroing the prior) + (effect of a different noise draw)
# and the second term is pure estimator variance that grows as tau anneals.
# These helpers let the do() pass replay the reference pass's noise exactly, so
# the measured delta is the prior effect alone.  The total effect (gate
# recomputed under the intervention) and the path effect (gate frozen) answer
# different questions; replaying the noise gives the former with the sampling
# variance removed.  Freezing the roles outright would give the latter and is a
# separate experiment, not this fix.
def snapshot_gumbel(model):
    """Copy the reference pass's per-gate, per-modality Gumbel draws.

    Returns a list aligned with ``model.cig_wrappers()``.  Call this AFTER the
    reference forward and BEFORE the paired do() forward.
    """
    return [{k: v.clone() for k, v in w.gate.last_gumbel_by_modality.items()}
            for w in model.cig_wrappers()]


def set_gumbel_replay(model, snapshots):
    """Arm every gate to replay the reference-pass noise on its next call."""
    wrappers = model.cig_wrappers()
    for w, snap in zip(wrappers, snapshots or []):
        w.gate.replay_gumbel_by_modality = snap


def clear_gumbel_replay(model):
    """Disarm replay so the next training step samples fresh noise again.

    Must run after the paired forward: leaving replay armed would pin every
    subsequent step to the first step's noise.
    """
    for w in model.cig_wrappers():
        w.gate.replay_gumbel_by_modality = None


def apply_cig_config(net, cfg):
    """Restore training-time gating hyperparameters onto a built model at eval
    time (they change inference behaviour: assoc_alpha/min_inject/scale_preserve
    alter the blend, anchor_bias alters the gate logits, hf_threshold alters the
    high-frequency bypass)."""
    if not cfg or not getattr(net, "use_cig", False):
        return
    # checkpoints written before the flag existed default to the thresholded bypass
    net.hf_threshold = bool(cfg.get("hf_threshold", getattr(net, "hf_threshold", True)))
    # per-frame quantile threshold (0 = the legacy 0.3*sigma rule); must be
    # restored or a quantile-trained run would be evaluated with sigma thresholding
    net.hf_threshold_quantile = float(
        cfg.get("hf_threshold_quantile", getattr(net, "hf_threshold_quantile", 0.0)))
    # role aggregation over modalities.  Checkpoints written before 2026-10-09
    # carry no key and were trained with the second (infrared) call silently
    # overwriting the first, so "ir" is the faithful legacy reconstruction.
    role_reduce = cfg.get("role_reduce", "ir")
    for w in net.cig_wrappers():
        w.assoc_alpha = cfg.get("assoc_alpha", w.assoc_alpha)
        w.min_inject = cfg.get("min_inject", w.min_inject)
        w.scale_preserve = cfg.get("scale_preserve", getattr(w, "scale_preserve", 0.0))
        w.role_reduce = role_reduce
        w.gate.anchor_bias = cfg.get("anchor_bias", w.gate.anchor_bias)
        # checkpoints written before the gate fix carry no key -> keep their
        # training-time (legacy, bias-inside-temperature) behaviour at test time
        w.gate.bias_post_tau = bool(cfg.get("gate_bias_post_tau", False))


# --------------------------------------------------------------------------- #
# Gate-role statistics (report §4.2: "统计门控特性：输出各场景、各层的
# anchor/assoc/noise 激活比例，可视化门控决策可解释性")
# --------------------------------------------------------------------------- #
class RoleStats:
    """Accumulate per-level, per-modality, per-role activation shares.

    The training loop only logs a single batch-level triple, and the robustness
    probe only logs one scalar (``noise_share``), so neither can answer "which
    level, which modality, which scene type does the gate treat as noise?".
    This collector keeps the full table:

        per (level, modality) -> mean role distribution + per-sample rows,
        and a ``by_scene`` split so day / night / over-exposed subsets can be
        compared.  ``summary()`` returns plain Python floats, JSON-serialisable.

    Usage::

        stats = RoleStats()
        ...              # after each forward
        stats.update(model, scene="night")
        json.dump(stats.summary(), ...)
    """

    def __init__(self, levels=("L4", "L3", "L2", "L1")):
        self.levels = list(levels)
        self.rows = []          # list of dicts: level, modality, scene, roles(3), batch

    def update(self, model, scene="all"):
        """Read the per-modality role cache of every wrapper of ``model``."""
        if not getattr(model, "use_cig", False):
            return
        for name, w in zip(self.levels, model.cig_wrappers()):
            for mod, key in (("vi", 0.0), ("ir", 1.0)):
                roles = w.last_roles_by_modality.get(key)
                if roles is None:
                    continue
                r = roles.detach().float()
                self.rows.append({
                    "level": name, "modality": mod, "scene": str(scene),
                    "anchor": float(r[:, 0].mean()),
                    "assoc": float(r[:, 1].mean()),
                    "noise": float(r[:, 2].mean()),
                    "n": int(r.shape[0]),
                })

    def summary(self):
        """Aggregate -> {by_level, by_modality, by_scene, by_level_modality, n}."""
        if not self.rows:
            return {"n_observations": 0}
        return {
            "n_observations": len(self.rows),
            "by_level": _group_mean(self.rows, lambda r: r["level"]),
            "by_modality": _group_mean(self.rows, lambda r: r["modality"]),
            "by_scene": _group_mean(self.rows, lambda r: r["scene"]),
            "by_level_modality": _group_mean(self.rows, lambda r: f"{r['level']}/{r['modality']}"),
        }


def _group_mean(rows, keyfn):
    """Sample-weighted mean of the three role shares, grouped by ``keyfn``."""
    out = {}
    for r in rows:
        d = out.setdefault(keyfn(r), {"anchor": 0.0, "assoc": 0.0, "noise": 0.0, "_w": 0.0})
        for k in ("anchor", "assoc", "noise"):
            d[k] += r[k] * r["n"]
        d["_w"] += r["n"]
    for d in out.values():
        w = max(d.pop("_w"), 1.0)
        for k in ("anchor", "assoc", "noise"):
            d[k] /= w
    return out

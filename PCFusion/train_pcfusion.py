# coding: utf-8
"""CausalFuse training entry: SPGFusion backbone + CIG gating + intervention losses.

Two training regimes:
  fine-tune (default): init from official best_model_1.pth;
      stage 1 (freeze_epochs) trains only gate heads, stage 2 joint fine-tuning.
  from scratch (--from_scratch): no checkpoint, no freeze stage; backbone and
      gates train jointly from epoch 1 with the official lr (1e-4), official-style
      long schedule (default 120 epochs). MCGD graph is usually unavailable at
      this point -> gates start from the neutral prior (0.5) and e_causal is
      learned from data.

Usage:
  # fine-tune (v3 defaults: freq_decouple on, balance losses on, 120 epochs):
  python train_pcfusion.py --graph causal/graph_m3fd.json
  # from scratch:
  python train_pcfusion.py --from_scratch --epoch 120 --batch_size 4
  # revert to pre-v3 behaviour:
  python train_pcfusion.py --freq_decouple 0 --contrast_ratio 0 --sharp_ratio 0
"""
import argparse
import contextlib
import json
import os
import random
import sys
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
from time import time
from datetime import datetime
from tensorboardX import SummaryWriter
from hydra import compose, initialize
from torch.utils.data import DataLoader

from device import device
from util import fusion_loss, create_lr_scheduler
from model.fusion_backbone import FusionBackbone
from fusion_dataset import Fusion_dataset
from causal.cig import load_causal_prior, STRUCTURE_VERSION, RoleStats
from causal.analytic_imaging_prior import PhysicalPrior, build_prior
from causal.balance_losses import texture_balance_loss
from causal.counterfactual import (SensorDegradation, intervention_consistency_loss,
                                   gate_sparsity_loss)
from causal.ccdl_loss import CCDLLoss, CCDLSDLoss


def _load_state_dict_safe(net, state, ckpt_label=""):
    """Load state_dict filtering out size-mismatched keys (e.g. CSAF mlp_shared
    when switching from 768-dim DINO prior to 16-dim PhysicalPrior).

    strict=False alone does NOT skip shape-mismatched keys — it raises a hard
    RuntimeError.  This helper pre-filters by shape so that only compatible
    weights are transferred, and the rest fall back to random init (reported in
    the missing list)."""
    own = net.state_dict()
    filtered = {}
    skipped = []
    for k, v in state.items():
        if k in own and own[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append(k)
    missing, unexpected = net.load_state_dict(filtered, strict=False)
    label = f"[init {ckpt_label}] " if ckpt_label else "[init] "
    print(f"{label}loaded {len(filtered)}/{len(state)} tensors; "
          f"size-skipped: {len(skipped)}, "
          f"new params: {len(missing)}, unused: {len(unexpected)}; "
          f"skipped sample: {skipped[:4]}")
    return net


def _make_grad_scaler(enabled):
    """GradScaler across torch versions (torch.amp.GradScaler exists from 2.3,
    torch.cuda.amp.GradScaler before).  enabled=False is a transparent no-op."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _prior_channels(args):
    """Channel subset implied by --prior_channels / --prior_drop (report §4.1).

    ``--prior_drop`` names a GROUP (illumination / contrast / texture / gradient /
    salience) because individual channels inside a scale triple are correlated at
    r > 0.95 on real data (measured on MSRS), so a per-channel leave-one-out
    cannot attribute the effect.  Groups are the identifiable unit.
    """
    g = getattr(args, "prior_drop", "") or ""
    explicit = getattr(args, "prior_channels", "") or ""
    if not g and not explicit:
        return None
    keep = list(range(PhysicalPrior.PRIOR_DIM))
    if explicit:
        keep = [int(x) for x in str(explicit).replace(",", " ").split() if x.strip() != ""]
    if g:
        drop = PhysicalPrior.CHANNEL_GROUPS.get(g)
        if drop is None:
            raise ValueError(f"--prior_drop {g!r} is not one of "
                             f"{sorted(PhysicalPrior.CHANNEL_GROUPS)}")
        keep = [c for c in keep if c not in drop]
    return keep


def build_model(graph_path=None, init_ckpt=None, freq_decouple=False, hf_consistent=False,
                use_hof=False, use_cec=False, use_phys=False, use_cig=True,
                hf_threshold=True, allow_missing_init=False, role_reduce="mean",
                hf_threshold_quantile=0.0):
    """Build the PCFusion network as a pure function of its arguments.

    It must NOT read the global ``args``.  The previous version did
    (``getattr(args, 'role_reduce', 'mean')`` with no ``args`` in scope), so every
    caller other than ``CausalTrain.__init__`` -- arch probes, the downstream
    evaluation harness, any external script -- raised ``NameError``.
    ``role_reduce`` is now an explicit keyword.
    """
    prior, ir_det = (load_causal_prior(graph_path) if graph_path and os.path.exists(graph_path)
                     else ({str(l): 0.5 for l in (1, 2, 3, 4)}, 0.5))
    # P2-2: PhysicalPrior.PRIOR_DIM 不再硬编码 4, 动态读取类属性
    if use_phys:
        from causal.analytic_imaging_prior import PhysicalPrior
        prior_dim = PhysicalPrior.PRIOR_DIM
    else:
        prior_dim = 768
    # ablation: use_cig=False -> plain CSAF path (official SPGFusion forward),
    # so CIG can be ablated independently of MSFD / PPR / CEC / CCDL.
    net = FusionBackbone(use_cig=use_cig, causal_prior=prior, ir_det_strength=ir_det,
                    freq_decouple=freq_decouple, hf_consistent=hf_consistent,
                    hf_threshold=hf_threshold,
                    hf_threshold_quantile=hf_threshold_quantile,
                    use_hof=use_hof, use_cec=use_cec,
                    prior_dim=prior_dim,
                    role_reduce=role_reduce).to(device)
    if init_ckpt:
        if not os.path.exists(init_ckpt):
            msg = (f"[init] --init_ckpt {init_ckpt!r} does not exist.  Refusing to "
                   f"silently fall back to RANDOM INIT: with lr_backbone=1e-5 and a "
                   f"10-epoch freeze stage, a random-init 'fine-tune' is a different "
                   f"training regime and every run compared against it is invalid.\n"
                   f"  -> put the official SPGFusion checkpoint at {init_ckpt}, or\n"
                   f"  -> train from scratch explicitly (--from_scratch), or\n"
                   f"  -> pass --allow_missing_init 1 if you really want the "
                   f"random-init regime (it will be recorded in the run log).")
            if not allow_missing_init:
                raise FileNotFoundError(msg)
            print("[warn] " + msg)
        else:
            ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt)
            _load_state_dict_safe(net, state, os.path.basename(init_ckpt))
            print(f"[init] use_phys={use_phys} prior_dim={prior_dim}")
    if not os.path.exists(graph_path or ""):
        print(f"[warn] MCGD graph {graph_path!r} not found -> CIG gates start from the "
              f"neutral 0.5 prior; this run's 'e_causal' is entirely learned from data.")
    return net


class CausalTrain:
    def __init__(self, args, cfg):
        self.args = args
        self.fusionNet = build_model(args.graph, args.init_ckpt,
                                     args.freq_decouple, args.hf_consistent, args.use_hof,
                                     args.use_cec, args.use_phys, bool(args.use_cig),
                                     args.hf_threshold, bool(args.allow_missing_init),
                                     role_reduce=args.role_reduce,
                                     hf_threshold_quantile=args.hf_threshold_quantile)
        # balance knobs (see CausalFuse_再平衡方案_v2.md / v3)
        for w in self.fusionNet.cig_wrappers():
            w.assoc_alpha = args.assoc_alpha
            w.min_inject = args.min_inject
            w.scale_preserve = args.scale_preserve
            w.gate.anchor_bias = args.anchor_bias
            # gate fix: causal-strength prior is added after the temperature
            # division so Gumbel annealing sharpens the evidence, not the prior
            w.gate.bias_post_tau = bool(args.gate_bias_post_tau)
        # ---- capacity-matched NON-CAUSAL control (report §4.4 P0) -------------
        # Every module and every parameter stays exactly as in the full model;
        # only the three causal regularisers are neutralised:
        #   lambda_interv -> 0   (no do(Pi=empty) consistency)
        #   lambda_sparse -> 0   (no role-entropy term)
        #   anchor_bias   -> 0   (the gate loses the causal-strength prior b(e))
        # The gate still learns from the task loss alone, so this isolates
        # "causal regularisation" from "capacity / architecture".
        if getattr(args, "no_causal_reg", 0):
            args.lambda_interv = 0.0
            args.lambda_sparse = 0.0
            args.anchor_bias = 0.0
            for w in self.fusionNet.cig_wrappers():
                w.gate.anchor_bias = 0.0
            print("[no_causal_reg] capacity-matched control: all modules kept, "
                  "lambda_interv=0, lambda_sparse=0, anchor_bias=0")
        self._epoch = 1
        self._val_loader_cache = None
        self._role_stats = RoleStats()
        # resolved once so the checkpoint records what the prior actually was
        keep = _prior_channels(args) if args.use_phys else None
        self._prior_channels_spec = "" if keep is None else " ".join(str(c) for c in keep)
        if args.use_phys:
            # innovation base C: analytic imaging prior — no weights, no DINO forwards.
            # prior_mode / prior_seed / prior_channels / prior_drop are the
            # forgery-test + grouped-ablation controls of report §4.1.
            self.model_ex = build_prior(
                mode=args.prior_mode, seed=args.prior_seed, channels=keep).to(device)
        else:
            from model.dino_clip import DINOiser   # lazy: open_clip is only needed here
            self.model_ex = DINOiser(cfg.model).to(device)
            self.model_ex.load_dino()
            self.model_ex.to(device)  # load_dino() creates vit_encoder on CPU; move it too
        self.model_ex.eval()
        self.loss = fusion_loss()
        self.degrade = SensorDegradation(seed=args.seed)
        # optional mixed precision (--amp 1); off by default -> the exact fp32 path
        self.amp = bool(args.amp) and torch.cuda.is_available()
        self.amp_dtype = (torch.bfloat16 if self.amp and torch.cuda.is_bf16_supported()
                          else torch.float16)
        self.scaler = _make_grad_scaler(self.amp and self.amp_dtype == torch.float16)
        if self.amp:
            print(f"[amp] enabled: dtype={self.amp_dtype}")
        self._gate_stats = [0.0, 0.0, 0.0]
        # CCDL: Causal Contrastive Detail Learning
        self.use_ccdl = args.ccdl_ratio > 0
        if self.use_ccdl:
            self.ccdl_loss = CCDLLoss(
                temperature=args.ccdl_temperature,
                use_laplacian=args.ccdl_use_laplacian,
                proj_dim=args.ccdl_proj_dim,
                energy_ratio=args.ccdl_energy_ratio,
                energy_weight=args.ccdl_energy_weight,
                legacy_select=bool(args.ccdl_legacy_select),
                texture_weight=args.ccdl_texture_weight,
                texture_q=args.ccdl_texture_q,
                wavelet_weight=args.ccdl_wavelet_weight,
            ).to(device)
            self.ccdl_sd_loss = CCDLSDLoss(
                temperature=args.ccdl_temperature,
                kernel_size=args.ccdl_kernel_size,
                energy_ratio=args.ccdl_energy_ratio,
                energy_weight=args.ccdl_energy_weight,
                legacy_select=bool(args.ccdl_legacy_select),
                texture_weight=args.ccdl_texture_weight,
                texture_q=args.ccdl_texture_q,
                wavelet_weight=args.ccdl_wavelet_weight,
            ).to(device)
            print(f"[ccdl] enabled: ratio={args.ccdl_ratio}, "
                  f"temperature={args.ccdl_temperature}, "
                  f"laplacian={args.ccdl_use_laplacian}, "
                  f"energy rho={args.ccdl_energy_ratio} w={args.ccdl_energy_weight}, "
                  f"texture_w={args.ccdl_texture_weight} (q={args.ccdl_texture_q}), "
                  f"wavelet_w={args.ccdl_wavelet_weight}, "
                  f"legacy_select={bool(args.ccdl_legacy_select)}")

    def _param_groups(self, joint):
        gate_ids, gate_params = set(), []
        for w in self.fusionNet.cig_wrappers():
            for p in w.gate.parameters():
                gate_ids.add(id(p)); gate_params.append(p)
        if getattr(self.fusionNet, "use_cig", False):
            for p in self.fusionNet.modality_gate.parameters():
                gate_ids.add(id(p)); gate_params.append(p)
        if getattr(self.fusionNet, "use_cec", False):
            # CEC head trains with the gates (so the fine-tune freeze stage
            # and from-scratch joint training both cover it)
            for p in self.fusionNet.cec.parameters():
                gate_ids.add(id(p)); gate_params.append(p)
        backbone = [p for p in self.fusionNet.parameters() if id(p) not in gate_ids]
        # CCDL projection head parameters — treated as backbone (joint training)
        if self.use_ccdl and self.ccdl_loss.proj is not None:
            for p in self.ccdl_loss.parameters():
                gate_ids.add(id(p))
                backbone.append(p)
        for p in backbone:
            p.requires_grad = joint
        groups = [{"params": gate_params, "lr": self.args.lr_gate}]
        if joint:
            groups.append({"params": backbone, "lr": self.args.lr_backbone})
        return groups

    def _autocast(self):
        if not self.amp:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def train_step(self, optimizer, lr_scheduler, image_vi, image_ir):
        self.fusionNet.train()
        clean_vi, clean_ir = image_vi, image_ir
        with torch.no_grad():
            # counterfactual augmentation degrades the INPUT only; the fusion loss
            # below always references the CLEAN pair. Referencing degraded images
            # polluted the gradient/intensity targets and suppressed SF/AG/EI/VIF
            # (see CausalFuse_再平衡方案_v2.md).
            if torch.rand(1).item() < self.args.degrade_p:
                image_vi, image_ir, _ = self.degrade.random(image_vi, image_ir)
            vi_semantic = self.model_ex(image_vi)
            ir_semantic = self.model_ex(image_ir)

        optimizer.zero_grad()
        with self._autocast():
            fused = self.fusionNet(image_vi, image_ir, vi_semantic, ir_semantic)
        fused = fused.float()   # every loss in fp32 (no-op without --amp)
        # Gate roles of THIS forward.  They must be read before the do() forward
        # below, which overwrites every w.last_roles with the roles of the
        # zeroed-prior pass: previously the entropy regulariser (and the logged
        # role shares) silently used the counterfactual pass on intervention steps.
        self._gate_stats = self.gate_stats()
        l_sparse = gate_sparsity_loss(self.fusionNet).to(fused.device).float()

        total, l_ssim, l_grad, l_int, l_color, l_consist = self.loss(
            clean_vi, clean_ir, fused,
            grad_ratio=self.args.grad_ratio, int_ratio1=self.args.int_ratio)
        if (self.args.contrast_ratio > 0 or self.args.sharp_ratio > 0
                or self.args.global_ratio > 0):
            total = total + texture_balance_loss(
                clean_vi, clean_ir, fused,
                contrast_ratio=self.args.contrast_ratio,
                sharp_ratio=self.args.sharp_ratio,
                global_ratio=self.args.global_ratio,
                global_scale=self.args.global_scale)

        # --- P0-2 CEC 注入能量 L2 惩罚 ---
        # 惩罚 CEC 旁路注入的过大能量, 防止平坦区域微弱噪声被过度锐化,
        # 直接压低 MSE 升 PSNR. 仅当 use_cec=True 时, fusionNet 才有 self.cec 属性.
        if self.args.cec_energy_penalty > 0 and hasattr(self.fusionNet, 'cec'):
            e = getattr(self.fusionNet.cec, "_last_energy", None)
            if e is not None:
                total = total + self.args.cec_energy_penalty * e.float()

        # --- CCDL: Causal Contrastive Detail Learning ---
        # Always generate fresh counterfactual negatives from clean inputs,
        # independent of degrade_p, so the negatives are a clean causal
        # intervention rather than confounded with the model's own input.
        l_ccdl = fused.new_zeros(())
        if self.use_ccdl:
            with torch.no_grad():
                # random_with_mode also reports WHICH stream was perturbed.  The
                # other one is returned unchanged, so it must not enter the
                # negative set: the operators here are single-modality by design,
                # and a clean source on both sides of the InfoNCE ratio makes the
                # two terms fight each other.
                (deg_vi_ccdl, deg_ir_ccdl, _mask_ccdl,
                 _mode_ccdl, touched_ccdl) = self.degrade.random_with_mode(
                    clean_vi.clone(), clean_ir.clone())
            # the mode / touched-modality diagnostics surface through
            # ccdl_loss.last (deg_vi / deg_ir) and are logged from there
            # Primary CCDL: Sobel/Laplacian high-frequency contrastive loss
            l_ccdl_sf = self.ccdl_loss(
                image_vi=clean_vi, image_ir=clean_ir,
                image_fused=fused,
                degraded_vi=deg_vi_ccdl, degraded_ir=deg_ir_ccdl,
                degraded_modalities=touched_ccdl)
            # Auxiliary CCDL: local-std contrastive loss (targets SD/EN)
            l_ccdl_sd = self.ccdl_sd_loss(
                image_vi=clean_vi, image_ir=clean_ir,
                image_fused=fused,
                degraded_vi=deg_vi_ccdl, degraded_ir=deg_ir_ccdl,
                degraded_modalities=touched_ccdl)
            l_ccdl = l_ccdl_sf + self.args.ccdl_sd_weight * l_ccdl_sd
            total = total + self.args.ccdl_ratio * l_ccdl

        l_interv = fused.new_zeros(())
        if (self._epoch >= self.args.interv_start_epoch
                and torch.rand(1).item() < self.args.do_p):
            with self._autocast():
                l_interv = intervention_consistency_loss(
                    self.fusionNet, image_vi, image_ir, vi_semantic, ir_semantic, fused,
                    margin=self.args.interv_margin)
            l_interv = l_interv.float()

        loss = total + self.args.lambda_interv * l_interv + self.args.lambda_sparse * l_sparse
        self.scaler.scale(loss).backward()      # plain backward/step when AMP is off
        self.scaler.step(optimizer)
        self.scaler.update()
        lr_scheduler.step()
        return loss, total, l_interv, l_sparse, l_ccdl

    def gate_stats(self):
        import torch as _t
        roles = [w.last_roles.detach().mean(0) for w in self.fusionNet.cig_wrappers()
                 if w.last_roles is not None]
        return _t.stack(roles).mean(0).tolist() if roles else [0, 0, 0]

    def _postproc_config(self):
        """How a checkpoint must be post-processed to reproduce the reported numbers.

        infer_pcfusion.py clamps the fused output to [0, 1] before writing, and both
        evaluation scripts run the gate at the annealed temperature rather than at
        whatever value training happened to end on.  Neither is derivable from the
        weights, so the convention is stored next to them.
        """
        return {"gate_temperature": 0.1, "clamp": [0.0, 1.0]}

    def _cig_config(self):
        """Everything needed to rebuild + post-process this run's checkpoint.

        A new key here must also be restored by ``causal.cig.apply_cig_config``
        (evaluation) and consumed by the evaluation code; otherwise a
        trained run is evaluated under different settings than it was trained
        with, which is the failure mode this dict exists to prevent.
        """
        a = self.args
        return {"structure_version": STRUCTURE_VERSION,
                "role_reduce": getattr(a, "role_reduce", "mean"),
                "use_cig": bool(a.use_cig),
                "gate_bias_post_tau": bool(a.gate_bias_post_tau),
                "freq_decouple": bool(a.freq_decouple), "hf_consistent": bool(a.hf_consistent),
                "hf_threshold": bool(a.hf_threshold),
                "hf_threshold_quantile": float(a.hf_threshold_quantile),
                "no_causal_reg": bool(a.no_causal_reg),
                "use_hof": bool(a.use_hof), "use_cec": bool(a.use_cec),
                "use_phys": bool(a.use_phys),
                # PPR identity: the forgery / grouped-ablation settings must travel
                # with the weights, or evaluating a shuffled-prior run would
                # silently rebuild a normal prior (different model!).
                "prior_mode": str(a.prior_mode),
                "prior_seed": int(a.prior_seed),
                "prior_channels": self._prior_channels_spec,
                "prior_drop": str(getattr(a, "prior_drop", "") or ""),
                "global_scale": a.global_scale,
                "scale_preserve": a.scale_preserve, "assoc_alpha": a.assoc_alpha,
                "min_inject": a.min_inject, "anchor_bias": a.anchor_bias,
                # CCDL config
                "ccdl_ratio": a.ccdl_ratio, "ccdl_temperature": a.ccdl_temperature,
                "ccdl_use_laplacian": bool(a.ccdl_use_laplacian),
                "ccdl_proj_dim": a.ccdl_proj_dim,
                "ccdl_kernel_size": a.ccdl_kernel_size,
                "ccdl_sd_weight": a.ccdl_sd_weight,
                "ccdl_energy_ratio": a.ccdl_energy_ratio,
                "ccdl_energy_weight": a.ccdl_energy_weight,
                "ccdl_texture_weight": float(a.ccdl_texture_weight),
                "ccdl_texture_q": float(a.ccdl_texture_q),
                "ccdl_wavelet_weight": float(a.ccdl_wavelet_weight),
                "ccdl_legacy_select": bool(a.ccdl_legacy_select)}

    def _val_loader(self):
        if self._val_loader_cache is None:
            ds = Fusion_dataset('val', ir_path=self.args.val_ir, vi_path=self.args.val_vi)
            self._val_loader_cache = DataLoader(ds, batch_size=1, shuffle=False,
                                                num_workers=2, pin_memory=True)
        return self._val_loader_cache

    @torch.no_grad()
    def quick_validate(self):
        """P0-2: metric-based model selection on a small val subset, evaluated
        with the cold gate (tau=0.1) regardless of the current anneal state."""
        from causal.quick_val import quick_scores, selection_score
        net = self.fusionNet
        net.eval()
        wraps = net.cig_wrappers()
        old_tau = float(wraps[0].gate.tau) if wraps else 1.0
        net.set_gate_temperature(0.1)
        agg, n = {}, 0
        # per-level / per-modality role statistics (report §4.2).  Collected on
        # the SAME val pass so it costs nothing extra; written into the
        # checkpoint's val_metrics and dumped as JSON at the end of training.
        self._role_stats = RoleStats()
        for vi, ir, _ in self._val_loader():
            vi, ir = vi.to(device), ir.to(device)
            fused = net(vi, ir, self.model_ex(vi), self.model_ex(ir)).clamp(0, 1)
            for k, v in quick_scores(fused, vi, ir).items():
                agg[k] = agg.get(k, 0.0) + v
            self._role_stats.update(net, scene="val")
            n += 1
            if n >= self.args.val_n:
                break
        net.set_gate_temperature(old_tau)
        net.train()
        m = {k: v / max(n, 1) for k, v in agg.items()}
        m["score"] = selection_score(m)
        return m

    def train(self):
        if self.args.from_scratch:
            print(f"[regime] FROM SCRATCH: random init, no freeze stage, "
                  f"lr_backbone={self.args.lr_backbone:g}.  These numbers are NOT comparable "
                  f"to fine-tuned runs - a whole ablation campaign must use one regime.")
        else:
            print(f"[regime] FINE-TUNE from {self.args.init_ckpt} (freeze "
                  f"{self.args.freeze_epochs} ep, lr_backbone={self.args.lr_backbone:g}).")
        train_dataset = Fusion_dataset('train')
        print("training dataset length: {}".format(len(train_dataset)))
        train_loader = DataLoader(train_dataset, batch_size=self.args.batch_size, shuffle=True,
                                  num_workers=self.args.num_workers, pin_memory=True, drop_last=True)
        ep_iter = len(train_loader)
        total_epochs = self.args.epoch
        writer = SummaryWriter(os.path.join(
            self.args.summary_dir, 'CausalFuse' + datetime.now().strftime("%Y%m%d_%H%M%S")))
        os.makedirs(self.args.savePTH, exist_ok=True)

        global_step, best = 0, float('inf')
        best_val = float('-inf')
        # bestval only tracks post-intervention epochs; short runs fall back to
        # selecting among their final epochs
        val_start_eff = min(self.args.val_start, total_epochs)
        joint = self.args.from_scratch  # from scratch: joint training from epoch 1
        if not joint and not self._param_groups(True)[0]["params"]:
            # ablation without CIG and CEC has no gate-only params -> the freeze
            # stage would create an empty optimizer; go straight to joint tuning
            print("[stage 1] no gate params (use_cig=0, use_cec=0): skipping freeze stage")
            joint = True
        optimizer = optim.AdamW(self._param_groups(joint), weight_decay=5e-2)
        lr_scheduler = create_lr_scheduler(optimizer, ep_iter, total_epochs, warmup=True)

        for epoch in range(1, total_epochs + 1):
            self._epoch = epoch
            if not joint and epoch > self.args.freeze_epochs:
                joint = True
                optimizer = optim.AdamW(self._param_groups(joint), weight_decay=5e-2)
                lr_scheduler = create_lr_scheduler(optimizer, ep_iter,
                                                   total_epochs - self.args.freeze_epochs, warmup=True)
                print(f"[stage 2] joint fine-tuning from epoch {epoch}")
            # gumbel temperature anneal 1.0 -> 0.1
            tau = max(0.1, 1.0 - 0.9 * (epoch - 1) / max(total_epochs - 1, 1))
            self.fusionNet.set_gate_temperature(tau)

            loop = tqdm(train_loader, file=sys.stdout)
            ep_loss, cnt = 0.0, 0
            for image_vis, image_ir, _names in loop:
                global_step += 1
                loss, l_fusion, l_interv, l_sparse, l_ccdl = self.train_step(
                    optimizer, lr_scheduler, image_vis.to(device), image_ir.to(device))
                ep_loss += float(loss.item()); cnt += 1
                anchor, assoc, noise = self.gate_stats()
                desc = (f"[ep {epoch} tau={tau:.2f}] loss {loss:.3f} fus {l_fusion:.3f} "
                        f"do {float(l_interv):.4f} sp {float(l_sparse):.4f}")
                if self.use_ccdl:
                    desc += (f" ccdl {float(l_ccdl):.4f}"
                             f"(ir+ {self.ccdl_loss.last.get('ir_pos_frac', 0):.2f})")
                desc += f" gate a/s/n {anchor:.2f}/{assoc:.2f}/{noise:.2f}"
                loop.desc = desc
                if global_step % 50 == 0:
                    writer.add_scalar("loss/total", float(loss), global_step)
                    writer.add_scalar("loss/interv", float(l_interv), global_step)
                    if self.use_ccdl:
                        writer.add_scalar("loss/ccdl", float(l_ccdl), global_step)
                        for k, v in self.ccdl_loss.last.items():
                            # Diagnostics must never be able to kill a multi-hour run:
                            # add_scalar raises deep inside numpy on a non-numeric
                            # value, and self.last is assembled at several call sites.
                            if isinstance(v, bool) or not isinstance(v, (int, float)):
                                continue
                            writer.add_scalar(f"ccdl/{k}", float(v), global_step)
                    writer.add_scalars("gate/roles", {"anchor": anchor, "assoc": assoc,
                                                      "noise": noise}, global_step)
            avg = ep_loss / max(cnt, 1)
            improved = avg < best
            best = min(best, avg)
            print(f"[epoch {epoch}] avg loss {avg:.6f} best {best:.6f} improved={improved}")

            # P0-2: metric-based validation & best-model tracking
            if epoch % self.args.val_every == 0 or epoch == total_epochs:
                vm = self.quick_validate()
                print(f"[val ep {epoch}] ssim {vm['ssim']:.4f} sf {vm['sf']:.2f} "
                      f"sd {vm['sd']:.2f} vif {vm['vif']:.4f} score {vm['score']:.4f}")
                for k, v in vm.items():
                    # same guard as the CCDL diagnostics: a logging payload must not
                    # be able to abort the run on a non-numeric entry
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        continue
                    writer.add_scalar(f"val/{k}", float(v), epoch)
                if epoch >= val_start_eff and vm["score"] > best_val:
                    best_val = vm["score"]
                    path = os.path.join(self.args.savePTH, "causalfuse_bestval.pth")
                    torch.save({"model": self.fusionNet.state_dict(), "ep": epoch,
                                "val_metrics": vm, "graph": self.args.graph,
                                "cig_config": self._cig_config(),
                                "postproc": self._postproc_config()}, path)
                    print(f"saved {path} (best val score)")

            # ---- checkpoint policy -------------------------------------------------
            #   periodic ladder : save_start, save_start+save_every, ..., total_epochs
            #                     (default 60, 70, 80, ..., 120)
            #   bestval         : metric-selected on the val split, whenever the score
            #                     improves (from val_start on)
            #   latest          : ONE rolling file, overwritten every epoch -> crash
            #                     protection without piling up files
            #   improved        : OPT-IN.  Snapshots every new best TRAINING loss.  Off
            #                     by default: on a from-scratch run the epoch-average
            #                     loss falls almost every epoch, so this used to write
            #                     ~1 file per epoch and bury the 60/70/.../120 ladder.
            force_save = (epoch >= self.args.save_start and epoch % self.args.save_every == 0)
            want_snapshot = force_save or epoch == total_epochs
            if self.args.save_improved and improved:
                want_snapshot = True
            if want_snapshot:
                path = os.path.join(self.args.savePTH, f"causalfuse_ep{epoch}.pth")
                torch.save({"model": self.fusionNet.state_dict(), "ep": epoch,
                            "avg_loss": avg, "graph": self.args.graph,
                            "cig_config": self._cig_config(),
                            "postproc": self._postproc_config()}, path)
                print(f"saved {path}")
            if self.args.keep_latest:
                torch.save({"model": self.fusionNet.state_dict(), "ep": epoch,
                            "avg_loss": avg, "graph": self.args.graph,
                            "cig_config": self._cig_config(),
                            "postproc": self._postproc_config()},
                           os.path.join(self.args.savePTH, "causalfuse_latest.pth"))
        self._dump_role_stats()
        writer.close()

    def _dump_role_stats(self):
        """Write per-level / per-modality gate-role shares next to the checkpoints.

        Report §4.2 asks for "各场景、各层的 anchor/assoc/noise 激活比例" so the
        gate's decision can be checked after training.  The training log only has
        a single batch triple, which is not enough to answer "which level treats
        the prior as noise".  Written as JSON so the ablation aggregator and any
        figure script can read it without re-running the model.
        """
        try:
            s = self._role_stats.summary()
        except Exception as e:                                   # noqa: BLE001
            print(f"[role_stats] skipped ({e!r})")
            return
        if not s or s.get("n_observations", 0) == 0:
            print("[role_stats] no gate (use_cig=0) -> nothing to report")
            return
        p = os.path.join(self.args.savePTH, "role_stats.json")
        try:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(s, f, indent=2, ensure_ascii=False)
            print(f"[role_stats] per-level role shares -> {p}")
            for lvl, v in s.get("by_level", {}).items():
                print(f"  {lvl}: anchor {v['anchor']:.3f}  assoc {v['assoc']:.3f}  "
                      f"noise {v['noise']:.3f}")
        except OSError as e:
            print(f"[role_stats] could not write {p}: {e!r}")


def parse_args():
    p = argparse.ArgumentParser(description='CausalFuse training on SPGFusion')
    p.add_argument('--epoch', type=int, default=120,
                   help='total epochs; keep >= interv_start_epoch (80) so the '
                        'intervention phase actually runs (official schedule 120)')
    p.add_argument('--freeze_epochs', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--lr_gate', type=float, default=1e-4)
    p.add_argument('--lr_backbone', type=float, default=1e-5)
    p.add_argument('--lambda_interv', type=float, default=0.02)
    p.add_argument('--lambda_sparse', type=float, default=0.01)
    p.add_argument('--interv_margin', type=float, default=0.02)
    p.add_argument('--do_p', type=float, default=0.3, help='prob of do(semantic=null) step')
    p.add_argument('--degrade_p', type=float, default=0.2, help='prob of degraded-input augmentation')
    # --- balance knobs (metric-balance plan) ---
    p.add_argument('--assoc_alpha', type=float, default=0.5,
                   help='semantic weight for the assoc role (was 0.3)')
    p.add_argument('--anchor_bias', type=float, default=2.0,
                   help='scale of e_causal bias toward anchor role (was 1.0)')
    p.add_argument('--gate_bias_post_tau', type=int, default=1,
                   help='1: role = softmax(logits/tau + b(e)) — the causal-strength prior is '
                        'added AFTER the temperature so annealing cannot amplify it '
                        '(fixes the all-anchor collapse at tau=0.1); 0: legacy '
                        'softmax((logits + b(e))/tau) for the ablation table')
    p.add_argument('--min_inject', type=float, default=0.2,
                   help='floor on per-level semantic injection weight (0 disables)')
    p.add_argument('--role_reduce', type=str, default='mean', choices=['mean', 'ir', 'vi'],
                   help='how the per-level gate roles are aggregated across the two '
                        'modalities before they are read by the intervention loss, the '
                        'sparsity loss, the logged role shares and the CEC gain. '
                        '"mean" (default) averages the visible and infrared role '
                        'distributions, matching the manuscript. "ir" reproduces the '
                        'behaviour of runs made before 2026-10-09, where the second '
                        '(infrared) call silently overwrote the first: pass it only to '
                        'resume a campaign that was started under that protocol, since '
                        'mixing the two in one table is not allowed.')
    p.add_argument('--interv_start_epoch', type=int, default=80,
                   help='epoch to enable the do(semantic=null) intervention loss')
    # P3-v2 权重重平衡 (基于821_2结果二次调优):
    #   观察: SF/AG/SD/EN如期上涨, 但PSNR从17.79掉到16.72 (MSE +28%), 因为
    #         "增强型权重过度放大了平坦区域的微弱噪声 -> 像素级与源距离爆炸".
    #   新策略: 
    #     int_ratio 4 -> 5.5   (P0-1: 重新加强强度贴近, 直接压低MSE换回PSNR)
    #     grad_ratio 20不变     (保持SF/AG推力)
    #     contrast 3.5不变     (保持SD/EN)
    #     sharp 2.5不变
    #     global 3.5 -> 2.5    (P1-2: 让SD铰链放松一些, 避免强制std超源40%导致溢出伪影)
    #     global_scale 1.4 ->1.3 (P1-2: SD目标从超源40% -> 30%, 回落1点SD换PSNR)
    p.add_argument('--grad_ratio', type=float, default=20.0,
                   help='gradient loss weight (keeps P3 tuned=20; drives SF/AG/EI)')
    p.add_argument('--int_ratio', type=float, default=5.5,
                   help='intensity loss weight (P0-1: 4 -> 5.5, 加强贴近降低MSE换回PSNR)')
    p.add_argument('--contrast_ratio', type=float, default=3.5,
                   help='stage-2 local-contrast match loss weight (keeps P3=3.5; SD/EN)')
    p.add_argument('--sharp_ratio', type=float, default=2.5,
                   help='stage-2 laplacian sharpness match loss weight (keeps P3=2.5; SF/AG/EI)')
    p.add_argument('--global_ratio', type=float, default=2.5,
                   help='whole-image std hinge loss weight (P1-2: 3.5 -> 2.5, 放松SD铰链)')
    p.add_argument('--global_scale', type=float, default=1.3,
                   help='hinge target = global_scale * max(source std). P1-2: 1.4 -> 1.3')
    # --- v3 innovation-side knobs ---
    p.add_argument('--use_cig', type=int, default=1,
                   help='CIG causal intervention gating (1 on, 0 = plain CSAF path as in '
                        'official SPGFusion; used by the ablation grid)')
    p.add_argument('--freq_decouple', type=int, default=1,
                   help='C1: gate only the low-freq/semantic pathway, preserve cross-modal '
                        'max high-freq (1 on, 0 off)')
    p.add_argument('--hf_consistent', type=int, default=0,
                   help='C1 rollback: sign-consistency filter on the high-freq pathway '
                        '(set 1 if Nabf>0.035)')
    p.add_argument('--hf_threshold', type=int, default=1,
                   help='C1 sub-ablation: 1 = soft-threshold the high-freq pathway '
                        '(k=0.3*global std) so flat-region quantisation noise degrades to '
                        'the two-source mean; 0 = keep the bypass but use the plain '
                        'per-pixel max.  Only meaningful with --freq_decouple 1.  Use 0 to '
                        'separate "the bypass exists" from "the bypass is thresholded".')
    p.add_argument('--use_hof', type=int, default=1,
                   help='HOF: high-order fusion operator (SHIP CVPR24) replacing the '
                        'first-order concat+1x1 fusion at all 4 levels (1 on, 0 off)')
    p.add_argument('--use_cec', type=int, default=1,
                   help='CEC texture branch: output-side source-evidence injection that '
                        'bypasses the smoothing decoder trunk (drives SF/AG/EI; 1 on, 0 off)')
    p.add_argument('--use_phys', type=int, default=1,
                   help='innovation base C: 4-ch analytic physical SCM prior (illumination/'
                        'contrast/texture/salience) replaces the DINO/CLIP semantic prior '
                        '(1 on, 0 = official DINO semantics)')
    p.add_argument('--scale_preserve', type=float, default=1.0,
                   help='C3: CSAF output std realignment strength (0 off, 1 full; drop to 0.5 if unstable)')
    # --- CCDL: Causal Contrastive Detail Learning ---
    # P3 CCDL 权重升级: ratio 0.5->0.8, sd_weight 0.3->0.6. 温度默认已在 ccdl_loss.py 改到 0.1,
    # 正样本超源已在 ccdl_loss.py 内部默认 pos_scale=1.2, 所以 CLI 参数温度保留默认但仅作为
    # 用户手动覆盖用; 实际的 CCDLLoss / CCDLSDLoss 类自身 default 已升级.
    p.add_argument('--ccdl_ratio', type=float, default=0.8,
                   help='CCDL contrastive detail loss weight; P3 tuned 0.5 -> 0.8. '
                        'Directly targets EN/AG/SF/SD via contrastive learning '
                        'with physically-grounded counterfactual negatives.')
    p.add_argument('--ccdl_temperature', type=float, default=0.1,
                   help='Softmax temperature for InfoNCE. P3 tuned 0.07 -> 0.1.')
    p.add_argument('--ccdl_use_laplacian', type=int, default=0,
                   help='Use Laplacian instead of Sobel for CCDL feature extraction.')
    p.add_argument('--ccdl_proj_dim', type=int, default=128,
                   help='Projection head dimension for CCDL (0 = no projection).')
    p.add_argument('--ccdl_kernel_size', type=int, default=9,
                   help='Kernel size for CCDL-SD local-std contrastive loss.')
    p.add_argument('--ccdl_sd_weight', type=float, default=0.6,
                   help='Weight of the auxiliary CCDL-SD (local-std) loss. P3 tuned 0.3 -> 0.6.')
    p.add_argument('--ccdl_energy_ratio', type=float, default=1.2,
                   help='rho of the CCDL energy hinge ReLU(rho - eta_f/eta_*): the fused '
                        'high-frequency energy must exceed rho x the strongest source '
                        '(replaces the old pos_scale, which normalisation cancelled)')
    p.add_argument('--ccdl_energy_weight', type=float, default=1.0,
                   help='weight of the CCDL energy hinge inside the CCDL term (0 disables)')
    p.add_argument('--ccdl_legacy_select', type=int, default=0,
                   help='1 = pre-fix CCDL: positive source chosen on L2-normalised embeddings '
                        '(always visible) and no energy hinge; ablation only')
    # --- P0 噪声感知 / 小波稀疏 (报告 §4.3) ---
    p.add_argument('--ccdl_texture_weight', type=float, default=0.0,
                   help='0 (default) = legacy global energy hinge; 1 = enforce the '
                        'beyond-the-source requirement only where the source has real '
                        'texture, so flat regions are not pushed to amplify quantisation '
                        'noise (the genuine half of the report\'s "noise-aware" request). '
                        'The hinge stays LINEAR: squaring zeroes the gradient at the '
                        'boundary and was rejected on that basis.')
    p.add_argument('--ccdl_texture_q', type=float, default=0.5,
                   help='quantile that splits texture from flat in the support map')
    p.add_argument('--ccdl_wavelet_weight', type=float, default=0.0,
                   help='weight of the wavelet-like sparsity penalty on the fused HF band '
                        '(0 disables; L1/L2 ratio over two dilated scales)')
    # --- PPR 伪造检验 / 分组消融 (报告 §4.1) ---
    p.add_argument('--prior_mode', type=str, default='normal',
                   choices=list(PhysicalPrior.MODES) + ['drop'],
                   help='physical-prior forgery test: normal | shuffle | noise | zero. '
                        '"shuffle" keeps every channel marginal and destroys spatial '
                        'alignment; "noise" matches first two moments; "zero" is the '
                        'do(Pi=empty) forward. All are seeded by --prior_seed.')
    p.add_argument('--prior_seed', type=int, default=3407,
                   help='seed for --prior_mode shuffle/noise (fixed => reproducible control)')
    p.add_argument('--prior_channels', type=str, default='',
                   help='explicit channel subset, e.g. "0 1 2 9 10 11 12" (empty = all 16)')
    p.add_argument('--prior_drop', type=str, default='',
                   choices=[''] + sorted(PhysicalPrior.CHANNEL_GROUPS),
                   help='drop one prior GROUP (grouped ablation; individual channels in a '
                        'scale triple correlate at r>0.95 so per-channel LOO cannot attribute)')
    # --- CIG adaptive threshold / capacity-matched control (报告 §4.2, §4.4) ---
    p.add_argument('--hf_threshold_quantile', type=float, default=0.0,
                   help='0 (default) = legacy 0.3*sigma threshold; 0<q<1 = adaptive '
                        'QUANTILE threshold: the top (1-q) fraction of |HF| pixels is '
                        'routed to the evidence path, so the fraction is scene-independent')
    p.add_argument('--no_causal_reg', type=int, default=0,
                   help='1 = capacity-matched NON-CAUSAL control: keep every module and '
                        'parameter (CIG / MSFD / CEC / all gates) but set lambda_interv=0, '
                        'lambda_sparse=0 and anchor_bias=0. The only difference from the '
                        'full model is then the causal regularisation itself.')
    # --- P0-2 CEC 能量惩罚 (抑制平坦噪声过度放大 → 直接压低MSE, 升PSNR) ---
    p.add_argument('--cec_energy_penalty', type=float, default=0.05,
                   help='L2 regularization weight on CEC injection magnitude. '
                        'P0-2 (new, default 0.05): penalizes over-sharpening of flat '
                        'regions that inflates MSE and drags PSNR down. Set 0 to disable.')
    # --- P0 infrastructure ---
    p.add_argument('--save_start', type=int, default=60)
    p.add_argument('--save_every', type=int, default=10)
    p.add_argument('--save_improved', type=int, default=0,
                   help='1 = also snapshot every new best TRAINING loss (the old default '
                        'behaviour).  Leave at 0 on a from-scratch run: the epoch-average '
                        'loss falls almost every epoch, so it writes ~1 file per epoch.')
    p.add_argument('--keep_latest', type=int, default=1,
                   help='1 (default) = keep a single rolling causalfuse_latest.pth, '
                        'overwritten every epoch, so a crash before --save_start does not '
                        'lose the run. 0 = write nothing between the periodic saves.')
    p.add_argument('--val_every', type=int, default=10)
    p.add_argument('--val_start', type=int, default=80,
                   help='epoch from which bestval snapshots are tracked, so model selection '
                        'only considers post-intervention checkpoints; clamped to --epoch')
    p.add_argument('--val_n', type=int, default=20)
    p.add_argument('--val_ir', type=str, default='assets/data/MSRS/test/ir')
    p.add_argument('--val_vi', type=str, default='assets/data/MSRS/test/vi')
    p.add_argument('--graph', type=str, default='causal/graph_m3fd.json')
    p.add_argument('--init_ckpt', type=str, default='CHECKPOINT/best_model_1.pth')
    p.add_argument('--allow_missing_init', type=int, default=0,
                   help='1 = permit a missing --init_ckpt and continue from random init '
                        '(logged as a warning); 0 (default) = abort with an explanation.  '
                        'A random-init run under the fine-tune schedule is a DIFFERENT '
                        'training regime and is not comparable to fine-tuned runs.')
    p.add_argument('--savePTH', type=str, default='savePTH_causal')
    p.add_argument('--summary_dir', type=str, default='log')
    p.add_argument('--amp', type=int, default=0,
                   help='1 = CUDA mixed precision for the forward pass (bfloat16 when the GPU '
                        'supports it, else float16); every loss stays fp32. 0 (default) = the '
                        'exact fp32 path. Ignored when CUDA is unavailable.')
    p.add_argument('--config', default='clip_dinoiser.yaml')
    p.add_argument('--from_scratch', action='store_true',
                   help='train backbone+gates jointly from random init (no checkpoint, no freeze stage)')
    p.add_argument('--seed', type=int, default=3407)
    args = p.parse_args()
    if args.from_scratch:
        args.init_ckpt = ''
        args.freeze_epochs = 0
        args.lr_backbone = 1e-4   # official SPGFusion lr
        if args.epoch < 100:
            print(f"[warn] from-scratch with only {args.epoch} epochs; "
                  f"official SPGFusion trains 120. Consider --epoch 120.")
    # ---- schedule sanity: silent no-ops are the #1 way an ablation table lies ----
    if args.interv_start_epoch > args.epoch:
        print(f"[warn] interv_start_epoch={args.interv_start_epoch} > epoch={args.epoch}: "
              f"the do(semantic=null) intervention loss will NEVER activate.  Any run "
              f"differing only in --lambda_interv / --do_p is then IDENTICAL to the full "
              f"model (e.g. 'CIG without intervention loss' becomes a no-op row).  "
              f"Either raise --epoch to >= {args.interv_start_epoch}, or lower "
              f"--interv_start_epoch.")
    if args.val_start > args.epoch:
        print(f"[warn] val_start={args.val_start} > epoch={args.epoch}: bestval snapshots "
              f"are clamped to the final epoch -> no post-intervention model selection. "
              f"Checkpoint picked will be the last epoch.")
    print(f"[sched] epoch={args.epoch} freeze={args.freeze_epochs} "
          f"interv_start={args.interv_start_epoch} val_start={args.val_start} "
          f"save_start={args.save_start} val_every={args.val_every}")
    return args


if __name__ == '__main__':
    args = parse_args()
    torch.manual_seed(args.seed)
    initialize(config_path="configs", version_base=None)
    cfg = compose(config_name=args.config)
    CausalTrain(args, cfg).train()

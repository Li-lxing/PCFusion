# coding: utf-8
"""Checkpoint compatibility gates for evaluation.

``strict=False`` is not a compatibility check.  On its own it tolerates three
very different situations:

  (a) checkpoint tensors the model does not have   -- benign (e.g. dropped EMA);
  (b) model tensors the checkpoint does not have   -- they stay at their RANDOM
      initialisation, so the submodule is simply not the trained one;
  (c) tensors present on both sides with different shapes -- silently skipped.

Only (a) is harmless.  A run that takes (b) or (c) is not a reproduction of the
trained model, yet it still produces a full metric table, which is how a
"partially loaded" model ends up being compared against published numbers.

``load_checked`` enforces three gates for *formal evaluation*:

  * structure version  - the forward computation that produced the checkpoint
                         must match the one that is loading it;
  * parameter coverage - every model tensor must come from the checkpoint;
  * shape agreement    - no tensor may be copied across differing shapes.

Transfer loading during training (``train_pcfusion.py --init_ckpt``) is a
different operation with different rules -- there a partial load is the whole
point -- and must NOT go through this function.
"""
from .cig import STRUCTURE_VERSION

# Buffers that carry bookkeeping rather than learned weights; a checkpoint that
# lacks them is still an exact reproduction.
_BENIGN_PREFIXES = ("num_batches_tracked",)

# Versions this implementation can still evaluate faithfully, provided the
# matching compatibility settings are in effect.
#
#   1  was written before versioning existed: no `structure_version` key but a
#      `cig_config` present.  Its forward computation differs from v2 only in
#      places that are either training-only (Gumbel replay, CCDL negative
#      selection) or reproducible through a restore flag (the modality
#      aggregation of the gate roles, restored as role_reduce="ir"), plus one
#      combination that used to raise instead of run.  Evaluating it under v2 is
#      therefore exact *if* the legacy flags are applied -- which
#      causal.cig.apply_cig_config does by default when the key is absent.
#      Roll-forwards and ISS are both pure-eval operations and are unaffected.
_LEGACY_OK = (1,)


def describe_checkpoint(ckpt):
    """Return (cig_config, structure_version) without loading anything.

    ``structure_version`` is None both for a plain state_dict (the official
    weights: no cig_config at all) and for a pre-versioning CausalFuse
    checkpoint; ``effective_version`` in the audit stats disambiguates.
    """
    cig_cfg = ckpt.get("cig_config", {}) if isinstance(ckpt, dict) else {}
    return cig_cfg, cig_cfg.get("structure_version")


def audit_load(net, ckpt, require_version=True):
    """Compare a checkpoint against ``net`` without mutating either.

    Returns (matched_state_dict, problems, stats).
    """
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cig_cfg, ver = describe_checkpoint(ckpt)
    own = net.state_dict()

    shape_bad = [k for k in sd if k in own and own[k].shape != sd[k].shape]
    matched = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    missing = [k for k in own
               if k not in matched and not k.startswith(_BENIGN_PREFIXES)]
    unexpected = [k for k in sd if k not in own]

    # effective version: None = plain/official state_dict (no structural claim),
    # 1 = pre-versioning CausalFuse checkpoint, int = as recorded.
    if not cig_cfg:
        eff_ver = None
    elif ver is None:
        eff_ver = 1
    else:
        eff_ver = int(ver)
    legacy = eff_ver is not None and eff_ver != STRUCTURE_VERSION

    problems = []
    if require_version and eff_ver is not None and eff_ver not in (STRUCTURE_VERSION, *_LEGACY_OK):
        problems.append(
            f"structure version {eff_ver} is not supported by this implementation "
            f"(current {STRUCTURE_VERSION}); its forward computation cannot be reproduced")
    if shape_bad:
        problems.append(f"{len(shape_bad)} tensor(s) present on both sides with different "
                        f"shapes, e.g. {shape_bad[:3]}")
    if missing:
        problems.append(f"{len(missing)} model tensor(s) absent from the checkpoint and "
                        f"therefore left at random init, e.g. {missing[:3]}")

    stats = {"matched": len(matched), "total_sd": len(sd), "missing": missing,
             "shape_bad": shape_bad, "unexpected": unexpected, "version": eff_ver,
             "legacy": legacy, "cig_config": cig_cfg}
    return matched, problems, stats


def load_checked(net, ckpt, tag="[load]", allow_partial=False, require_version=True,
                 example_k=None):
    """Audit, then load.  Raises unless the load is an exact reproduction.

    Parameters
    ----------
    allow_partial : opt-in escape hatch for exploratory runs.  The problems are
        printed as warnings and the mismatched tensors are skipped; anything
        produced this way must NOT enter the comparison tables.
    require_version : set False only for checkpoints known to predate versioning
        (e.g. the official SPGFusion weights), and only when the parameter
        coverage gate still passes in full -- a complete parameter match is a
        stronger guarantee than a version tag.
    """
    matched, problems, stats = audit_load(net, ckpt, require_version=require_version)
    src = f" ({stats['matched']}/{stats['total_sd']} tensors" \
          f", version={stats['version']})"
    if problems:
        detail = "\n  - ".join(problems)
        if not allow_partial:
            raise RuntimeError(
                f"{tag} REFUSING a partial load:\n  - {detail}\n"
                f"  A partially loaded model is not the trained model: the skipped "
                f"tensors keep their random initialisation and any metric computed "
                f"from it is meaningless as a reproduction.\n"
                f"  Check that the flags match the run (use_cig / use_phys / use_cec / "
                f"freq_decouple / hf_consistent / hf_threshold / role_reduce), or pass "
                f"allow_partial=True to make the comparison exploratory only.")
        print(f"{tag} [warn] ALLOWING a partial load (exploratory only):\n  - {detail}")
    net.load_state_dict(matched, strict=False)
    print(f"{tag} loaded {stats['matched']}/{stats['total_sd']} tensors"
          f"{src}, unexpected={len(stats['unexpected'])}")
    if stats["legacy"]:
        print(f"{tag} [note] checkpoint structure version {stats['version']} predates this "
              f"implementation (current {STRUCTURE_VERSION}).  The load is complete, and the "
              f"forward computation is reproducible ONLY through the legacy restore flags "
              f"(causal.cig.apply_cig_config defaults role_reduce='ir' when the key is "
              f"absent).  Record the version with any number you publish from it.")
    return stats

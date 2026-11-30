# coding: utf-8
"""Lightweight stand-in for the ``mmsegmentation`` package.

WHY THIS EXISTS
---------------
``model/clip_text.py`` and ``model/dino_clip.py`` both do ``from mmseg.ops import
resize``.  The real distribution is not installed here on purpose: pip installing
``mmsegmentation`` pulls ``mmcv-full``, whose pinned torch conflicts with the
torch build this project is validated against, and that has broken working runs
before.  Installing the real package to satisfy two imports is not a good trade.

WHAT IT REPLACES
----------------
``mmseg.ops.wrappers.resize`` in mmsegmentation 0.30.0 is a thin wrapper around
``F.interpolate``: it forwards ``size`` / ``scale_factor`` / ``mode`` /
``align_corners`` unchanged and only adds an optional warning about the
``align_corners`` sampling-grid convention.  The reimplementation below is
numerically identical to it -- the warning is reproduced too, but it never
changes the returned tensor, so any difference could only be cosmetic.

Only two call sites exist in this project, both plain 4-D bilinear/nearest
interpolations:
    Clip_Text.resize_pos_embed   -> resize(pos_embed_weight, size=..., mode=...)
    Dino_Clip.compute_weighted_pool -> resize(input=..., size=(h, w), mode='bilinear')

KEEP IT IN THE REPO
-------------------
This package lived only in the working tree of an earlier AutoDL instance and
was lost when the instance was rebuilt, which made every ``--use_phys 0`` run die
at import.  It is committed to the project tree now so a fresh checkout works.
"""
from . import ops
from .ops import resize

__all__ = ["ops", "resize"]
__version__ = "0.0.0-shim"

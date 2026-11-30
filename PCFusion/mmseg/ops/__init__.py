# coding: utf-8
"""Minimal stand-in for ``mmseg.ops`` -- see mmseg/ops/wrappers.py for the why.

Only ``resize`` is provided, because it is the only symbol the fusion model
imports (model/clip_text.py, model/dino_clip.py).
"""
from .wrappers import resize

__all__ = ["resize"]

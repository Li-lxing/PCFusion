# coding: utf-8
"""``resize`` -- drop-in reimplementation of mmsegmentation's wrapper.

Signature and behaviour follow ``mmseg/ops/wrappers.py`` in mmsegmentation
0.30.0.  The original body is:

    if warning and size is not None and align_corners:
        input_h, input_w = tuple(int(x) for x in input.shape[2:])
        output_h, output_w = tuple(int(x) for x in size)
        if output_h > input_h or output_w > input_w:
            if ((output_h > 1 and output_w > 1 and input_h > 1 and input_w > 1)
                    and (output_h - 1) % (input_h - 1)
                    and (output_w - 1) % (input_w - 1)):
                warnings.warn(...)
    return F.interpolate(
        input, size=size, scale_factor=scale_factor, mode=mode,
        align_corners=align_corners)

so the tensor that comes back is exactly ``F.interpolate``'s output; the warning
is advisory only.
"""
import warnings

import torch.nn.functional as F

__all__ = ["resize"]


def resize(input, size=None, scale_factor=None, mode="nearest",
           align_corners=None, warning=True):
    """Resize ``input`` to ``size`` / by ``scale_factor`` via ``F.interpolate``.

    ``input`` is accepted positionally or by keyword, matching the two call
    styles used in this project.
    """
    if warning and size is not None and align_corners:
        input_h, input_w = tuple(int(x) for x in input.shape[2:])
        output_h, output_w = tuple(int(x) for x in size)
        if output_h > input_h or output_w > input_w:
            if ((output_h > 1 and output_w > 1 and input_h > 1 and input_w > 1)
                    and (output_h - 1) % (input_h - 1)
                    and (output_w - 1) % (input_w - 1)):
                warnings.warn(
                    f"when align_corners={align_corners}, the output would more "
                    f"aligned if input size {(input_h, input_w)} is `x+1` and "
                    f"out size {(output_h, output_w)} is `nx+1`")
    return F.interpolate(
        input, size=size, scale_factor=scale_factor, mode=mode,
        align_corners=align_corners)

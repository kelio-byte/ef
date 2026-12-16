"""Use the validated insert/delete-only pre-alignments without modification."""

from torch import Tensor


def identity_align_xs_to_zs(x_0: Tensor, x_1: Tensor) -> tuple[Tensor, Tensor]:
    return x_0, x_1

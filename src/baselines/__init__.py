"""Reusable watermarking baselines. Each module exposes one method."""

from .dwt_dct_svd import N_BITS, METHOD, ber, extract, insert

__all__ = ["N_BITS", "METHOD", "ber", "extract", "insert"]

"""Shared test helper: a sampled matrix of implementations."""
from pyhiir.fixedpoint import Impl


def impl_matrix():
    """A sampled matrix of implementations: every datapath, rounding, data
    format and guard setting appears at least once."""
    return [Impl('float64'), Impl('float32'),
            Impl('Q31', 'D32', 0, 'ef'), Impl('Q31', 'D32', 3, 'floor'),
            Impl('Q15', 'D32', 0, 'floor'), Impl('Q15', 'D32', 2, 'ef'),
            Impl('Q15', 'D32x16', 0, 'ef'), Impl('Q15', 'D32x16', 3, 'nearest'),
            Impl('Q15', 'D16', 1, 'ef'), Impl('Q15', 'D16', 0, 'zero'),
            Impl('Q7', 'D16', 2, 'floor'), Impl('Q7', 'D32', 1, 'zero'),
            Impl('Q31', 'D32x16', 1, 'nearest')]

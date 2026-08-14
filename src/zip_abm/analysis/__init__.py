"""Statistical inference utilities for balanced simulation experiments."""

from .factorial_inference import (
    FactorialEffectResult,
    PairedContrastResult,
    benjamini_hochberg,
    exact_paired_sign_flip,
    factorial_effect_projector,
    greenhouse_geisser_rm_test,
)

__all__ = [
    "FactorialEffectResult",
    "PairedContrastResult",
    "benjamini_hochberg",
    "exact_paired_sign_flip",
    "factorial_effect_projector",
    "greenhouse_geisser_rm_test",
]

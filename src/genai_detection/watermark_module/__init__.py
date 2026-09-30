"""
Watermark detection module.

Scheme-specific detectors for machine-readable watermarks named in the
EU AI Act Art. 50 transparency layers (see the thesis discussion for
the specific implementing instruments, which evolve over time).

Today it ships one detector — :class:`TrustMarkDetector`, wrapping
Adobe's official ``trustmark`` library — plus the typed result models
consumed by the integration pipeline. Additional scheme wrappers
(SynthID, Stable Signature, …) would live alongside as separate
detectors, each surfacing their own scoped result rather than a
"universal watermark" verdict.

Importing this package never triggers a model download and never
requires the ``trustmark`` library to be installed: the heavy import
lives inside :meth:`TrustMarkDetector.analyse` and every failure path
returns a typed :class:`TrustMarkResult` with
``status=DETECTOR_UNAVAILABLE`` rather than raising.
"""

from .models import (
    DEFAULT_VARIANT,
    SCHEME_NAME,
    SCOPE_STATEMENT,
    SUPPORTED_VARIANTS,
    TrustMarkResult,
    TrustMarkStatus,
)
from .trustmark_detector import ImageInput, TrustMarkDetector
from .ai_origin_registry import (
    AIOriginPayload,
    AIOriginWatermarkRegistry,
    DEFAULT_REGISTRY_PATH as AI_ORIGIN_REGISTRY_DEFAULT_PATH,
    RUNTIME_REGISTRY_ENV as AI_ORIGIN_REGISTRY_RUNTIME_ENV,
    SUPPORTED_ORIGIN_LABELS as AI_ORIGIN_SUPPORTED_LABELS,
    load_ai_origin_watermark_registry,
)

__all__ = [
    "SCHEME_NAME",
    "SUPPORTED_VARIANTS",
    "DEFAULT_VARIANT",
    "SCOPE_STATEMENT",
    "TrustMarkStatus",
    "TrustMarkResult",
    "TrustMarkDetector",
    "ImageInput",
    # AI-origin payload registry (explicit POC semantic mapping)
    "AIOriginPayload",
    "AIOriginWatermarkRegistry",
    "AI_ORIGIN_REGISTRY_DEFAULT_PATH",
    "AI_ORIGIN_REGISTRY_RUNTIME_ENV",
    "AI_ORIGIN_SUPPORTED_LABELS",
    "load_ai_origin_watermark_registry",
]

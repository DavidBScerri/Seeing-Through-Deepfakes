from .fusion import (
    FusionResult,
    FusionStrategy,
    VisualInferentialFusion,
    WeightedAverageFusion,
    ConservativeThresholdFusion,
    BayesianFusion,
    get_fusion_strategy,
    extract_visual_ai_probability,
    AVAILABLE_STRATEGIES,
)
from .evidence_integration import (
    AIOriginAssessment,
    AIOriginStatus,
    ComponentEvidence,
    ComponentPolarity,
    assess_ai_origin,
)

__all__ = [
    # Level 1 — continuous inferential AI-origin scoring (work-placement)
    "FusionResult",
    "FusionStrategy",
    "VisualInferentialFusion",
    "WeightedAverageFusion",
    "ConservativeThresholdFusion",
    "BayesianFusion",
    "get_fusion_strategy",
    "extract_visual_ai_probability",
    "AVAILABLE_STRATEGIES",
    # Level 2 — heterogeneous transparency-evidence integration (MSc extension)
    "AIOriginAssessment",
    "AIOriginStatus",
    "ComponentEvidence",
    "ComponentPolarity",
    "assess_ai_origin",
]

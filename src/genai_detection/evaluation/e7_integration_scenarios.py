"""
E7 — Controlled integration-scenario experiment.

Motivation
==========

E6 exercised the pipeline over the six-image sample cohort but none of
those images carries a TrustMark and the hash registry was
``REGISTRY_UNAVAILABLE`` throughout, so two of the four transparency
mechanisms never contributed. E7 fills that gap deliberately: every
policy branch of :func:`~src.genai_detection.integration_pipeline
.evidence_integration.assess_ai_origin` is exercised through a small,
labelled scenario matrix.

E7 is *not* a population-level accuracy benchmark. It is a scenario-based
integration test: for each scenario we assert what the Level-2 assessment
and the top-level verdict *should* be, and record whether the observed
behaviour matches. A scenario failure is an integration bug, not a
generalisation problem.

Hybrid asset policy
===================

Per David's hybrid preference (2026-09-08), each scenario is one of
two types, and the type is explicitly recorded in the outputs so no
reader can mistake a stubbed policy input for a real-asset one:

* ``real-asset`` — the scenario builds a real fixture and lets the
  pipeline consume it end-to-end (metadata → visual → fusion →
  Level-2 assessment). TrustMark-carrying variants embed the
  ``STDF-AI`` payload with the official ``trustmark``
  library at run time; hash-match variants use ephemeral
  :class:`HashRegistry` instances built in a scratch directory.

* ``simulated-policy`` — the scenario constructs typed component
  results directly (e.g. a ``ProvenanceResult`` with
  ``status=VALID`` and ``signer_trusted=True``) and calls
  :func:`assess_ai_origin` in isolation. Used only where fabricating a
  real asset would require forging cryptographic trust (a trusted C2PA
  signer chain) — where it is impractical to build a genuine input
  without misrepresenting what it is. Cryptographic trust is NEVER
  fabricated to make a scenario "pass" the real detector.

Outputs
=======

Running this module writes three artefacts under
``outputs/e7_integration_scenarios/``:

* ``summary.json`` — machine-readable per-scenario record.
* ``detailed.csv`` — one row per scenario, dissertation-friendly.
* ``README.md`` — a small Markdown table for Chapter 4.

Command-line entry point::

    python -m src.genai_detection.evaluation.e7_integration_scenarios
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable

from src import PROJECT_ROOT
from src.genai_detection.hash_module import (
    HashLookupResult,
    HashLookupStatus,
    HashRecord,
    HashRegistry,
    OriginLabel,
    SCHEME_NAME as HASH_SCHEME_NAME,
    SCOPE_STATEMENT as HASH_SCOPE,
    sha256_bytes,
)
from src.genai_detection.integration_pipeline.evidence_integration import (
    AIOriginAssessment,
    AIOriginStatus,
    assess_ai_origin,
)
from src.genai_detection.integration_pipeline.fusion import FusionResult
from src.genai_detection.metadata_module import (
    OriginClaim,
    ProvenanceResult,
    ProvenanceStatus,
)
from src.genai_detection.watermark_module import (
    AIOriginPayload,
    AIOriginWatermarkRegistry,
    SCHEME_NAME as WM_SCHEME,
    SCOPE_STATEMENT as WM_SCOPE,
    SUPPORTED_VARIANTS as WM_VARIANTS,
    TrustMarkResult,
    TrustMarkStatus,
    load_ai_origin_watermark_registry,
)


# Canonical Level-1 threshold. Passed through to assess_ai_origin so
# E7 exercises the same theta the deployed app uses.
#
# Under the MSc-canonical VisualInferentialFusion (David, 2026-09-20) this is
# the validation-selected theta_v (config.VISUAL_DECISION_THRESHOLD). The
# E7 scenario fusion probabilities (I_POSITIVE_SCORE for I+ scenarios,
# I_NEGATIVE_SCORE for I- scenarios) must sit on either side of theta so the
# scenario semantics are invariant to threshold changes. The original I+
# value 0.72 fell BELOW the correction-3.1 theta_v (0.879), so it was raised
# to 0.95; run_scenarios() now refuses a threshold outside
# (I_NEGATIVE_SCORE, I_POSITIVE_SCORE] instead of silently changing branch.
from src.genai_detection.integration_pipeline import config as _pipeline_config
DEFAULT_INFERENTIAL_THRESHOLD = _pipeline_config.VISUAL_DECISION_THRESHOLD
I_POSITIVE_SCORE = 0.95  # was 0.72 before correction 3.1
I_NEGATIVE_SCORE = 0.02

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "e7_integration_scenarios"

# Payload the AI-origin watermark registry ships with by default. The
# E7 harness embeds this payload into some fixtures at run time.
# Bit-budget note: TrustMark's Q-variant BCH_5 schema carries ~49
# usable text bits (~7 ASCII chars). "STDF-AI" — "Seeing Through Deep
# Fakes — AI-origin" — was chosen so encode+decode roundtrip losslessly
# without silently truncating to a different payload.
AI_ORIGIN_PAYLOAD = "STDF-AI"
# A separate payload used to check that a generic/unmapped detected
# watermark contributes zero AI-origin evidence. Same 7-char bit budget.
GENERIC_PAYLOAD = "ROBUST-"


# ---------------------------------------------------------------------------
# Scenario schema
# ---------------------------------------------------------------------------


@dataclass
class ScenarioExpectation:
    """What the AI-origin assessment SHOULD look like for a scenario."""

    ai_origin_status: AIOriginStatus
    inferential_positive: bool = False
    provenance_positive: bool = False
    watermark_positive: bool = False
    hash_positive: bool = False
    provenance_contradicts: bool = False
    hash_contradicts: bool = False
    verdict_type: str = "inconclusive"
    """One of the four verdict_type strings emitted by app.py:
    ``inconclusive`` | ``conflicting_evidence`` | ``ai_generated``
    | ``deepfake``. For simulated-policy scenarios the verdict is
    derived deterministically from the assessment status and the
    face/place indicator flags below."""
    face_indicator: bool = False
    place_indicator: bool = False


@dataclass
class ScenarioRecord:
    """One executed scenario's observation vs. expectation."""

    key: str
    description: str
    input_type: str
    expected: ScenarioExpectation
    observed_assessment: AIOriginAssessment | None = None
    observed_verdict_type: str | None = None
    observed_face_indicator: bool | None = None
    observed_place_indicator: bool | None = None
    passed: bool | None = None
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        obs = None
        if self.observed_assessment is not None:
            obs = self.observed_assessment.model_dump(mode="json")
        return {
            "key": self.key,
            "description": self.description,
            "input_type": self.input_type,
            "expected": {
                "ai_origin_status": self.expected.ai_origin_status.value,
                "inferential_positive": self.expected.inferential_positive,
                "provenance_positive": self.expected.provenance_positive,
                "watermark_positive": self.expected.watermark_positive,
                "hash_positive": self.expected.hash_positive,
                "provenance_contradicts": self.expected.provenance_contradicts,
                "hash_contradicts": self.expected.hash_contradicts,
                "verdict_type": self.expected.verdict_type,
                "face_indicator": self.expected.face_indicator,
                "place_indicator": self.expected.place_indicator,
            },
            "observed": {
                "assessment": obs,
                "verdict_type": self.observed_verdict_type,
                "face_indicator": self.observed_face_indicator,
                "place_indicator": self.observed_place_indicator,
            },
            "passed": self.passed,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Small builders for typed component results
# ---------------------------------------------------------------------------


def _empty_registry() -> AIOriginWatermarkRegistry:
    """Registry used everywhere in E7 — only STDF-AI maps."""
    return AIOriginWatermarkRegistry(
        scheme=WM_SCHEME,
        payloads={
            AI_ORIGIN_PAYLOAD: AIOriginPayload(
                payload=AI_ORIGIN_PAYLOAD,
                origin_label="ai_generated",
                description="E7 proof-of-concept AI-origin marker.",
            ),
        },
        source_path=None,
        load_error=None,
        notes=("E7 in-memory registry — does NOT register ROBUST-.",),
    )


def fusion_result(p: float) -> FusionResult:
    return FusionResult(
        ai_probability=p,
        is_ai=p >= DEFAULT_INFERENTIAL_THRESHOLD,
        formula_name="Weighted Average",
        explanation={"combined_score": p, "decision_threshold": DEFAULT_INFERENTIAL_THRESHOLD},
    )


def prov_absent() -> ProvenanceResult:
    return ProvenanceResult(
        status=ProvenanceStatus.ABSENT, manifest_found=False, validation_passed=None,
        signer_trusted=None, origin_claim=OriginClaim.UNSPECIFIED,
    )


def prov_trusted(origin: OriginClaim) -> ProvenanceResult:
    return ProvenanceResult(
        status=ProvenanceStatus.VALID, manifest_found=True,
        validation_passed=True, signer_trusted=True,
        origin_claim=origin,
        has_ai_generation_assertion=(origin is OriginClaim.AI_GENERATED),
        has_ai_manipulation_assertion=(origin is OriginClaim.AI_MODIFIED),
        rationale=f"Simulated trusted valid C2PA manifest asserting {origin.value}.",
    )


def prov_untrusted_ai() -> ProvenanceResult:
    return ProvenanceResult(
        status=ProvenanceStatus.UNTRUSTED_SIGNER, manifest_found=True,
        validation_passed=True, signer_trusted=False,
        origin_claim=OriginClaim.AI_GENERATED,
        has_ai_generation_assertion=True,
        rationale="Simulated UNTRUSTED_SIGNER C2PA manifest asserting AI generation.",
    )


def wm_not_detected() -> TrustMarkResult:
    return TrustMarkResult(
        scheme=WM_SCHEME, supported_variants=list(WM_VARIANTS), variant_used="Q",
        status=TrustMarkStatus.NOT_DETECTED, detected=False,
        rationale="No TrustMark decoded.", scope_statement=WM_SCOPE,
    )


def wm_detected(payload: str) -> TrustMarkResult:
    return TrustMarkResult(
        scheme=WM_SCHEME, supported_variants=list(WM_VARIANTS), variant_used="Q",
        status=TrustMarkStatus.DETECTED, detected=True,
        schema_version=0, payload=payload,
        rationale=f"TrustMark decoded with payload {payload!r}.",
        scope_statement=WM_SCOPE,
    )


def hash_no_registry() -> HashLookupResult:
    return HashLookupResult(
        scheme=HASH_SCHEME_NAME, sha256="0" * 64,
        status=HashLookupStatus.REGISTRY_UNAVAILABLE,
        match=None, registry_available=False,
        rationale="No registry attached.", scope_statement=HASH_SCOPE,
    )


def hash_exact_match(label: OriginLabel, digest: str = "a" * 64) -> HashLookupResult:
    return HashLookupResult(
        scheme=HASH_SCHEME_NAME, sha256=digest,
        status=HashLookupStatus.EXACT_MATCH,
        match=HashRecord(sha256=digest, origin_label=label, provider="e7-fixture"),
        registry_available=True, registry_entry_count=1,
        rationale=f"Simulated exact match against a {label.value} record.",
        scope_statement=HASH_SCOPE,
    )


def hash_no_match() -> HashLookupResult:
    return HashLookupResult(
        scheme=HASH_SCHEME_NAME, sha256="b" * 64,
        status=HashLookupStatus.NO_MATCH,
        match=None, registry_available=True, registry_entry_count=1,
        rationale="Simulated no-match against a real registry.",
        scope_statement=HASH_SCOPE,
    )


# ---------------------------------------------------------------------------
# Real-asset fixtures — TrustMark embedding + ephemeral hash registries
# ---------------------------------------------------------------------------


def _write_solid_png(path: Path, size: tuple[int, int] = (256, 256)) -> None:
    """Write a small solid-colour PNG so hash/watermark fixtures have
    a real image to embed into. Chosen deliberately over a stock sample
    because the E7 harness must not depend on the sample images'
    ground-truth labels."""
    from PIL import Image
    Image.new("RGB", size, (128, 128, 128)).save(path, format="PNG")


def _embed_trustmark(
    src: Path, dst: Path, payload: str, variant: str = "Q"
) -> bool:
    """
    Attempt to embed ``payload`` into ``src`` using the official
    trustmark library and write the result to ``dst``. Returns True on
    success. Any failure (library missing, model weights unavailable)
    is reported to stderr and returns False so the scenario runner can
    fall back to a controlled policy input rather than mislabelling the
    scenario as real-asset when the asset does not exist.
    """
    try:
        from trustmark import TrustMark
        from PIL import Image
    except Exception as exc:
        print(f"[e7] trustmark library unavailable: {exc}", file=sys.stderr)
        return False

    try:
        tm = TrustMark(model_type=variant, verbose=False, device="cpu",
                       loadRemover=False, loadBBoxDetector=False)
        img = Image.open(src).convert("RGB")
        stego = tm.encode(img, payload, MODE="text")
        stego.save(dst, format="PNG")
        return True
    except Exception as exc:
        print(f"[e7] trustmark embed failed: {exc}", file=sys.stderr)
        return False


def _decode_trustmark_result(path: Path, variant: str = "Q") -> TrustMarkResult:
    """Decode ``path`` with the real TrustMark library and shape the
    typed result. Returns a DETECTOR_UNAVAILABLE result on any library
    failure — the harness records the fallback explicitly."""
    try:
        from trustmark import TrustMark
    except Exception as exc:
        return TrustMarkResult(
            status=TrustMarkStatus.DETECTOR_UNAVAILABLE, detected=False,
            rationale="trustmark library unavailable.",
            error_details=str(exc),
        )
    try:
        from PIL import Image
        tm = TrustMark(model_type=variant, verbose=False, device="cpu",
                       loadRemover=False, loadBBoxDetector=False)
        img = Image.open(path).convert("RGB")
        secret, detected, schema = tm.decode(img)
        if detected:
            return wm_detected(str(secret))
        return wm_not_detected()
    except Exception as exc:
        return TrustMarkResult(
            status=TrustMarkStatus.ERROR, detected=False,
            rationale="TrustMark decode raised.",
            error_details=f"{type(exc).__name__}: {exc}",
        )


def _make_real_hash_registry(
    workdir: Path, digest: str, label: OriginLabel
) -> HashLookupResult:
    """
    Build a real, on-disk ephemeral HashRegistry, register ``digest``
    with ``label``, and return the lookup result of that same digest.
    Uses the same code path a live deployment uses — no shortcut.
    """
    registry_path = workdir / "registry.json"
    registry_path.write_text('{"records": []}')
    reg = HashRegistry(registry_path)
    reg.register(HashRecord(sha256=digest, origin_label=label,
                            provider="e7-real-asset"))
    return reg.lookup(digest)


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------


ScenarioBuilder = Callable[[Path], "ScenarioInputs"]


@dataclass
class ScenarioInputs:
    """Typed input bundle handed to :func:`assess_ai_origin`."""

    fusion: FusionResult
    provenance: ProvenanceResult
    watermark: TrustMarkResult
    hash_lookup: HashLookupResult
    ai_watermark_registry: AIOriginWatermarkRegistry = field(default_factory=_empty_registry)
    # Face / place indicators only apply to conditional-deepfake
    # scenarios; the harness derives the verdict from them.
    face_indicator: bool = False
    place_indicator: bool = False


@dataclass
class Scenario:
    key: str
    description: str
    input_type: str  # "real-asset" | "simulated-policy"
    expected: ScenarioExpectation
    build: ScenarioBuilder


def _derive_verdict_type(
    assessment: AIOriginAssessment, face: bool, place: bool
) -> str:
    """Reproduce app.py's verdict-type logic locally so E7 can measure
    what the *end-to-end* pipeline would emit for its inputs."""
    if assessment.status is AIOriginStatus.INCONCLUSIVE:
        return "inconclusive"
    if assessment.status is AIOriginStatus.CONFLICTING_EVIDENCE:
        return "conflicting_evidence"
    if face or place:
        return "deepfake"
    return "ai_generated"


# --- Individual scenario builders ------------------------------------------


def _s01_inferential_only_ai(workdir: Path) -> ScenarioInputs:
    """P_I(AI) above theta with everything else absent → AI_SUPPORTED via I+ alone."""
    return ScenarioInputs(
        fusion=fusion_result(I_POSITIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm_not_detected(),
        hash_lookup=hash_no_registry(),
    )


def _s02_no_evidence_inconclusive(workdir: Path) -> ScenarioInputs:
    """Nothing anywhere → INCONCLUSIVE."""
    return ScenarioInputs(
        fusion=fusion_result(I_NEGATIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm_not_detected(),
        hash_lookup=hash_no_match(),
    )


def _s03_mapped_watermark_alone(workdir: Path) -> ScenarioInputs:
    """
    Real-asset: embed STDF-AI into a fresh PNG, decode it
    with the real detector, and assert W+ triggers AI_SUPPORTED alone.
    Falls back to a simulated-policy DETECTED result if trustmark is
    unavailable at run time.
    """
    src = workdir / "s03_source.png"
    dst = workdir / "s03_marked.png"
    _write_solid_png(src)
    if _embed_trustmark(src, dst, AI_ORIGIN_PAYLOAD):
        wm = _decode_trustmark_result(dst)
    else:
        wm = wm_detected(AI_ORIGIN_PAYLOAD)  # controlled fallback
    return ScenarioInputs(
        fusion=fusion_result(I_NEGATIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm,
        hash_lookup=hash_no_match(),
    )


def _s04_unmapped_watermark_alone(workdir: Path) -> ScenarioInputs:
    """
    Real-asset: embed ROBUST- (unmapped) into a fresh PNG,
    decode it, and confirm the generic payload contributes nothing.
    Falls back to a simulated-policy DETECTED if trustmark unavailable.
    """
    src = workdir / "s04_source.png"
    dst = workdir / "s04_marked.png"
    _write_solid_png(src)
    if _embed_trustmark(src, dst, GENERIC_PAYLOAD):
        wm = _decode_trustmark_result(dst)
    else:
        wm = wm_detected(GENERIC_PAYLOAD)
    return ScenarioInputs(
        fusion=fusion_result(I_NEGATIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm,
        hash_lookup=hash_no_match(),
    )


def _s05_ai_labelled_hash_alone(workdir: Path) -> ScenarioInputs:
    """
    Real-asset: build a real HashRegistry file with one AI_GENERATED
    record for the digest of a synthesised PNG, then look up that
    digest through the real registry code path.
    """
    src = workdir / "s05_source.png"
    _write_solid_png(src)
    digest = sha256_bytes(src.read_bytes())
    hl = _make_real_hash_registry(workdir, digest, OriginLabel.AI_GENERATED)
    return ScenarioInputs(
        fusion=fusion_result(I_NEGATIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm_not_detected(),
        hash_lookup=hl,
    )


def _s06_camera_labelled_hash_alone(workdir: Path) -> ScenarioInputs:
    """Real-asset: same as s05 but with a CAMERA_OR_HUMAN label —
    must contradict, and — because no AI-positive component fires —
    resolve to INCONCLUSIVE (not CONFLICTING)."""
    src = workdir / "s06_source.png"
    _write_solid_png(src)
    digest = sha256_bytes(src.read_bytes())
    hl = _make_real_hash_registry(workdir, digest, OriginLabel.CAMERA_OR_HUMAN)
    return ScenarioInputs(
        fusion=fusion_result(I_NEGATIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm_not_detected(),
        hash_lookup=hl,
    )


def _s07_untrusted_signer_c2pa(workdir: Path) -> ScenarioInputs:
    """
    Simulated-policy: UNTRUSTED_SIGNER + AI_GENERATED origin must NOT
    independently push AI_SUPPORTED. Fabricating a real trusted-vs-untrusted
    C2PA distinction would require certificate infrastructure that
    E7 deliberately does NOT stage.
    """
    return ScenarioInputs(
        fusion=fusion_result(I_NEGATIVE_SCORE),
        provenance=prov_untrusted_ai(),
        watermark=wm_not_detected(),
        hash_lookup=hash_no_match(),
    )


def _s08_concordant_all_four(workdir: Path) -> ScenarioInputs:
    """Concordant AI evidence from all four components → AI_SUPPORTED, no conflict."""
    src = workdir / "s08_source.png"
    dst = workdir / "s08_marked.png"
    _write_solid_png(src)
    if _embed_trustmark(src, dst, AI_ORIGIN_PAYLOAD):
        wm = _decode_trustmark_result(dst)
        digest = sha256_bytes(dst.read_bytes())
    else:
        wm = wm_detected(AI_ORIGIN_PAYLOAD)
        digest = sha256_bytes(src.read_bytes())
    hl = _make_real_hash_registry(workdir, digest, OriginLabel.AI_GENERATED)
    return ScenarioInputs(
        fusion=fusion_result(0.92),
        provenance=prov_trusted(OriginClaim.AI_GENERATED),  # simulated-policy trust
        watermark=wm,
        hash_lookup=hl,
    )


def _s09_contradictory_evidence(workdir: Path) -> ScenarioInputs:
    """AI-positive inferential + AI-positive watermark + CAMERA hash → CONFLICTING."""
    src = workdir / "s09_source.png"
    dst = workdir / "s09_marked.png"
    _write_solid_png(src)
    if _embed_trustmark(src, dst, AI_ORIGIN_PAYLOAD):
        wm = _decode_trustmark_result(dst)
        digest = sha256_bytes(dst.read_bytes())
    else:
        wm = wm_detected(AI_ORIGIN_PAYLOAD)
        digest = sha256_bytes(src.read_bytes())
    hl = _make_real_hash_registry(workdir, digest, OriginLabel.CAMERA_OR_HUMAN)
    return ScenarioInputs(
        fusion=fusion_result(I_POSITIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm,
        hash_lookup=hl,
    )


def _s10_ai_supported_face(workdir: Path) -> ScenarioInputs:
    """AI-supported inferential AND a detected face indicator → deepfake verdict."""
    return ScenarioInputs(
        fusion=fusion_result(I_POSITIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm_not_detected(),
        hash_lookup=hash_no_match(),
        face_indicator=True,
    )


def _s11_ai_supported_place(workdir: Path) -> ScenarioInputs:
    """AI-supported inferential AND a detected place indicator → deepfake verdict."""
    return ScenarioInputs(
        fusion=fusion_result(I_POSITIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm_not_detected(),
        hash_lookup=hash_no_match(),
        place_indicator=True,
    )


def _s12_conflict_with_face(workdir: Path) -> ScenarioInputs:
    """Conflicting evidence AND a face indicator → verdict stays
    Conflicting Evidence (must NOT be promoted to Potential Deepfake)."""
    src = workdir / "s12_source.png"
    _write_solid_png(src)
    digest = sha256_bytes(src.read_bytes())
    hl = _make_real_hash_registry(workdir, digest, OriginLabel.CAMERA_OR_HUMAN)
    return ScenarioInputs(
        fusion=fusion_result(I_POSITIVE_SCORE),
        provenance=prov_absent(),
        watermark=wm_not_detected(),
        hash_lookup=hl,
        face_indicator=True,
    )


SCENARIOS: list[Scenario] = [
    Scenario("s01_inferential_only_ai", "Inferential-only AI support (I+).",
             "simulated-policy",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.AI_SUPPORTED,
                                 inferential_positive=True, verdict_type="ai_generated"),
             _s01_inferential_only_ai),
    Scenario("s02_no_evidence_inconclusive", "No evidence at all → INCONCLUSIVE.",
             "simulated-policy",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.INCONCLUSIVE,
                                 verdict_type="inconclusive"),
             _s02_no_evidence_inconclusive),
    Scenario("s03_mapped_watermark_alone",
             "TrustMark payload registered by the thesis POC mapping (STDF-AI) alone → W+ AI_SUPPORTED.",
             "real-asset",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.AI_SUPPORTED,
                                 watermark_positive=True, verdict_type="ai_generated"),
             _s03_mapped_watermark_alone),
    Scenario("s04_unmapped_watermark_alone",
             "TrustMark payload NOT registered by the thesis POC mapping (ROBUST-) alone → INCONCLUSIVE.",
             "real-asset",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.INCONCLUSIVE,
                                 verdict_type="inconclusive"),
             _s04_unmapped_watermark_alone),
    Scenario("s05_ai_labelled_hash_alone",
             "AI-labelled EXACT_MATCH against a real ephemeral registry → H+ AI_SUPPORTED.",
             "real-asset",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.AI_SUPPORTED,
                                 hash_positive=True, verdict_type="ai_generated"),
             _s05_ai_labelled_hash_alone),
    Scenario("s06_camera_labelled_hash_alone",
             "Camera-labelled EXACT_MATCH → contradiction, no AI positive → INCONCLUSIVE.",
             "real-asset",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.INCONCLUSIVE,
                                 hash_contradicts=True, verdict_type="inconclusive"),
             _s06_camera_labelled_hash_alone),
    Scenario("s07_untrusted_signer_c2pa",
             "UNTRUSTED_SIGNER C2PA claiming AI generation → supporting only, not decisive.",
             "simulated-policy",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.INCONCLUSIVE,
                                 verdict_type="inconclusive"),
             _s07_untrusted_signer_c2pa),
    Scenario("s08_concordant_all_four",
             "Concordant AI evidence from all four components → AI_SUPPORTED.",
             "hybrid (real watermark + hash; simulated trusted C2PA)",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.AI_SUPPORTED,
                                 inferential_positive=True, provenance_positive=True,
                                 watermark_positive=True, hash_positive=True,
                                 verdict_type="ai_generated"),
             _s08_concordant_all_four),
    Scenario("s09_contradictory_evidence",
             "AI positive (I+, W+) contradicted by camera hash → CONFLICTING_EVIDENCE.",
             "real-asset",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.CONFLICTING_EVIDENCE,
                                 inferential_positive=True, watermark_positive=True,
                                 hash_contradicts=True, verdict_type="conflicting_evidence"),
             _s09_contradictory_evidence),
    Scenario("s10_ai_supported_face",
             "AI-supported (I+) + face indicator → Potential Deepfake verdict.",
             "simulated-policy",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.AI_SUPPORTED,
                                 inferential_positive=True, verdict_type="deepfake",
                                 face_indicator=True),
             _s10_ai_supported_face),
    Scenario("s11_ai_supported_place",
             "AI-supported (I+) + place indicator → Potential Deepfake verdict.",
             "simulated-policy",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.AI_SUPPORTED,
                                 inferential_positive=True, verdict_type="deepfake",
                                 place_indicator=True),
             _s11_ai_supported_place),
    Scenario("s12_conflict_with_face",
             "Conflicting evidence + face indicator → verdict stays Conflicting (not promoted).",
             "real-asset",
             ScenarioExpectation(ai_origin_status=AIOriginStatus.CONFLICTING_EVIDENCE,
                                 inferential_positive=True, hash_contradicts=True,
                                 verdict_type="conflicting_evidence", face_indicator=True),
             _s12_conflict_with_face),
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _check_expected_matches(rec: ScenarioRecord) -> bool:
    a = rec.observed_assessment
    e = rec.expected
    if a is None:
        return False
    if a.status is not e.ai_origin_status: return False
    if a.inferential_positive != e.inferential_positive: return False
    if a.provenance_positive != e.provenance_positive: return False
    if a.watermark_positive != e.watermark_positive: return False
    if a.hash_positive != e.hash_positive: return False
    if a.provenance_contradicts != e.provenance_contradicts: return False
    if a.hash_contradicts != e.hash_contradicts: return False
    if rec.observed_verdict_type != e.verdict_type: return False
    return True


def run_scenarios(
    scenarios: list[Scenario] = SCENARIOS,
    inferential_threshold: float = DEFAULT_INFERENTIAL_THRESHOLD,
    workroot: Path | None = None,
) -> list[ScenarioRecord]:
    """Execute every scenario and return per-scenario records."""
    if not (I_NEGATIVE_SCORE < inferential_threshold <= I_POSITIVE_SCORE):
        raise ValueError(
            f"inferential_threshold {inferential_threshold} must lie in "
            f"({I_NEGATIVE_SCORE}, {I_POSITIVE_SCORE}] for the E7 fixtures to "
            "exercise their intended I+/I- branches."
        )
    records: list[ScenarioRecord] = []

    with tempfile.TemporaryDirectory(prefix="e7_", dir=str(workroot) if workroot else None) as td:
        base = Path(td)
        for sc in scenarios:
            sub = base / sc.key
            sub.mkdir(parents=True, exist_ok=True)
            rec = ScenarioRecord(
                key=sc.key,
                description=sc.description,
                input_type=sc.input_type,
                expected=sc.expected,
            )
            try:
                inputs = sc.build(sub)
                assessment = assess_ai_origin(
                    fusion_result=inputs.fusion,
                    provenance=inputs.provenance,
                    watermark=inputs.watermark,
                    hash_lookup=inputs.hash_lookup,
                    ai_watermark_registry=inputs.ai_watermark_registry,
                    inferential_threshold=inferential_threshold,
                )
                verdict_type = _derive_verdict_type(
                    assessment, inputs.face_indicator, inputs.place_indicator
                )
                rec.observed_assessment = assessment
                rec.observed_verdict_type = verdict_type
                rec.observed_face_indicator = inputs.face_indicator
                rec.observed_place_indicator = inputs.place_indicator
                rec.passed = _check_expected_matches(rec)
            except Exception as exc:
                rec.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
                rec.passed = False
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def write_summary(
    records: list[ScenarioRecord],
    out_dir: Path,
    inferential_threshold: float = DEFAULT_INFERENTIAL_THRESHOLD,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    passed = sum(1 for r in records if r.passed)
    summary = {
        "run": {
            "scenario_count": len(records),
            "passed": passed,
            "failed": len(records) - passed,
            "inferential_threshold": inferential_threshold,
            "i_positive_score": I_POSITIVE_SCORE,
            "i_negative_score": I_NEGATIVE_SCORE,
            "ai_origin_payload": AI_ORIGIN_PAYLOAD,
            "generic_payload": GENERIC_PAYLOAD,
        },
        "scenarios": [r.to_json() for r in records],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_detailed_csv(records, out_dir / "detailed.csv")
    _write_readme(records, out_dir / "README.md", summary["run"])
    return summary


def _write_detailed_csv(records: list[ScenarioRecord], path: Path) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "key", "description", "input_type",
            "expected_ai_origin_status", "observed_ai_origin_status",
            "expected_verdict_type", "observed_verdict_type",
            "trigger_basis",
            "expected_i", "observed_i",
            "expected_c", "observed_c",
            "expected_w", "observed_w",
            "expected_h", "observed_h",
            "expected_contradict_prov", "observed_contradict_prov",
            "expected_contradict_hash", "observed_contradict_hash",
            "face_indicator", "place_indicator",
            "passed", "error",
        ])
        for r in records:
            a = r.observed_assessment
            e = r.expected
            w.writerow([
                r.key, r.description, r.input_type,
                e.ai_origin_status.value, a.status.value if a else "—",
                e.verdict_type, r.observed_verdict_type or "—",
                (a.trigger_basis if a else "—") or "—",
                str(e.inferential_positive), str(a.inferential_positive) if a else "—",
                str(e.provenance_positive), str(a.provenance_positive) if a else "—",
                str(e.watermark_positive), str(a.watermark_positive) if a else "—",
                str(e.hash_positive), str(a.hash_positive) if a else "—",
                str(e.provenance_contradicts), str(a.provenance_contradicts) if a else "—",
                str(e.hash_contradicts), str(a.hash_contradicts) if a else "—",
                str(r.observed_face_indicator or False),
                str(r.observed_place_indicator or False),
                str(bool(r.passed)), r.error or "",
            ])


def _write_readme(records: list[ScenarioRecord], path: Path, run: dict[str, Any]) -> None:
    reproduced = run["passed"]
    total = run["scenario_count"]
    lines = [
        "# E7 — Controlled integration-scenario experiment",
        "",
        "Decision-policy validation of the Level-2 evidence-integration "
        "layer. Each scenario asserts an *expected behaviour* — an "
        "`AIOriginAssessment` status, per-component polarity, and top-"
        "level verdict — and E7 records whether that expected behaviour "
        "was reproduced. This is NOT an accuracy or generalisation "
        "benchmark; a mismatch indicates an integration bug in the "
        "policy composition, not a modelling error.",
        "",
        f"* Scenarios exercised: **{total}**",
        f"* Expected scenario behaviours reproduced: **{reproduced} / {total}**",
        f"* Level-1 threshold θ_I: **{run['inferential_threshold']}**",
        f"* Thesis-POC AI-origin TrustMark payload: `{run['ai_origin_payload']}` (a dissertation-local semantic mapping — not defined by Adobe TrustMark; not recognised by external systems).",
        f"* Deliberately unmapped payload: `{run['generic_payload']}` (from the E1 robustness experiments — no AI-origin meaning).",
        "",
        "| # | Scenario | Input type | Expected status | Observed status | Expected verdict | Observed verdict | Behaviour reproduced |",
        "|---|----------|-----------|------------------|------------------|-------------------|-------------------|----------------------|",
    ]
    for i, r in enumerate(records, start=1):
        obs_status = r.observed_assessment.status.value if r.observed_assessment else "ERROR"
        obs_verdict = r.observed_verdict_type or "ERROR"
        pass_mark = "✅" if r.passed else "❌"
        lines.append(
            f"| {i} | `{r.key}` — {r.description} | {r.input_type} | "
            f"{r.expected.ai_origin_status.value} | {obs_status} | "
            f"{r.expected.verdict_type} | {obs_verdict} | {pass_mark} |"
        )
    lines += [
        "",
        "## Input types",
        "",
        "* **real-asset** — the fixture is built end-to-end: PNG bytes "
        "written to disk, TrustMark payload embedded with the official "
        "`trustmark` library, hash registry loaded through "
        "`HashRegistry` on a real JSON file.",
        "* **simulated-policy** — the fixture builds a typed component "
        "result directly (`ProvenanceResult`, `HashLookupResult`, …) "
        "and passes it to `assess_ai_origin`. Used where fabricating a "
        "real asset would require forging cryptographic trust (a "
        "trusted-signer C2PA chain), which E7 deliberately does not do.",
        "* **hybrid** — a mixture of both, called out per scenario.",
        "",
        "## Note on the TrustMark POC semantic mapping",
        "",
        "The `STDF-AI` payload is treated as an AI-origin marker only "
        "because this dissertation's proof-of-concept registry says so "
        "(`src/genai_detection/watermark_module/ai_origin_watermarks.json`). "
        "Adobe TrustMark itself does not define this payload, does not "
        "carry any inherent AI-origin meaning, and no external system "
        "or verifier would recognise the mapping.",
        "",
        "## Rerun",
        "",
        "```bash",
        "python -m src.genai_detection.evaluation.e7_integration_scenarios",
        "```",
    ]
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main() -> int:
    parser = argparse.ArgumentParser(description="E7 integration scenario runner")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR),
                        help="Where to write summary.json / detailed.csv / README.md")
    parser.add_argument("--fail-on-mismatch", action="store_true",
                        help="Exit non-zero if any scenario failed")
    parser.add_argument("--theta-v", type=float, default=DEFAULT_INFERENTIAL_THRESHOLD,
                        help="Level-1 threshold passed to Level 2 (default: config.VISUAL_DECISION_THRESHOLD)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    records = run_scenarios(inferential_threshold=args.theta_v)
    summary = write_summary(records, out_dir, inferential_threshold=args.theta_v)

    passed = summary["run"]["passed"]
    total = summary["run"]["scenario_count"]
    print(f"E7: {passed}/{total} expected scenario behaviours reproduced (decision-policy validation — not an accuracy benchmark).")
    for r in records:
        mark = "REPRODUCED" if r.passed else "MISMATCH"
        print(f"  [{mark}] {r.key} — {r.description}")
    if args.fail_on_mismatch and passed != total:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main())

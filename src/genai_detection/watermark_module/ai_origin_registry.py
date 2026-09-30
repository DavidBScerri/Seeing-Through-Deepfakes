"""
AI-origin watermark payload registry.

TrustMark itself is a payload-carrying watermark scheme — decoding a
watermark tells you a *specific bitstring* was embedded, nothing about
what that bitstring is supposed to mean. In particular, a TrustMark
DETECTED result must NOT be interpreted as "AI-generated" by default:
that would collapse every scheme user (marketing tools, research
robustness experiments, forensic labels) into a single AI-origin claim.

This module holds the **thesis proof-of-concept semantic mapping** the
MSc integration pipeline uses to decide whether a decoded TrustMark
payload constitutes W+ (an AI-origin marker) for
:class:`~src.genai_detection.integration_pipeline
.evidence_integration.AIOriginAssessment`.

The mapping is a *dissertation-local* artefact — a controlled
integration-experiment convention. It is NOT:

* an Adobe TrustMark specification,
* an inherent property of the TrustMark scheme, or
* a mapping any external system, verifier, or platform would recognise.

Any interpretation of a decoded payload as "AI-generated" happens here,
in this file, and is entirely a decision of the MSc dissertation's
proof-of-concept.

It is loaded from a JSON file shipped alongside this module
(``ai_origin_watermarks.json``). The default file registers exactly one
payload — ``STDF-AI`` ("Seeing Through Deep Fakes — AI-origin", 7-char
payload chosen to fit TrustMark's Q-variant BCH_5 schema so encode+
decode roundtrip losslessly) — as a proof-of-concept AI-origin marker
used by the E7 controlled integration scenarios.

The robustness-experiment payload ``ROBUST-`` is deliberately NOT
registered: it is a resilience test signal, not an origin statement.

Design rules:

* The registry is a small text file. It NEVER carries embedded bits,
  perceptual hashes, or image bytes.
* An unknown payload contributes zero to W+ — supporting context only.
* Loading failures return an empty registry with a diagnostic, so a
  missing / malformed file never silently promotes every decoded
  watermark into an AI-origin claim.
* Callers must go through :func:`load_ai_origin_watermark_registry` or
  construct :class:`AIOriginWatermarkRegistry` directly — do not build
  ad-hoc sets in the caller.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


#: Environment variable a deployment can set to point at a runtime
#: registry file. Unset → falls back to the module-local default.
RUNTIME_REGISTRY_ENV = "SEEING_THROUGH_DEEPFAKES_AI_ORIGIN_WATERMARK_REGISTRY"

#: Committed default registry, shipped with the module. Contains the
#: ``STDF-AI`` thesis-POC AI-origin mapping used by E7. Extend by
#: editing this file (with David's sign-off) or by pointing the env
#: var at a private file. Any entry here is a **thesis-local
#: proof-of-concept convention**, not something external systems
#: recognise.
DEFAULT_REGISTRY_PATH: Path = Path(__file__).resolve().parent / "ai_origin_watermarks.json"


#: Closed vocabulary of origin labels a registered payload may carry.
#: Mirrors :class:`src.genai_detection.hash_module.models.OriginLabel`
#: so the evidence-integration layer speaks one vocabulary across all
#: transparency mechanisms. Kept as a small tuple rather than an enum so
#: adding entries stays a JSON edit, not a Python-side change.
SUPPORTED_ORIGIN_LABELS: tuple[str, ...] = (
    "ai_generated",
    "ai_modified",
)


@dataclass(frozen=True)
class AIOriginPayload:
    """One registered AI-origin payload entry."""

    payload: str
    """The exact decoded TrustMark payload string that maps to
    AI-origin. Case-sensitive; TrustMark payloads are bitstrings, so
    trimming or normalising would break lookups."""

    origin_label: str
    """One of :data:`SUPPORTED_ORIGIN_LABELS`. Present so a future
    registry can distinguish AI_GENERATED from AI_MODIFIED payloads
    without a schema migration."""

    description: str
    """Short human-readable description shown in UI rationale strings
    and in E7 scenario tables."""


@dataclass(frozen=True)
class AIOriginWatermarkRegistry:
    """
    In-memory view of the AI-origin watermark payload registry.

    Immutable by design — mutating the mapping mid-run would let a
    scenario "quietly turn on" AI-origin support for a payload the
    operator never registered.
    """

    scheme: str
    payloads: dict[str, AIOriginPayload]
    source_path: Path | None
    load_error: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def is_ai_origin_payload(self, payload: str | None) -> bool:
        """
        Return True iff ``payload`` is registered as an AI-origin marker.

        A ``None`` payload (empty decode, negative detection) is never
        an AI-origin marker.
        """
        if payload is None:
            return False
        return payload in self.payloads

    def lookup(self, payload: str | None) -> AIOriginPayload | None:
        """Return the registered mapping for ``payload`` or ``None``."""
        if payload is None:
            return None
        return self.payloads.get(payload)

    def __len__(self) -> int:
        return len(self.payloads)


def _resolve_path(explicit: str | Path | None = None) -> Path:
    """explicit override > env var > module default."""
    if explicit is not None:
        return Path(explicit)
    env_value = os.environ.get(RUNTIME_REGISTRY_ENV, "").strip()
    if env_value:
        return Path(env_value)
    return DEFAULT_REGISTRY_PATH


def _empty_registry(*, source_path: Path | None, error: str | None) -> AIOriginWatermarkRegistry:
    """Registry with zero registered payloads and a diagnostic message.

    Used for every load failure so a caller can render an honest UI or
    E7 note without special-casing the failure modes.
    """
    return AIOriginWatermarkRegistry(
        scheme="Adobe TrustMark",
        payloads={},
        source_path=source_path,
        load_error=error,
        notes=(),
    )


def load_ai_origin_watermark_registry(
    path: str | Path | None = None,
) -> AIOriginWatermarkRegistry:
    """
    Load the AI-origin payload registry.

    Failures never raise — an unreadable / malformed / missing file
    returns an empty registry with ``load_error`` populated, and every
    later lookup on it will report the payload as non-AI-origin.
    """
    resolved = _resolve_path(path)
    if not resolved.exists():
        return _empty_registry(
            source_path=resolved,
            error=f"AI-origin watermark registry file does not exist at {resolved}.",
        )

    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _empty_registry(
            source_path=resolved,
            error=f"Failed to read/parse registry: {type(exc).__name__}: {exc}",
        )

    if not isinstance(raw, dict) or not isinstance(raw.get("ai_origin_payloads"), list):
        return _empty_registry(
            source_path=resolved,
            error=(
                "Registry root must be a JSON object with an "
                "'ai_origin_payloads' list of entries."
            ),
        )

    payloads: dict[str, AIOriginPayload] = {}
    for i, entry in enumerate(raw["ai_origin_payloads"]):
        if not isinstance(entry, dict):
            return _empty_registry(
                source_path=resolved,
                error=f"ai_origin_payloads[{i}] is not a JSON object.",
            )
        payload = entry.get("payload")
        origin_label = entry.get("origin_label", "ai_generated")
        description = entry.get("description", "")
        if not isinstance(payload, str) or not payload:
            return _empty_registry(
                source_path=resolved,
                error=f"ai_origin_payloads[{i}].payload must be a non-empty string.",
            )
        if origin_label not in SUPPORTED_ORIGIN_LABELS:
            return _empty_registry(
                source_path=resolved,
                error=(
                    f"ai_origin_payloads[{i}].origin_label={origin_label!r} is not "
                    f"one of {SUPPORTED_ORIGIN_LABELS}. Extend the closed "
                    f"vocabulary deliberately (and with David's sign-off) rather "
                    f"than silently accepting an unknown label."
                ),
            )
        if payload in payloads:
            return _empty_registry(
                source_path=resolved,
                error=f"duplicate payload {payload!r} in registry — refusing to load.",
            )
        payloads[payload] = AIOriginPayload(
            payload=payload,
            origin_label=origin_label,
            description=str(description),
        )

    notes_raw = raw.get("notes")
    if isinstance(notes_raw, list):
        notes = tuple(str(n) for n in notes_raw)
    elif isinstance(notes_raw, str):
        notes = (notes_raw,)
    else:
        notes = ()

    return AIOriginWatermarkRegistry(
        scheme=str(raw.get("scheme", "Adobe TrustMark")),
        payloads=payloads,
        source_path=resolved,
        load_error=None,
        notes=notes,
    )


__all__ = [
    "RUNTIME_REGISTRY_ENV",
    "DEFAULT_REGISTRY_PATH",
    "SUPPORTED_ORIGIN_LABELS",
    "AIOriginPayload",
    "AIOriginWatermarkRegistry",
    "load_ai_origin_watermark_registry",
]

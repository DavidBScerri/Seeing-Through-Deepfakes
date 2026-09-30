import os
import sys
import json
import io
import tempfile
import socket
import webbrowser
import threading
import base64
import atexit
import traceback
from email.parser import BytesParser
from email.policy import default as _email_policy
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np
from PIL import Image

# Bootstrap the project root so `python src/.../app.py` works as well as
# `python -m src.genai_detection.integration_pipeline.app`. The canonical
# PROJECT_ROOT helper lives in src/__init__.py; import it via a short
# explicit walk so this file can run before `src` is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import PROJECT_ROOT
from src.genai_detection.metadata_module import analyse_image, AnalysisResult
from src.genai_detection.integration_pipeline import config
from src.genai_detection.integration_pipeline.fusion import (
    get_fusion_strategy,
    extract_visual_ai_probability,
    crop_face_region,
)
from src.genai_detection.integration_pipeline.evidence_integration import (
    AIOriginAssessment,
    AIOriginStatus,
    assess_ai_origin,
)
from src.genai_detection.watermark_module import (
    AIOriginWatermarkRegistry,
    TrustMarkDetector,
    TrustMarkResult,
    TrustMarkStatus,
    load_ai_origin_watermark_registry,
)
from src.genai_detection.hash_module import (
    HashLookupResult,
    HashLookupStatus,
    HashRegistry,
    load_registry as load_hash_registry,
    sha256_bytes,
)
from src.deepfake_detection.gradcam_face_analysis import compute_occlusion_saliency, _overlay_heatmap

# Frontend (index.html) lives outside src/ under web/ so the backend
# package doesn't ship browser assets — see README "Project layout".
_WEB_DIR = PROJECT_ROOT / "web"

_active_server = None
_server_thread = None


class PipelineRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # suppress request logging noise

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            
            html_path = _WEB_DIR / "index.html"
            if html_path.exists():
                self.wfile.write(html_path.read_bytes())
            else:
                self.wfile.write(b"<h1>index.html not found</h1>")
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Not Found")

    def _send_json_error(self, status, message):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"error": message}).encode("utf-8"))

    def do_POST(self):
        if self.path == "/api/analyse":
            content_type = self.headers.get("Content-Type", "")
            if not content_type.startswith("multipart/form-data"):
                self._send_json_error(400, "Content-Type must be multipart/form-data")
                return

            content_length = int(self.headers.get("Content-Length", 0))
            if content_length <= 0:
                self._send_json_error(400, "Missing or empty request body")
                return
            if content_length > config.MAX_UPLOAD_BYTES:
                self._send_json_error(413, f"Upload exceeds {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
                return
            body = self.rfile.read(content_length)

            try:
                file_data, filename, params = parse_multipart_form(body, content_type)
            except Exception:
                traceback.print_exc()
                self._send_json_error(400, "Malformed multipart/form-data body")
                return

            if file_data is None:
                self._send_json_error(400, "No file uploaded")
                return

            try:
                visual_classifier = self.server.visual_classifier
                deepfake_classifier = self.server.deepfake_classifier
                # Watermark detector is scheme-specific (Adobe TrustMark).
                # Its raw detection is kept off the Level-1 fusion path,
                # but the Level-2 evidence-integration layer consumes its
                # typed result along with the AI-origin payload registry.
                watermark_detector = getattr(self.server, "watermark_detector", None)
                # Explicit POC mapping deciding which decoded TrustMark
                # payloads count as AI-origin markers (W+). Loaded once
                # at startup so a request never touches the filesystem.
                ai_watermark_registry = getattr(self.server, "ai_watermark_registry", None)
                # Hash registry may be a live HashRegistry, a typed
                # HashLookupResult sentinel (startup failure — the
                # sentinel preserves REGISTRY_UNAVAILABLE vs
                # INVALID_REGISTRY and its diagnostic details), or
                # None. Every branch surfaces the digest in the response.
                hash_registry = getattr(self.server, "hash_registry", None)

                result = run_analysis_pipeline(
                    file_data,
                    params,
                    visual_classifier,
                    deepfake_classifier,
                    filename=filename,
                    watermark_detector=watermark_detector,
                    hash_registry=hash_registry,
                    ai_watermark_registry=ai_watermark_registry,
                )
                
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(result).encode("utf-8"))
            except Exception as e:
                traceback.print_exc()
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))


_ALLOWED_UPLOAD_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".gif", ".heic"}


def parse_multipart_form(body: bytes, content_type: str) -> tuple[bytes | None, str | None, dict[str, str]]:
    """
    Parses a multipart/form-data body using the stdlib email parser
    (boundary-safe for binary payloads, unlike naive splitting).

    Returns:
        (file_data, filename, params) — file_data/filename are None when
        no file part is present.
    """
    msg = BytesParser(policy=_email_policy).parsebytes(
        b"Content-Type: " + content_type.encode("utf-8", errors="ignore")
        + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
    )

    file_data = None
    filename = None
    params: dict[str, str] = {}

    if not msg.is_multipart():
        return None, None, params

    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name is None:
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        # get_filename() is None for plain fields; an empty string still
        # marks a file part (some clients send filename=""), so compare
        # against None rather than truthiness.
        part_filename = part.get_filename()
        if part_filename is not None:
            file_data = payload
            filename = part_filename
        else:
            params[str(name)] = payload.decode("utf-8", errors="ignore")

    return file_data, filename, params


#: Truncation length for TrustMark payloads exposed in the ordinary UI
#: response. The full payload stays available to research consumers by
#: rebuilding the TrustMarkResult from the detector directly — the web
#: card only needs a short preview.
_WATERMARK_PAYLOAD_PREVIEW_LEN = 32


def _run_watermark_detector(watermark_detector, file_data: bytes) -> TrustMarkResult:
    """
    Run the (optional) TrustMark detector against the uploaded bytes
    and return its typed :class:`TrustMarkResult`.

    Missing detector, missing library, missing weights and unexpected
    exceptions all resolve to a stable-shape result — the analysis
    request must still succeed when TrustMark is not installed or its
    model is unavailable. The typed result is what the Level-2
    evidence-integration layer consumes (mapped to a component with
    ``INCONCLUSIVE`` polarity on any unavailable state).
    """
    if watermark_detector is None:
        # No detector attached — never invent a "not detected" result.
        return TrustMarkResult(
            status=TrustMarkStatus.DETECTOR_UNAVAILABLE,
            rationale=(
                "TrustMark detector is not attached to this server build. "
                "Watermark evidence card is unavailable."
            ),
            error_details="watermark_detector is None on the server object.",
        )
    try:
        return watermark_detector.analyse(file_data)
    except Exception as exc:
        traceback.print_exc()
        return TrustMarkResult(
            status=TrustMarkStatus.ERROR,
            rationale="TrustMark detector raised unexpectedly.",
            error_details=f"{type(exc).__name__}: {exc}",
        )


def _watermark_result_to_dict(
    result: TrustMarkResult,
    ai_watermark_registry: AIOriginWatermarkRegistry | None = None,
) -> dict[str, object]:
    """
    Shape a :class:`TrustMarkResult` into the JSON dict the frontend
    renders on the Watermark Evidence card.

    The payload is truncated to a short preview so an unusually long or
    binary-looking decoded string does not bloat the JSON response; the
    full decoded string stays available to research consumers via the
    detector's return value directly.

    When ``ai_watermark_registry`` is supplied, the response also names
    whether the decoded payload is registered as an AI-origin marker
    (POC semantic mapping) — the UI uses this to show a clear "AI-origin
    payload" / "generic payload" tag without re-implementing the lookup.
    """
    payload_preview: str | None = None
    payload_truncated = False
    if result.payload is not None:
        if len(result.payload) > _WATERMARK_PAYLOAD_PREVIEW_LEN:
            payload_preview = result.payload[:_WATERMARK_PAYLOAD_PREVIEW_LEN] + "…"
            payload_truncated = True
        else:
            payload_preview = result.payload

    ai_origin_payload_registered: bool | None = None
    ai_origin_payload_description: str | None = None
    if result.status is TrustMarkStatus.DETECTED and ai_watermark_registry is not None:
        registered = ai_watermark_registry.lookup(result.payload)
        ai_origin_payload_registered = registered is not None
        if registered is not None:
            ai_origin_payload_description = registered.description

    return {
        "scheme": result.scheme,
        "supported_variants": result.supported_variants,
        "variant_used": result.variant_used,
        "status": result.status.value,
        "detected": result.detected,
        "schema_version": result.schema_version,
        # Only ever a short preview — the full payload stays behind the
        # detector's Python return value so ordinary UI never renders
        # something long or binary-looking.
        "payload_preview": payload_preview,
        "payload_truncated": payload_truncated,
        # Explicit POC semantic mapping — is this decoded payload
        # registered as an AI-origin marker? None when detection was
        # unsuccessful; boolean when detection succeeded. Making it
        # explicit here means the UI never has to re-implement the
        # lookup or invent "TrustMark = AI-generated" by mistake.
        "ai_origin_payload_registered": ai_origin_payload_registered,
        "ai_origin_payload_description": ai_origin_payload_description,
        "rationale": result.rationale,
        "error_details": result.error_details,
        "processing_time_seconds": result.processing_time_seconds,
        "scope_statement": result.scope_statement,
    }


def _build_watermark_payload(watermark_detector, file_data: bytes) -> dict[str, object]:
    """
    Back-compat shim: run the detector and shape it to a dict in one call.

    Kept because a few tests import this name. New code should call
    :func:`_run_watermark_detector` + :func:`_watermark_result_to_dict`
    directly so the typed result can also feed Level-2 assessment.
    """
    return _watermark_result_to_dict(_run_watermark_detector(watermark_detector, file_data))


def _hash_result_to_dict(result: HashLookupResult) -> dict[str, object]:
    return {
        "scheme": result.scheme,
        "sha256": result.sha256,
        "status": result.status.value,
        "registry_available": result.registry_available,
        "registry_path": result.registry_path,
        "registry_entry_count": result.registry_entry_count,
        "match": result.match.model_dump(exclude_none=True) if result.match else None,
        "rationale": result.rationale,
        "error_details": result.error_details,
        "scope_statement": result.scope_statement,
    }


def _compute_hash_result(
    hash_registry: HashRegistry | HashLookupResult | None,
    file_data: bytes,
) -> HashLookupResult:
    """
    Compute the SHA-256 digest of the uploaded bytes and return the
    typed :class:`HashLookupResult` for that digest.

    The digest is computed on the ORIGINAL upload bytes — before any
    PIL decode or re-encode — so the digest matches what a user would
    get by running ``sha256sum`` on the same file.

    ``hash_registry`` may be:

    * a live :class:`HashRegistry` — perform the lookup normally.
    * a :class:`HashLookupResult` — a typed startup-failure sentinel
      from :func:`load_registry` (either ``REGISTRY_UNAVAILABLE`` or
      ``INVALID_REGISTRY``). The distinction MUST be preserved: an
      invalid registry file is a data-quality problem the operator
      should see, not a silent "unavailable" downgrade.
    * ``None`` — no registry is attached to this backend build at all
      → :attr:`HashLookupStatus.REGISTRY_UNAVAILABLE`.
    """
    from src.genai_detection.hash_module import (
        SCHEME_NAME as _HASH_SCHEME,
        SCOPE_STATEMENT as _HASH_SCOPE,
    )

    digest = sha256_bytes(file_data)

    # Typed startup-failure sentinel from load_registry(). Preserve the
    # original status (unavailable vs invalid) and the diagnostic
    # ``error_details``; only fill in the digest for this upload.
    if isinstance(hash_registry, HashLookupResult):
        return hash_registry.model_copy(update={"sha256": digest})

    if hash_registry is None:
        return HashLookupResult(
            scheme=_HASH_SCHEME,
            sha256=digest,
            status=HashLookupStatus.REGISTRY_UNAVAILABLE,
            match=None,
            registry_available=False,
            registry_path=None,
            registry_entry_count=None,
            rationale=(
                "No hash registry is attached to this backend build. "
                "Hash evidence is INCONCLUSIVE — nothing was compared. "
                "This is NOT the same as 'no match' or 'not AI-generated'."
            ),
            error_details="hash_registry is None on the server object.",
            scope_statement=_HASH_SCOPE,
        )

    try:
        return hash_registry.lookup(digest)
    except Exception as exc:
        traceback.print_exc()
        return HashLookupResult(
            scheme=_HASH_SCHEME,
            sha256=digest,
            status=HashLookupStatus.ERROR,
            match=None,
            registry_available=True,
            registry_path=str(getattr(hash_registry, "path", "")) or None,
            registry_entry_count=None,
            rationale="Hash registry lookup raised unexpectedly.",
            error_details=f"{type(exc).__name__}: {exc}",
            scope_statement=_HASH_SCOPE,
        )


def _build_hash_payload(
    hash_registry: HashRegistry | HashLookupResult | None,
    file_data: bytes,
) -> dict[str, object]:
    """Back-compat shim used by a couple of tests. Prefer
    :func:`_compute_hash_result` + :func:`_hash_result_to_dict` in new
    code so the typed result can also feed Level-2 assessment."""
    return _hash_result_to_dict(_compute_hash_result(hash_registry, file_data))


def _temp_suffix_for(filename: str | None) -> str:
    """ExifTool's handling is file-type dependent, so keep the uploaded extension when it's a known image type."""
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix in _ALLOWED_UPLOAD_SUFFIXES:
            return suffix
    return ".png"


def run_analysis_pipeline(
    file_data,
    params,
    visual_classifier,
    deepfake_classifier,
    filename=None,
    watermark_detector=None,
    hash_registry=None,
    ai_watermark_registry: AIOriginWatermarkRegistry | None = None,
):
    """
    Runs the full three-level evidence pipeline against one uploaded image.

    Level 1 — continuous inferential AI-origin scoring (MSc-canonical
    ``VisualInferentialFusion``, 2026-09-20). ``P_I(AI)`` is the face-aware
    visual inferential score ``max(P(AI)_v, P(AI)_vcf)`` when a face crop
    is available, else ``P(AI)_v``. The ``theta_v`` threshold
    (``config.VISUAL_DECISION_THRESHOLD``) is validation-selected — see
    ``outputs/visual_threshold_calibration_validation/``. Conventional
    (unauthenticated) metadata is still extracted and scored so the UI can
    render it as parallel contextual evidence, but it has zero effect on
    the canonical Level-1 score. The historical work-placement
    ``WeightedAverageFusion`` remains selectable via
    ``config.FUSION_STRATEGY = "weighted_average"`` for reproducing the
    E1@0.16 and E6 run_03 archives, but is not the canonical strategy.

    Level 2 — overall AI-origin assessment (MSc extension).
        The continuous score is combined with typed structured evidence
        from three additional transparency mechanisms — C2PA provenance,
        Adobe TrustMark watermarks (only via the explicit AI-origin
        payload registry), and SHA-256 registry lookups. The output is an
        :class:`AIOriginAssessment` with status
        ``AI_SUPPORTED`` / ``INCONCLUSIVE`` / ``CONFLICTING_EVIDENCE``.

    Level 3 — conditional deepfake-relevant semantic assessment.
        Runs only when Level 2 == ``AI_SUPPORTED``. Reports the person /
        place indicators separately (YuNet face confidence, DINOv2
        landmark cosine similarity) — no composite deepfake probability
        is computed, because averaging those uncalibrated scalars would
        not have a defensible interpretation.

    ``watermark_detector`` is optional. When absent the response still
    carries a ``watermark`` block with ``status=detector_unavailable``
    so the UI can render a stable card on every build. The typed result
    is consumed by Level 2 regardless — an unavailable detector maps to
    an INCONCLUSIVE watermark component, never to "no watermark".

    ``hash_registry`` is optional. The SHA-256 digest of the ORIGINAL
    uploaded bytes is always computed. When a registry is supplied, its
    lookup result populates the ``hash`` section AND feeds Level 2 via
    the matched record's origin label.

    ``ai_watermark_registry`` is the explicit POC semantic mapping
    deciding which decoded TrustMark payloads count as AI-origin
    markers (W+). Defaults to the module-shipped registry when omitted.
    """
    if ai_watermark_registry is None:
        ai_watermark_registry = load_ai_origin_watermark_registry()
    # SHA-256 must be computed on the ORIGINAL bytes, before any PIL
    # decode or re-encode — otherwise the digest is a digest of Pillow's
    # canonicalisation, not of the file the user uploaded.
    #
    # We keep the typed HashLookupResult around: Level-2 assessment
    # needs it (an EXACT_MATCH against an AI-labelled record is H+),
    # and the JSON dict is a straight shape-conversion of it.
    hash_result = _compute_hash_result(hash_registry, file_data)
    hash_payload = _hash_result_to_dict(hash_result)

    pil_image = Image.open(io.BytesIO(file_data))
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Metadata analysis (needs file path for exiftool)
    with tempfile.NamedTemporaryFile(suffix=_temp_suffix_for(filename), delete=False) as tmp:
        tmp.write(file_data)
        tmp.flush()
        tmp_path = tmp.name

    try:
        meta_result = analyse_image(tmp_path)
    finally:
        os.unlink(tmp_path)

    # Visual classifier (whole image)
    visual_result = visual_classifier.predict(pil_image)
    visual_ai_prob = extract_visual_ai_probability(visual_result)

    # Global YuNet Saliency Map for whole image
    try:
        # Use large patch/stride for whole image speed
        patch_size = max(16, int(min(pil_image.size) / 16))
        stride = max(8, int(patch_size / 2))
        saliency_map = compute_occlusion_saliency(
            deepfake_classifier.face_detector, 
            pil_image, 
            patch_size=patch_size, 
            stride=stride
        )
        
        # Overlay and convert to base64
        img_np = np.array(pil_image)
        overlay_rgb = _overlay_heatmap(img_np, saliency_map, alpha=0.5, cmap="hot")
        overlay_uint8 = (overlay_rgb * 255).astype(np.uint8)
        
        buffered = io.BytesIO()
        Image.fromarray(overlay_uint8).save(buffered, format="JPEG", quality=85)
        visual_gradcam_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    except Exception as e:
        traceback.print_exc()
        print(f"[YuNet Saliency] Whole-image heatmap failed: {e}")
        visual_gradcam_b64 = None

    # Face crop detection & classification
    face_res = deepfake_classifier.predict_face(pil_image)
    bbox = face_res.get("bbox")
    
    cropped_visual_result = None
    cropped_visual_ai_prob = None
    cropped_face_b64 = None
    cropped_gradcam_b64 = None
    
    if bbox is not None:
        cropped_face = crop_face_region(pil_image, bbox, padding=config.FACE_PADDING)
        
        buffered = io.BytesIO()
        cropped_face.save(buffered, format="JPEG")
        cropped_face_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        cropped_visual_result = visual_classifier.predict(cropped_face)
        cropped_visual_ai_prob = extract_visual_ai_probability(cropped_visual_result)

        try:
            # For cropped face, use a smaller patch size
            patch_size = max(4, int(min(cropped_face.size) / 8))
            stride = max(2, int(patch_size / 2))
            crop_saliency = compute_occlusion_saliency(
                deepfake_classifier.face_detector,
                cropped_face,
                patch_size=patch_size,
                stride=stride
            )
            # Normalize crop saliency
            if crop_saliency.max() > 0:
                crop_saliency = crop_saliency / crop_saliency.max()
                
            crop_img_np = np.array(cropped_face)
            crop_overlay_rgb = _overlay_heatmap(crop_img_np, crop_saliency, alpha=0.5, cmap="jet")
            crop_overlay_uint8 = (crop_overlay_rgb * 255).astype(np.uint8)
            
            buffered2 = io.BytesIO()
            Image.fromarray(crop_overlay_uint8).save(buffered2, format="JPEG", quality=85)
            cropped_gradcam_b64 = base64.b64encode(buffered2.getvalue()).decode("utf-8")
        except Exception as e:
            traceback.print_exc()
            print(f"[YuNet Saliency] Cropped-face heatmap failed: {e}")
            cropped_gradcam_b64 = None

    # Decision fusion
    strategy_name = config.FUSION_STRATEGY
    if strategy_name == "visual_inferential":
        # MSc-canonical (David, 2026-09-20) — face-aware visual-only
        # inferential score. Metadata is passed through so the FusionResult
        # can show it in the explanation for the UI's metadata card, but it
        # has zero numerical effect on the canonical Level-1 score.
        strategy = get_fusion_strategy(
            "visual_inferential",
            decision_threshold=config.VISUAL_DECISION_THRESHOLD,
        )
        inferential_threshold = config.VISUAL_DECISION_THRESHOLD
    elif strategy_name == "weighted_average":
        # HISTORICAL / legacy — reproduces the placement-report and E1@0.16
        # numbers exactly; not the canonical MSc code path.
        strategy = get_fusion_strategy(
            "weighted_average",
            w_meta=config.W_META,
            w_visual=config.W_VISUAL,
            decision_threshold=config.WA_DECISION_THRESHOLD,
            meta_accuracy=config.META_ACCURACY,
            visual_accuracy=config.VISUAL_ACCURACY,
        )
        inferential_threshold = config.WA_DECISION_THRESHOLD
    elif strategy_name == "conservative_threshold":
        strategy = get_fusion_strategy(
            "conservative_threshold",
            meta_threshold=config.CT_META_THRESHOLD,
            visual_threshold=config.CT_VISUAL_THRESHOLD,
        )
        # Experimental AND-gate has no continuous threshold semantics that
        # map onto Level 2 — reuse the visual threshold for I+ so the two
        # levels stay consistent when this experimental strategy is on.
        inferential_threshold = config.VISUAL_DECISION_THRESHOLD
    elif strategy_name == "bayesian":
        strategy = get_fusion_strategy(
            "bayesian",
            prior=config.BAYES_PRIOR,
            decision_threshold=config.BAYES_THRESHOLD,
        )
        inferential_threshold = config.BAYES_THRESHOLD
    else:
        raise ValueError(f"Unknown fusion strategy '{strategy_name}'")

    # Level 1 — continuous inferential AI-origin score.
    # Under the MSc-canonical strategy (VisualInferentialFusion) this is the
    # face-aware visual-only score P_v* = max(P_v, P_v_face). Metadata is
    # NOT numerically fused into the canonical score; it is exposed in the
    # response so the frontend can render it as parallel contextual evidence.
    fusion_result = strategy.fuse(
        metadata_ai_prob=meta_result.ai_probability,
        visual_ai_prob=visual_ai_prob,
        cropped_visual_ai_prob=cropped_visual_ai_prob,
    )

    # Watermark detection runs on the original bytes — moved ahead of
    # Level-2 assessment because the typed TrustMarkResult is one of
    # its four inputs. Runs even for inferential-inconclusive cases: a
    # registered AI-origin payload can trigger AI_SUPPORTED on its own.
    watermark_result = _run_watermark_detector(watermark_detector, file_data)

    # Level 2 — overall AI-origin assessment (MSc extension).
    # Combines the continuous inferential score with typed structured
    # evidence from C2PA provenance, TrustMark watermarks (only via the
    # explicit AI-origin payload registry) and SHA-256 registry lookups.
    ai_origin_assessment = assess_ai_origin(
        fusion_result=fusion_result,
        provenance=meta_result.provenance,
        watermark=watermark_result,
        hash_lookup=hash_result,
        ai_watermark_registry=ai_watermark_registry,
        inferential_threshold=inferential_threshold,
    )

    # Level 3 — conditional deepfake-relevant semantic assessment.
    # The gate is now Level 2's AI_SUPPORTED status, NOT the raw Level-1
    # `fusion_result.is_ai` — structured evidence may trigger this stage
    # even below the inferential threshold, and contradictory evidence
    # must withhold it even above the inferential threshold.
    deepfake_result_data = None
    face_indicator = False
    place_indicator = False
    if ai_origin_assessment.status is AIOriginStatus.AI_SUPPORTED:
        deepfake_result = deepfake_classifier.predict(pil_image)
        da = deepfake_result.get("deepfake_analysis")

        # Individual semantic indicators — presented separately in the
        # UI. Deliberately NOT averaged into a composite deepfake
        # "probability": YuNet confidence and DINOv2 cosine similarity
        # are uncalibrated and semantically distinct quantities, and a
        # naive mean would have no defensible interpretation.
        face_indicator = bool(da.get("has_face", False)) if da else False
        place_indicator = bool(da.get("has_place", False)) if da else False

        deepfake_result_data = {
            "assessment_triggered": True,
            "person_indicator": {
                "detected": face_indicator,
                "analysis": da.get("face_analysis") if da else None,
            },
            "place_indicator": {
                "detected": place_indicator,
                "analysis": da.get("landmark_analysis") if da else None,
            },
            # Back-compat aliases for any frontend still reading the
            # old shape — never rely on these in new code.
            "has_face": face_indicator,
            "has_place": place_indicator,
            "face_analysis": da.get("face_analysis") if da else None,
            "landmark_analysis": da.get("landmark_analysis") if da else None,
        }
    elif ai_origin_assessment.status is AIOriginStatus.INCONCLUSIVE:
        deepfake_result_data = {
            "assessment_triggered": False,
            "withheld_reason": "inconclusive_ai_origin",
            "withheld_message": (
                "Deepfake assessment not triggered because AI-origin "
                "evidence was insufficient."
            ),
        }
    else:  # CONFLICTING_EVIDENCE
        deepfake_result_data = {
            "assessment_triggered": False,
            "withheld_reason": "conflicting_evidence",
            "withheld_message": (
                "Deepfake assessment withheld because the origin "
                "evidence is contradictory."
            ),
        }

    # Verdict — the top-of-UI summary label. Depends on Level 2 status
    # and, for AI_SUPPORTED, on whether at least one person/place
    # indicator was detected.
    if ai_origin_assessment.status is AIOriginStatus.INCONCLUSIVE:
        verdict = "Inconclusive"
        verdict_type = "inconclusive"
    elif ai_origin_assessment.status is AIOriginStatus.CONFLICTING_EVIDENCE:
        verdict = "Conflicting Evidence"
        verdict_type = "conflicting_evidence"
    elif face_indicator or place_indicator:
        verdict = "Potential Deepfake"
        verdict_type = "deepfake"
    else:
        verdict = "Likely AI Generated"
        verdict_type = "ai_generated"

    meta_features = meta_result.features
    meta_features_dict = {
        "has_make": meta_features.has_make,
        "has_model": meta_features.has_model,
        "has_lens_model": meta_features.has_lens_model,
        "has_makernote": meta_features.has_makernote,
        "has_gps": meta_features.has_gps,
        # Raw C2PA marker only — cryptographic validation lives on
        # `provenance` below. The old `has_c2pa` alias is kept so
        # older frontend builds keep rendering while they migrate.
        "has_c2pa_marker": meta_features.has_c2pa_marker,
        "has_c2pa": meta_features.has_c2pa_marker,
        "has_ai_claim": meta_features.has_ai_claim,
        "has_camera_claim": meta_features.has_camera_claim,
        "has_edit_claim": meta_features.has_edit_claim,
        "unverified_ai_provider_hints": meta_features.unverified_ai_provider_hints,
        "suspicious_only_software_tags": meta_features.suspicious_only_software_tags,
        "suspicious_perfect_timestamp": meta_features.suspicious_perfect_timestamp,
    }

    # Watermark evidence (Adobe TrustMark, scheme-specific). Already
    # computed above so Level-2 assessment could consume it; now shape
    # it to a JSON dict for the frontend Watermark card. The AI-origin
    # registry membership is baked into the dict so the UI can render
    # "AI-origin payload" vs "generic payload" without re-doing the
    # lookup.
    watermark_dict = _watermark_result_to_dict(watermark_result, ai_watermark_registry)

    # Provenance is a SEPARATE evidence object under Level 1's fusion
    # (its formula stays unchanged) — but Level 2 consumes its typed
    # result to decide C+ / contradictory-evidence.
    provenance = meta_result.provenance
    provenance_dict = {
        "status": provenance.status.value,
        "manifest_found": provenance.manifest_found,
        "validation_passed": provenance.validation_passed,
        "signer_trusted": provenance.signer_trusted,
        "validation_state": provenance.validation_state,
        "validation_errors": provenance.validation_errors,
        "origin_claim": provenance.origin_claim.value,
        "has_ai_generation_assertion": provenance.has_ai_generation_assertion,
        "has_ai_manipulation_assertion": provenance.has_ai_manipulation_assertion,
        "claim_generator": provenance.claim_generator,
        "software_agents": provenance.software_agents,
        "actions": provenance.actions,
        "digital_source_types": provenance.digital_source_types,
        "rationale": provenance.rationale,
    }

    return {
        "verdict": verdict,
        "verdict_type": verdict_type,
        # Level 1 — continuous inferential AI-origin score. This is the
        # composite decision-support estimate inherited from the
        # work-placement architecture — NOT a statistically calibrated
        # probability of authenticity. The UI must present it under a
        # subtitle to that effect (see web/index.html).
        "fusion": {
            "probability": fusion_result.ai_probability,
            "is_ai": fusion_result.is_ai,
            "strategy_name": fusion_result.formula_name,
            "explanation": fusion_result.explanation,
        },
        # Level 2 — overall AI-origin assessment. Combines Level 1 with
        # typed structured evidence from provenance, watermark and hash.
        # Consumers should treat this — not fusion.is_ai — as the
        # authoritative gate on the deepfake stage.
        "ai_origin_assessment": ai_origin_assessment.model_dump(mode="json"),
        "metadata": {
            "probability": meta_result.ai_probability,
            "decision": meta_result.decision,
            "rationale": meta_result.rationale,
            "features": meta_features_dict,
        },
        "provenance": provenance_dict,
        "watermark": watermark_dict,
        # SHA-256 byte-exact fingerprint of the uploaded bytes plus the
        # optional registry-lookup result. Never fed into fusion — see
        # run_analysis_pipeline docstring and CLAUDE.md's fusion rule.
        "hash": hash_payload,
        "visual": {
            "probability": visual_ai_prob,
            "prediction": visual_result["prediction"],
            "confidence": visual_result["confidence"],
            "all_scores": visual_result["all_scores"],
            "gradcam_b64": visual_gradcam_b64,
        },
        "cropped_visual": {
            "probability": cropped_visual_ai_prob,
            "prediction": cropped_visual_result["prediction"] if cropped_visual_result else None,
            "confidence": cropped_visual_result["confidence"] if cropped_visual_result else None,
            "all_scores": cropped_visual_result["all_scores"] if cropped_visual_result else None,
            "cropped_face_b64": cropped_face_b64,
            "gradcam_b64": cropped_gradcam_b64 if cropped_visual_result else None,
        } if cropped_visual_result else None,
        "deepfake": deepfake_result_data,
    }


def find_free_port():
    for port in range(5000, 6000):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', port))
                return port
            except socket.error:
                continue
    raise RuntimeError("Could not find an available port in the 5000-6000 range.")


class PipelineHTTPServer(HTTPServer):
    def __init__(
        self,
        server_address,
        RequestHandlerClass,
        visual_classifier,
        deepfake_classifier,
        watermark_detector=None,
        hash_registry=None,
        ai_watermark_registry: AIOriginWatermarkRegistry | None = None,
    ):
        self.visual_classifier = visual_classifier
        self.deepfake_classifier = deepfake_classifier
        # Optional and cheap to attach — the detector loads its model
        # only on the first watermark analysis, never at startup.
        self.watermark_detector = watermark_detector
        # Optional in-memory hash registry — a tiny text lookup table.
        # Loading fails soft: an unavailable/invalid registry surfaces
        # in the Hash Evidence card, not as a server crash.
        self.hash_registry = hash_registry
        # Explicit POC mapping deciding which decoded TrustMark payloads
        # count as AI-origin markers (W+). Loaded once at startup so a
        # request never touches the filesystem; loading failures fall
        # back to an empty registry (no payload counts as AI-origin).
        self.ai_watermark_registry = (
            ai_watermark_registry
            if ai_watermark_registry is not None
            else load_ai_origin_watermark_registry()
        )
        super().__init__(server_address, RequestHandlerClass)


def create_server(
    visual_classifier,
    deepfake_classifier,
    watermark_detector=None,
    hash_registry=None,
    ai_watermark_registry: AIOriginWatermarkRegistry | None = None,
):
    """Binds a PipelineHTTPServer on a free localhost port and returns (server, url)."""
    port = find_free_port()
    server = PipelineHTTPServer(
        ('127.0.0.1', port),
        PipelineRequestHandler,
        visual_classifier,
        deepfake_classifier,
        watermark_detector=watermark_detector,
        hash_registry=hash_registry,
        ai_watermark_registry=ai_watermark_registry,
    )
    return server, f"http://127.0.0.1:{port}"


def start_server_thread(
    visual_classifier,
    deepfake_classifier,
    watermark_detector=None,
    hash_registry=None,
    ai_watermark_registry: AIOriginWatermarkRegistry | None = None,
):
    global _active_server, _server_thread

    if _active_server is not None:
        print("Stopping existing web server...")
        _active_server.shutdown()
        _active_server.server_close()
        _active_server = None
        if _server_thread is not None:
            _server_thread.join()
            _server_thread = None

    server, url = create_server(
        visual_classifier,
        deepfake_classifier,
        watermark_detector=watermark_detector,
        hash_registry=hash_registry,
        ai_watermark_registry=ai_watermark_registry,
    )
    _active_server = server

    def serve():
        server.serve_forever()

    _server_thread = threading.Thread(target=serve, daemon=True)
    _server_thread.start()

    print(f"\nSeeing through Deepfakes web interface is live!")
    print(f"URL: {url}")
    print("Opening browser window automatically...")
    webbrowser.open(url)
    return url


@atexit.register
def stop_server():
    global _active_server
    if _active_server is not None:
        print("Shutting down active web server...")
        _active_server.shutdown()
        _active_server.server_close()
        _active_server = None


if __name__ == "__main__":
    print("Starting in Standalone mode. Initializing models...")
    from src.genai_detection.visual_module.visual_classifier import CommunityForensicsClassifier, COMMFOR_MODEL_384
    from src.deepfake_detection.deepfake_classifier import DeepfakeClassifier

    # Canonical visual backbone (David, 2026-08-12): OwensLab/commfor-model-384,
    # official Community Forensics weights (Park & Owens, arXiv:2411.04125),
    # used out of the box with no fine-tuning delta. Chosen over the run_01
    # fine-tuned ViT for generalisation to unseen generators — see
    # run_07_visual_backend_comparison_eval_results.json: pooled AUC 0.994 vs
    # 0.761 on the 21-generator external Community Forensics eval set (the
    # fine-tuned model wins only in-distribution, AUC 0.921 vs 0.822, which is
    # not the property that matters long-term). VISUAL_ACCURACY in config.py
    # was updated to match (see that file's docstring).
    deepfake_index_path = PROJECT_ROOT / "src" / "deepfake_detection" / "models" / "landmarks_index.faiss"
    deepfake_meta_path  = PROJECT_ROOT / "src" / "deepfake_detection" / "models" / "landmarks_metadata.json"

    print(f"Loading visual classifier ({COMMFOR_MODEL_384})...")
    visual_model = CommunityForensicsClassifier(repo_id=COMMFOR_MODEL_384)

    print("Loading deepfake classifier...")
    deepfake_model = DeepfakeClassifier(
        index_path=str(deepfake_index_path),
        metadata_path=str(deepfake_meta_path),
    )

    # Attach the TrustMark watermark detector. Construction is cheap:
    # no model weights load until the first watermark analysis request,
    # so a missing/unreachable trustmark package cannot block startup.
    watermark_model = TrustMarkDetector()

    # Attach the hash registry, if configured. load_hash_registry returns
    # either a live HashRegistry or a typed HashLookupResult describing
    # the failure (REGISTRY_UNAVAILABLE vs INVALID_REGISTRY). The typed
    # sentinel is forwarded intact so /api/analyse can report the exact
    # failure mode with its diagnostic details — dropping it to None
    # would collapse "malformed registry" down to "no registry", which
    # hides a real operator problem.
    loaded_hash_registry = load_hash_registry()
    hash_registry = loaded_hash_registry  # HashRegistry OR HashLookupResult
    if isinstance(loaded_hash_registry, HashRegistry):
        print(f"Hash registry loaded: {loaded_hash_registry.path} ({len(loaded_hash_registry)} records).")
    else:
        print(
            f"Hash registry load failed → {loaded_hash_registry.status.value}: "
            f"{loaded_hash_registry.error_details}"
        )

    server, url = create_server(
        visual_model,
        deepfake_model,
        watermark_detector=watermark_model,
        hash_registry=hash_registry,
    )
    print(f"\nStandalone server running at {url}")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping standalone server...")
        server.shutdown()
        server.server_close()

"""Method illustration for Section 3.3.3: how TrustMark Q outcomes are reported.

Renders a matched E2 baseline pair (watermarked positive vs. unwatermarked
control of the same source image, ``original_copy`` condition) as typeset
extracts of the real rows in ``outputs/robustness_trustmark_v2/detailed_results.csv``,
plus a separate grey decision key for the non-verification states.

Every displayed field value is read from the CSV at render time; nothing is
typed in by hand. The absolute ``source_path`` is redacted and the SHA-256
digest truncated. The E2 CSV has no decoded-payload column, so no payload is
shown.

    python -m src.genai_detection.evaluation.plot_trustmark_outcome_figure
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src import PROJECT_ROOT

CSV_PATH = PROJECT_ROOT / "outputs" / "robustness_trustmark_v2" / "detailed_results.csv"
OUT_DIR = PROJECT_ROOT / "outputs" / "trustmark_outcome_figure"
IMAGE_ID = "real-metadata-place-face_src00000.png"
TRANSFORMATION = "original_copy"

FIELDS = [
    "image_id",
    "cohort",
    "transformation",
    "signal",
    "detector_available",
    "trustmark_variant",
    "status",
    "trustmark_schema_version",
    "error_details",
    "expected_status",
    "outcome",
    "source_path",
    "sha256_source",
]

BLUE = "#0072B2"
BLUE_TINT = "#DCEBF5"
INK = "#1F1F1F"
MUTED = "#5E5E5E"
GREY_FILL = "#ECECEC"
GREY_EDGE = "#9A9A9A"
GREY_TEXT = "#4A4A4A"
MONO = "DejaVu Sans Mono"


def load_pair() -> tuple[dict, dict, dict]:
    """Return (positive_row, control_row, e2_stats) with CSV line numbers."""
    positive = control = None
    tm_statuses: dict[str, int] = {}
    tm_rows = 0
    with CSV_PATH.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for line_no, row in enumerate(reader, start=2):  # header is line 1
            if row["signal"] != "trustmark":
                continue
            tm_rows += 1
            tm_statuses[row["status"]] = tm_statuses.get(row["status"], 0) + 1
            if row["image_id"] == IMAGE_ID and row["transformation"] == TRANSFORMATION:
                row = dict(row, _line=line_no)
                if row["cohort"] == "watermarked_positive":
                    positive = row
                elif row["cohort"] == "unwatermarked_control":
                    control = row
    if positive is None or control is None:
        raise SystemExit(f"Matched pair for {IMAGE_ID} not found in {CSV_PATH}")
    if positive["sha256_source"] != control["sha256_source"]:
        raise SystemExit("Pair does not share a source digest — not a matched pair.")
    return positive, control, {"rows": tm_rows, "statuses": tm_statuses}


def display_value(field: str, value: str) -> str:
    if field == "source_path":
        return "<project>/" + value.split("Seeing-Through-Deepfakes/", 1)[-1]
    if field == "sha256_source":
        return value[:16] + "…"
    if value == "":
        return "(empty)"
    return value


def draw_extract(ax, row: dict, x: float, y_top: float, line_h: float, highlight: str) -> None:
    ax.text(x, y_top, f"detailed_results.csv · line {row['_line']}", fontsize=6.6,
            color=MUTED, family=MONO, va="top")
    y = y_top - line_h * 1.35
    for field in FIELDS:
        value = display_value(field, row[field])
        if field == "status":
            if highlight == "fill":
                box = FancyBboxPatch((x - 0.006, y - line_h * 0.78), 0.545, line_h * 0.98,
                                     boxstyle="round,pad=0.002,rounding_size=0.006",
                                     fc=BLUE, ec=BLUE, lw=0.8, zorder=1)
                colour, weight = "white", "bold"
            else:
                box = FancyBboxPatch((x - 0.006, y - line_h * 0.78), 0.545, line_h * 0.98,
                                     boxstyle="round,pad=0.002,rounding_size=0.006",
                                     fc="white", ec=INK, lw=1.1, zorder=1)
                colour, weight = INK, "bold"
            ax.add_patch(box)
        else:
            colour, weight = INK, "normal"
        ax.text(x, y, f"{field:<25}", fontsize=7, family=MONO, va="top",
                color=colour if field == "status" else MUTED, weight=weight, zorder=2)
        ax.text(x + 0.232, y, value, fontsize=7, family=MONO, va="top",
                color=colour, weight=weight, zorder=2)
        y -= line_h


def draw_panel(ax, y0: float, h: float, letter: str, title: str, row: dict,
               highlight: str, badge: str, meaning: list[str], notes: list[str]) -> None:
    ax.add_patch(FancyBboxPatch((0.0, y0), 1.0, h,
                                boxstyle="round,pad=0,rounding_size=0.012",
                                fc="white", ec="#BDBDBD", lw=0.8))
    ax.text(0.018, y0 + h - 0.016, f"({letter})  {title}", fontsize=8.6,
            weight="bold", color=INK, va="top")
    draw_extract(ax, row, 0.024, y0 + h - 0.052, 0.0205, highlight)

    # Interpretation column.
    xi, wi = 0.600, 0.382
    top = y0 + h - 0.062
    if highlight == "fill":
        ax.add_patch(FancyBboxPatch((xi, top - 0.040), wi, 0.040,
                                    boxstyle="round,pad=0,rounding_size=0.008",
                                    fc=BLUE, ec=BLUE))
        ax.text(xi + wi / 2, top - 0.020, badge, fontsize=10, weight="bold",
                color="white", ha="center", va="center")
        body_fc, body_ec = BLUE_TINT, BLUE
    else:
        ax.add_patch(FancyBboxPatch((xi, top - 0.040), wi, 0.040,
                                    boxstyle="round,pad=0,rounding_size=0.008",
                                    fc="white", ec=INK, lw=1.3))
        ax.text(xi + wi / 2, top - 0.020, badge, fontsize=10, weight="bold",
                color=INK, ha="center", va="center")
        body_fc, body_ec = "#F7F7F7", INK
    body_h = 0.020 * len(meaning) + 0.022
    ax.add_patch(FancyBboxPatch((xi, top - 0.050 - body_h), wi, body_h,
                                boxstyle="round,pad=0,rounding_size=0.008",
                                fc=body_fc, ec=body_ec, lw=0.6))
    yy = top - 0.061
    for i, line in enumerate(meaning):
        ax.text(xi + 0.012, yy, line, fontsize=7.6, va="top", color=INK,
                weight="bold" if i == 0 else "normal")
        yy -= 0.020
    yy = top - 0.060 - body_h
    for line in notes:
        ax.text(xi + 0.004, yy, line, fontsize=6.6, va="top", color=MUTED, style="italic")
        yy -= 0.0175


def main() -> None:
    positive, control, stats = load_pair()
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(7.0, 8.0))
    ax = fig.add_axes([0.02, 0.01, 0.96, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.0, 0.995,
            "E2 baseline pair · TrustMark Q · condition original_copy · same source image "
            "(identical sha256_source)",
            fontsize=7.4, color=MUTED, va="top")

    draw_panel(
        ax, 0.635, 0.345, "a", "TrustMark-marked image (watermarked_positive)",
        positive, "fill", "DETECTED",
        ["Evidence of a scheme-specific",
         "watermark signal (TrustMark Q).",
         "Not proof that the image is",
         "AI-generated."],
        ["Source belongs to the real class; the mark",
         "was embedded experimentally in E2.",
         "Decoded payload: not recorded in E2 output",
         "(no payload column), so none is shown."],
    )
    draw_panel(
        ax, 0.270, 0.345, "b", "Unwatermarked control (unwatermarked_control)",
        control, "outline", "NOT_DETECTED",
        ["Detector ran; mark not identified.",
         "Not proof of camera or human",
         "origin."],
        ["detector_available = True: the check was",
         "completed, so a negative result is valid",
         "for this scheme only."],
    )

    # Grey decision key — visually separate, not an observed E2 result.
    ky, kh = 0.0, 0.225
    ax.add_patch(FancyBboxPatch((0.0, ky), 1.0, kh,
                                boxstyle="round,pad=0,rounding_size=0.012",
                                fc=GREY_FILL, ec=GREY_EDGE, lw=0.9, ls=(0, (4, 2))))
    ax.text(0.018, ky + kh - 0.016, "Decision key: verification could not be completed",
            fontsize=8.6, weight="bold", color=GREY_TEXT, va="top")
    ax.text(0.018, ky + kh - 0.042,
            "Recorded as its own state; must never be recorded as NOT_DETECTED "
            "and carries no evidence about the image.",
            fontsize=7.3, color=GREY_TEXT, va="top")
    key_rows = [
        ("DETECTOR_UNAVAILABLE", "TrustMark library or model weights could not be loaded;"
                                 " the question was not answered."),
        ("ERROR", "Execution error: an exception was raised while decoding or"
                  " transforming the input."),
        ("UNSUPPORTED", "Unsupported input: variant, input type or scheme outside"
                        " the detector's scope."),
    ]
    yk = ky + kh - 0.078
    for state, text in key_rows:
        ax.add_patch(FancyBboxPatch((0.024, yk - 0.024), 0.235, 0.028,
                                    boxstyle="round,pad=0,rounding_size=0.006",
                                    fc="white", ec=GREY_EDGE, lw=0.8))
        ax.text(0.1415, yk - 0.010, state, fontsize=7.2, family=MONO, weight="bold",
                color=GREY_TEXT, ha="center", va="center")
        ax.text(0.275, yk - 0.010, text, fontsize=7.1, color=GREY_TEXT, va="center")
        yk -= 0.040
    observed = ", ".join(f"{k}: {v}" for k, v in sorted(stats["statuses"].items()))
    ax.text(0.018, ky + 0.014,
            f"Illustrative key only: none of these states occurred in the {stats['rows']} "
            f"E2 TrustMark rows ({observed}).",
            fontsize=6.6, color=GREY_TEXT, style="italic", va="bottom")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"fig_3_3_3_trustmark_outcomes.{ext}", dpi=300,
                    facecolor="white")
    print(f"positive: line {positive['_line']}  control: line {control['_line']}")
    print(f"trustmark rows={stats['rows']} statuses={stats['statuses']}")
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()

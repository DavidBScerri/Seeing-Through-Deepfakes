"""
Score every image of one partition with the Level 1 face-aware visual score,
at full precision (correction 3.1 / 5.1).

Uses the scoring functions of the original calibration script unchanged.
Writes detailed_scores.csv only: no threshold is applied, selected or
reported, so it is safe to use on a test partition. Run with the project root
as the working directory:

    PYTHONPATH="$PWD" python <clone>/scripts/correction_3_1/score_split.py \
        --split-dir <partition> --output-dir <folder>
"""
import argparse
from pathlib import Path

from src.genai_detection.evaluation.visual_threshold_calibration_validation import (
    COMMFOR_MODEL_384,
    CommunityForensicsClassifier,
    _make_yunet,
    _score_cohort,
    _write_scores_csv,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.output_dir / "detailed_scores.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = _score_cohort(CommunityForensicsClassifier(repo_id=COMMFOR_MODEL_384),
                            _make_yunet(), args.split_dir, None)
    _write_scores_csv(samples, out)
    print(f"wrote {len(samples)} rows to {out}")


if __name__ == "__main__":
    main()

"""CLI entrypoint for eval-judge-calibration-scorer."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import CalibrationDataError, CalibrationPolicy, PairwiseJudgment, score_judge_calibration


def _demo_judgments() -> List[PairwiseJudgment]:
    return [
        PairwiseJudgment("ex-1", "A", "A", "B", len_a=140, len_b=130),
        PairwiseJudgment("ex-2", "B", "B", "A", len_a=100, len_b=150),
        PairwiseJudgment("ex-3", "tie", "tie", "tie", len_a=120, len_b=125),
        PairwiseJudgment("ex-4", "B", "A", "A", len_a=350, len_b=90),
        PairwiseJudgment("ex-5", "A", "A", "B", len_a=260, len_b=110),
        PairwiseJudgment("ex-6", "B", "tie", "tie", len_a=200, len_b=180),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval-judge-calibration-scorer",
        description="Compute Cohen's kappa, position-swap flip rate, length bias, and tie inflation for LLM judges.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in judge calibration dataset")
    parser.add_argument("--input", type=str, help="Path to JSON file containing list of judgments or {'judgments': [...]}")
    args = parser.parse_args(argv)

    policy = CalibrationPolicy()

    if args.demo:
        rep = score_judge_calibration(_demo_judgments(), policy=policy)
        print(json.dumps({"demo": True, "report": rep.to_dict()}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <path.json> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        rows = raw["judgments"] if isinstance(raw, dict) and "judgments" in raw else raw
        if not isinstance(rows, list):
            raise CalibrationDataError("Input JSON must be a list or {'judgments': [...]}.")
        judgments = [PairwiseJudgment.from_dict(r) for r in rows]
        rep = score_judge_calibration(judgments, policy=policy)
    except (OSError, json.JSONDecodeError, CalibrationDataError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(rep.to_dict(), indent=2))
    return 0 if rep.calibrated else 1


if __name__ == "__main__":
    raise SystemExit(main())

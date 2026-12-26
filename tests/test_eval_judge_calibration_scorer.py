"""Unit tests for eval-judge-calibration-scorer."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from eval_judge_calibration_scorer import (
    CalibrationDataError,
    CalibrationPolicy,
    PairwiseJudgment,
    compute_cohens_kappa,
    score_judge_calibration,
)
from eval_judge_calibration_scorer.cli import main as cli_main


class TestEvalJudgeCalibrationScorer(unittest.TestCase):
    def test_perfect_calibrated_judge(self) -> None:
        items = [
            PairwiseJudgment("1", "A", "A", "B", len_a=100, len_b=100),
            PairwiseJudgment("2", "B", "B", "A", len_a=100, len_b=100),
            PairwiseJudgment("3", "tie", "tie", "tie", len_a=100, len_b=100),
            PairwiseJudgment("4", "A", "A", "B", len_a=110, len_b=105),
        ]
        rep = score_judge_calibration(items)
        self.assertTrue(rep.calibrated)
        self.assertAlmostEqual(rep.cohens_kappa, 1.0)
        self.assertAlmostEqual(rep.position_swap_flip_rate, 0.0)
        self.assertAlmostEqual(rep.tie_inflation_rate, 0.0)

    def test_position_swap_first_slot_bias_detected(self) -> None:
        items = [
            PairwiseJudgment("1", "A", "A", "A"),
            PairwiseJudgment("2", "B", "A", "A"),
            PairwiseJudgment("3", "A", "A", "B"),
            PairwiseJudgment("4", "B", "B", "A"),
        ]
        rep = score_judge_calibration(items)
        self.assertFalse(rep.calibrated)
        self.assertAlmostEqual(rep.position_swap_flip_rate, 0.5)
        self.assertAlmostEqual(rep.first_position_bias_rate, 0.5)

    def test_verbosity_bias_correlation_detected(self) -> None:
        items = [
            PairwiseJudgment("1", "B", "A", len_a=500, len_b=50),
            PairwiseJudgment("2", "A", "B", len_a=40, len_b=450),
            PairwiseJudgment("3", "B", "A", len_a=400, len_b=80),
            PairwiseJudgment("4", "A", "B", len_a=60, len_b=420),
        ]
        rep = score_judge_calibration(items, policy=CalibrationPolicy(max_abs_verbosity_bias=0.2))
        self.assertGreater(rep.judge_length_correlation, 0.9)
        self.assertLess(rep.human_length_correlation, -0.9)
        self.assertFalse(rep.calibrated)

    def test_tie_inflation_flagged(self) -> None:
        items = [
            PairwiseJudgment("1", "A", "tie"),
            PairwiseJudgment("2", "B", "tie"),
            PairwiseJudgment("3", "A", "tie"),
            PairwiseJudgment("4", "B", "B"),
        ]
        rep = score_judge_calibration(items, policy=CalibrationPolicy(max_tie_inflation_rate=0.2))
        self.assertAlmostEqual(rep.human_tie_rate, 0.0)
        self.assertAlmostEqual(rep.judge_tie_rate, 0.75)
        self.assertAlmostEqual(rep.tie_inflation_rate, 0.75)
        self.assertFalse(rep.calibrated)

    def test_cohens_kappa_edge_case_single_class(self) -> None:
        acc, kappa, matrix = compute_cohens_kappa(["A", "A"], ["A", "A"])
        self.assertEqual(acc, 1.0)
        self.assertEqual(kappa, 1.0)
        self.assertEqual(matrix["A"]["A"], 2)

    def test_invalid_labels_or_empty_raises(self) -> None:
        with self.assertRaises(CalibrationDataError):
            score_judge_calibration([])
        with self.assertRaises(CalibrationDataError):
            PairwiseJudgment("x", "C", "A")
        with self.assertRaises(CalibrationDataError):
            PairwiseJudgment("x", "A", "A", len_a=-1)

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertEqual(data["report"]["sample_count"], 6)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "judgments.json"
            p.write_text(
                json.dumps(
                    [
                        {"sample_id": "1", "human_label": "A", "judge_forward": "A", "judge_swapped": "B"},
                        {"sample_id": "2", "human_label": "B", "judge_forward": "B", "judge_swapped": "A"},
                    ]
                ),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(buf2.getvalue())["calibrated"])


if __name__ == "__main__":
    unittest.main()

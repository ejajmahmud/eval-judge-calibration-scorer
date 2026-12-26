"""Pairwise LLM-as-a-Judge calibration and bias diagnostic scorer."""
from .core import (
    CalibrationDataError,
    CalibrationPolicy,
    JudgeCalibrationReport,
    PairwiseJudgment,
    compute_cohens_kappa,
    score_judge_calibration,
)

__version__ = "0.1.0"
__all__ = [
    "CalibrationDataError",
    "CalibrationPolicy",
    "JudgeCalibrationReport",
    "PairwiseJudgment",
    "compute_cohens_kappa",
    "score_judge_calibration",
]

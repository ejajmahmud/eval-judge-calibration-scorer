"""Core agreement, position-swap, verbosity-bias, and tie-inflation metrics."""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class CalibrationDataError(ValueError):
    """Raised when pairwise judgment inputs are empty or contain invalid labels."""


VALID_LABELS = ("A", "B", "tie")
_NUMERIC_PREF = {"A": 1.0, "B": -1.0, "tie": 0.0}
_SWAPPED_EQUIVALENT = {"A": "B", "B": "A", "tie": "tie"}


@dataclass(frozen=True)
class PairwiseJudgment:
    """Single pairwise comparison evaluated by a human and an LLM judge."""

    sample_id: str
    human_label: str
    judge_forward: str
    judge_swapped: Optional[str] = None
    len_a: int = 0
    len_b: int = 0

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise CalibrationDataError("sample_id cannot be empty.")
        if self.human_label not in VALID_LABELS:
            raise CalibrationDataError(f"Invalid human_label '{self.human_label}'; expected one of {VALID_LABELS}.")
        if self.judge_forward not in VALID_LABELS:
            raise CalibrationDataError(f"Invalid judge_forward '{self.judge_forward}'; expected one of {VALID_LABELS}.")
        if self.judge_swapped is not None and self.judge_swapped not in VALID_LABELS:
            raise CalibrationDataError(f"Invalid judge_swapped '{self.judge_swapped}'; expected one of {VALID_LABELS}.")
        if self.len_a < 0 or self.len_b < 0:
            raise CalibrationDataError("Response lengths len_a and len_b must be non-negative.")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PairwiseJudgment":
        if not isinstance(data, dict):
            raise CalibrationDataError("Each judgment item must be a dict.")
        return cls(
            sample_id=str(data.get("sample_id", "")),
            human_label=str(data.get("human_label", "")),
            judge_forward=str(data.get("judge_forward", "")),
            judge_swapped=data.get("judge_swapped"),
            len_a=int(data.get("len_a", 0)),
            len_b=int(data.get("len_b", 0)),
        )


@dataclass(frozen=True)
class CalibrationPolicy:
    """Acceptance thresholds for declaring an LLM judge calibrated."""

    min_cohens_kappa: float = 0.60
    max_position_swap_flip_rate: float = 0.15
    max_abs_verbosity_bias: float = 0.25
    max_tie_inflation_rate: float = 0.15


@dataclass(frozen=True)
class JudgeCalibrationReport:
    """Comprehensive calibration and bias diagnostics for a pairwise LLM judge."""

    sample_count: int
    raw_agreement: float
    cohens_kappa: float
    position_swap_pairs: int
    position_swap_flip_rate: float
    first_position_bias_rate: float
    judge_length_correlation: float
    human_length_correlation: float
    verbosity_bias_delta: float
    human_tie_rate: float
    judge_tie_rate: float
    tie_inflation_rate: float
    confusion_matrix: Dict[str, Dict[str, int]]
    calibrated: bool
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "raw_agreement": round(self.raw_agreement, 4),
            "cohens_kappa": round(self.cohens_kappa, 4),
            "position_swap_pairs": self.position_swap_pairs,
            "position_swap_flip_rate": round(self.position_swap_flip_rate, 4),
            "first_position_bias_rate": round(self.first_position_bias_rate, 4),
            "judge_length_correlation": round(self.judge_length_correlation, 4),
            "human_length_correlation": round(self.human_length_correlation, 4),
            "verbosity_bias_delta": round(self.verbosity_bias_delta, 4),
            "human_tie_rate": round(self.human_tie_rate, 4),
            "judge_tie_rate": round(self.judge_tie_rate, 4),
            "tie_inflation_rate": round(self.tie_inflation_rate, 4),
            "confusion_matrix": self.confusion_matrix,
            "calibrated": self.calibrated,
            "warnings": list(self.warnings),
        }


def compute_cohens_kappa(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = VALID_LABELS,
) -> Tuple[float, float, Dict[str, Dict[str, int]]]:
    """Compute raw agreement, Cohen's kappa, and confusion matrix across labels."""
    if not y_true or len(y_true) != len(y_pred):
        raise CalibrationDataError("y_true and y_pred must be non-empty sequences of equal length.")

    n = len(y_true)
    matrix: Dict[str, Dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        if t not in matrix or p not in matrix[t]:
            raise CalibrationDataError(f"Label pair ({t!r}, {p!r}) outside allowed labels {labels}.")
        matrix[t][p] += 1

    observed = sum(matrix[lbl][lbl] for lbl in labels) / n
    expected = 0.0
    for lbl in labels:
        row_sum = sum(matrix[lbl][col] for col in labels)
        col_sum = sum(matrix[row][lbl] for row in labels)
        expected += (row_sum / n) * (col_sum / n)

    if math.isclose(1.0 - expected, 0.0, abs_tol=1e-12):
        kappa = 1.0 if math.isclose(observed, 1.0, abs_tol=1e-12) else 0.0
    else:
        kappa = (observed - expected) / (1.0 - expected)

    return observed, kappa, matrix


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x < 1e-12 or den_y < 1e-12:
        return 0.0
    return num / (den_x * den_y)


def score_judge_calibration(
    judgments: Sequence[PairwiseJudgment],
    policy: Optional[CalibrationPolicy] = None,
) -> JudgeCalibrationReport:
    """Evaluate pairwise LLM judge agreement, position-swap stability, length bias, and tie inflation."""
    if not judgments:
        raise CalibrationDataError("Judgments list cannot be empty.")

    cfg = policy or CalibrationPolicy()
    y_true = [j.human_label for j in judgments]
    y_pred = [j.judge_forward for j in judgments]

    raw_acc, kappa, matrix = compute_cohens_kappa(y_true, y_pred)

    # Position-swap consistency:
    # In forward order, slot1=A, slot2=B. In swapped order, slot1=B, slot2=A.
    # Order-invariant judge must choose _SWAPPED_EQUIVALENT[judge_forward] when swapped.
    swap_items = [j for j in judgments if j.judge_swapped is not None]
    swap_flips = 0
    first_slot_bias_hits = 0
    for j in swap_items:
        expected_swapped = _SWAPPED_EQUIVALENT[j.judge_forward]
        if j.judge_swapped != expected_swapped:
            swap_flips += 1
            if j.judge_forward == "A" and j.judge_swapped == "A":
                first_slot_bias_hits += 1

    swap_count = len(swap_items)
    flip_rate = (swap_flips / swap_count) if swap_count > 0 else 0.0
    first_pos_rate = (first_slot_bias_hits / swap_count) if swap_count > 0 else 0.0

    # Length / verbosity bias correlation
    len_items = [j for j in judgments if (j.len_a > 0 or j.len_b > 0)]
    if len(len_items) >= 2:
        deltas = [float(j.len_a - j.len_b) for j in len_items]
        judge_scores = [_NUMERIC_PREF[j.judge_forward] for j in len_items]
        human_scores = [_NUMERIC_PREF[j.human_label] for j in len_items]
        judge_len_corr = _pearson(deltas, judge_scores)
        human_len_corr = _pearson(deltas, human_scores)
        verbosity_delta = judge_len_corr - human_len_corr
    else:
        judge_len_corr = 0.0
        human_len_corr = 0.0
        verbosity_delta = 0.0

    # Tie inflation
    n = len(judgments)
    human_tie_rate = sum(1 for j in judgments if j.human_label == "tie") / n
    judge_tie_rate = sum(1 for j in judgments if j.judge_forward == "tie") / n
    tie_inflation = judge_tie_rate - human_tie_rate

    warnings: List[str] = []
    if kappa < cfg.min_cohens_kappa:
        warnings.append(f"Cohen's kappa {kappa:.3f} below floor {cfg.min_cohens_kappa:.3f}.")
    if swap_count > 0 and flip_rate > cfg.max_position_swap_flip_rate:
        warnings.append(f"Position-swap flip rate {flip_rate:.3f} exceeds {cfg.max_position_swap_flip_rate:.3f}.")
    if abs(verbosity_delta) > cfg.max_abs_verbosity_bias:
        warnings.append(f"Verbosity bias delta {verbosity_delta:+.3f} exceeds +/-{cfg.max_abs_verbosity_bias:.3f}.")
    if tie_inflation > cfg.max_tie_inflation_rate:
        warnings.append(f"Tie inflation rate {tie_inflation:+.3f} exceeds {cfg.max_tie_inflation_rate:.3f}.")

    return JudgeCalibrationReport(
        sample_count=n,
        raw_agreement=raw_acc,
        cohens_kappa=kappa,
        position_swap_pairs=swap_count,
        position_swap_flip_rate=flip_rate,
        first_position_bias_rate=first_pos_rate,
        judge_length_correlation=judge_len_corr,
        human_length_correlation=human_len_corr,
        verbosity_bias_delta=verbosity_delta,
        human_tie_rate=human_tie_rate,
        judge_tie_rate=judge_tie_rate,
        tie_inflation_rate=tie_inflation,
        confusion_matrix=matrix,
        calibrated=not warnings,
        warnings=tuple(warnings),
    )

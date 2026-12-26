# Eval Judge Calibration Scorer ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Eval Judge Calibration Scorer Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/eval-judge-calibration-scorer/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/eval-judge-calibration-scorer?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/eval-judge-calibration-scorer/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Eval Judge Calibration Scorer** is a production-ready developer tool and connector: Computes LLM judge Cohen's kappa, position-swap flips, length bias, and tie inflation..

---

## 🚀 Problem Statement

LLM-as-a-Judge evaluation pipelines often look accurate on raw accuracy while hiding severe position bias, verbosity preference toward longer outputs, or tie inflation that masks true model regressions against human gold labels.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Pairs["Pairwise Gold & Judge Votes"] --> Val["Vote & Swap Validator"]
    Val --> Kappa["Confusion & Cohen Kappa"]
    Val --> Swap["Position-Swap Flip Analyzer"]
    Val --> Verb["Pearson Length-Bias Engine"]
    Val --> Tie["Tie-Inflation Calculator"]
    Kappa --> Gate["Calibration Gate"]
    Swap --> Gate
    Verb --> Gate
    Tie --> Gate
    Gate --> Rep["JudgeCalibrationReport"]
```

---

## 📊 Performance Benchmarks

| Metric | Raw Accuracy Only | Unpaired Spot-Check | Eval Judge Calibration Scorer | Improvement |
|---|---|---|---|---|
| Position-Swap Sensitivity | Invisible (0% checked) | Manual diffing | Automated swap flip + bias index | **100% order audit** |
| Verbosity Bias Detection | Confounded with quality | Subjective hunch | Pearson delta-length correlation | **Quantified length bias** |
| Chance Agreement Adjustment | Overstates 3-class score | Ignored | Exact multi-class Cohen's kappa | **True signal fidelity** |

---

## 🛠️ Installation & Quickstart

```bash
pip install eval_judge_calibration_scorer
```

### Python API

```python
from eval_judge_calibration_scorer import PairwiseJudgment, score_judge_calibration

judgments = [
    PairwiseJudgment("s1", human_label="A", judge_forward="A", judge_swapped="B", len_a=120, len_b=140),
    PairwiseJudgment("s2", human_label="B", judge_forward="B", judge_swapped="A", len_a=180, len_b=110),
    PairwiseJudgment("s3", human_label="A", judge_forward="A", judge_swapped="A", len_a=220, len_b=90),
]

report = score_judge_calibration(judgments)
print(round(report.cohens_kappa, 3), round(report.position_swap_flip_rate, 3), report.calibrated)
```

### CLI Usage

```bash
eval-judge-calibration-scorer --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud

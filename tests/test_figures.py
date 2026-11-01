from collections import Counter
from pathlib import Path

import pytest

from arbomas.agents.bayesian import BayesianAgent
from arbomas.agents.neurosymbolic import Check
from arbomas.agents.rules import Conclusion
from arbomas.cases import generate_cases
from arbomas.experiment import BAYES_ONLY_SOURCES, Config, Outcome, summarize
from arbomas.figures import (
    accuracy_by_budget,
    confusion,
    plot_accuracy,
    plot_budget,
    plot_confusions,
    plot_rejections,
    plot_safety,
)
from arbomas.knowledge import ClinicalData, Disease

CASES = generate_cases()
DENGUE, ZIKA = CASES[0], CASES[25]


def _outcomes() -> list[Outcome]:
    return [
        Outcome(DENGUE.case_id, config, Disease.DENGUE, Conclusion.GROUP_A, (), 3, 1.0) for config in Config
    ] + [Outcome(ZIKA.case_id, config, Disease.DENGUE, None, (), 3, 1.0) for config in Config]


def test_confusion_counts_true_versus_predicted() -> None:
    matrix = confusion(_outcomes(), [DENGUE, ZIKA], Config.FULL)
    dengue, zika = list(Disease).index(Disease.DENGUE), list(Disease).index(Disease.ZIKA)
    assert matrix[dengue][dengue] == 1
    assert matrix[zika][dengue] == 1
    assert sum(map(sum, matrix)) == 2


def test_accuracy_by_budget_returns_one_rate_per_budget() -> None:
    cases = CASES[:3]
    initials = {case.case_id: ClinicalData({f: True for f in case.revealed}) for case in cases}
    rates = accuracy_by_budget(cases, initials, BayesianAgent(), (0, 2), BAYES_ONLY_SOURCES)
    assert len(rates) == 2
    assert all(0.0 <= rate <= 1.0 for rate in rates)


@pytest.mark.parametrize("name", ["1_acerto_diagnostico", "2_seguranca", "3_matrizes_confusao"])
def test_outcome_plots_write_png_and_svg(tmp_path: Path, name: str) -> None:
    outcomes = _outcomes()
    rows = summarize(outcomes, [DENGUE, ZIKA])
    plot_accuracy(rows, tmp_path)
    plot_safety(rows, tmp_path)
    plot_confusions(outcomes, [DENGUE, ZIKA], tmp_path)
    assert (tmp_path / f"{name}.png").exists()
    assert (tmp_path / f"{name}.svg").exists()


def test_budget_and_rejection_plots_write_files(tmp_path: Path) -> None:
    plot_budget((0, 3), [0.6, 0.8], [0.7, 0.9], tmp_path)
    plot_rejections(Counter({Check.UNSUPPORTED_HYPOTHESIS: 5, Check.INSUFFICIENT_CARE: 2}), tmp_path)
    assert (tmp_path / "4_acerto_por_perguntas.png").exists()
    assert (tmp_path / "5_rejeicoes_verificador.png").exists()

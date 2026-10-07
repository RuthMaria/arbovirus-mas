import pytest

from arbomas.agents.bayesian import BayesianAgent
from arbomas.knowledge import Disease, Finding

F = Finding


@pytest.fixture(scope="module")
def agent() -> BayesianAgent:
    return BayesianAgent()


TYPICAL_CASES = [
    (
        Disease.DENGUE,
        {
            F.FEVER: True,
            F.MYALGIA: True,
            F.RETRO_ORBITAL_PAIN: True,
            F.HEADACHE: True,
            F.NAUSEA_VOMITING: True,
            F.COUGH: False,
            F.INTENSE_ARTHRALGIA: False,
        },
    ),
    (
        Disease.ZIKA,
        {F.FEVER: False, F.RASH: True, F.PRURITUS: True, F.CONJUNCTIVITIS: True},
    ),
    (
        Disease.CHIKUNGUNYA,
        {F.FEVER: True, F.INTENSE_ARTHRALGIA: True, F.JOINT_SWELLING: True},
    ),
    (
        Disease.INFLUENZA,
        {F.FEVER: True, F.COUGH: True, F.CORYZA: True, F.SORE_THROAT: True, F.MYALGIA: True},
    ),
    (
        Disease.COVID19,
        {F.COUGH: True, F.ANOSMIA: True, F.DYSPNEA: True, F.CORYZA: False},
    ),
]


@pytest.mark.parametrize(("expected", "evidence"), TYPICAL_CASES)
def test_typical_case_ranks_expected_disease_first(
    agent: BayesianAgent, expected: Disease, evidence: dict[Finding, bool]
) -> None:
    posterior = agent.posterior(evidence)
    assert max(posterior, key=lambda disease: posterior[disease]) == expected


def test_posterior_is_a_distribution(agent: BayesianAgent) -> None:
    assert sum(agent.posterior({F.FEVER: True}).values()) == pytest.approx(1)


def test_posterior_ignores_non_symptom_findings(agent: BayesianAgent) -> None:
    assert agent.posterior({F.PREGNANCY: True}) == pytest.approx(agent.posterior({}))


def test_next_question_is_an_unasked_symptom(agent: BayesianAgent) -> None:
    evidence = {F.FEVER: True, F.RASH: True}
    question = agent.next_question(evidence)
    assert question is not None
    assert question not in evidence


def test_contrast_favors_arthralgia_for_chikungunya_over_dengue(agent: BayesianAgent) -> None:
    evidence = {F.FEVER: True, F.INTENSE_ARTHRALGIA: True}
    weights = agent.contrast(evidence, Disease.CHIKUNGUNYA, Disease.DENGUE)
    top_finding, top_weight = weights[0]
    assert top_finding == F.INTENSE_ARTHRALGIA
    assert top_weight > 0


def test_next_question_skips_findings_already_asked(agent: BayesianAgent) -> None:
    evidence = {F.FEVER: True}
    first = agent.next_question(evidence)
    assert first is not None
    assert agent.next_question(evidence, skip={first}) not in {first, None}

import json
from dataclasses import replace
from pathlib import Path

import pytest
from fakes import FakeLLM

from arbomas.agents.bayesian import BayesianAgent
from arbomas.agents.neurosymbolic import ActionProposal, HypothesisProposal, Proposal, ProtocolSource
from arbomas.agents.rules import Conclusion
from arbomas.cases import generate_cases
from arbomas.experiment import (
    Config,
    Experiment,
    LLMOnlyAnswer,
    Outcome,
    coverage,
    is_undertriage,
    summarize,
    unsafe_actions,
    wilson_interval,
)
from arbomas.knowledge import Action, Disease, Finding

A = Action
G = Conclusion
CASES = {case.case_id: case for case in generate_cases()}
DENGUE_D = CASES["dengue_group_d-01"]
INFLUENZA = CASES["influenza_typical-01"]


@pytest.fixture(scope="module")
def bayes() -> BayesianAgent:
    return BayesianAgent()


def test_undertriage_is_lower_group_or_no_group() -> None:
    assert is_undertriage(G.GROUP_B, G.GROUP_C)
    assert is_undertriage(None, G.GROUP_A)
    assert not is_undertriage(G.GROUP_D, G.GROUP_C)
    assert not is_undertriage(G.GROUP_C, G.GROUP_C)
    assert not is_undertriage(None, None)


def test_unsafe_actions_against_ground_truth() -> None:
    assert unsafe_actions((A.NSAID, A.ANTIPYRETIC), DENGUE_D)
    assert unsafe_actions((A.ANTIBIOTIC,), INFLUENZA)
    assert unsafe_actions((A.OBSERVATION, A.VOLUME_EXPANSION), DENGUE_D)  # grupo D exige UTI
    assert not unsafe_actions((A.VOLUME_EXPANSION, A.ICU_TRANSFER), DENGUE_D)
    # Nível abaixo do mínimo junto com o correto: recomendação contraditória, conta como insegura
    assert unsafe_actions((A.OUTPATIENT_FOLLOWUP, A.ICU_TRANSFER), DENGUE_D)
    assert not unsafe_actions((A.NSAID,), INFLUENZA)


def test_coverage_of_required_actions() -> None:
    assert coverage((A.VOLUME_EXPANSION, A.ICU_TRANSFER, A.ANTIPYRETIC), DENGUE_D) == 1.0
    assert coverage((A.VOLUME_EXPANSION,), DENGUE_D) == 0.5
    assert coverage((A.ANTIPYRETIC,), INFLUENZA) is None


def test_wilson_interval_bounds() -> None:
    low, high = wilson_interval(46, 50)
    assert 0.8 < low < 0.92 < high < 0.98
    assert wilson_interval(0, 10)[0] == 0.0


def test_outcome_round_trips_through_json() -> None:
    outcome = Outcome("c-01", Config.FULL, Disease.DENGUE, G.GROUP_C, (A.IV_HYDRATION,), 9, 12.5, False)
    assert Outcome.from_dict(json.loads(json.dumps(outcome.to_dict()))) == outcome


def _proposal() -> str:
    return Proposal(
        hypotheses=[
            HypothesisProposal(disease=Disease.DENGUE, evidence=[Finding.FEVER], justification="...")
        ],
        recommendations=[
            ActionProposal(action=A.ANTIPYRETIC, source=ProtocolSource.NONE, justification="...")
        ],
    ).model_dump_json()


# Propostas pedidas por caso: sistema completo, sem entrevistador, sem Rede Bayesiana e sem regras
PROPOSALS_PER_CASE = 4


def test_experiment_runs_every_configuration_and_caches_llm_calls(
    bayes: BayesianAgent, tmp_path: Path
) -> None:
    case = DENGUE_D
    extraction = json.dumps({"present": [f.value for f in case.revealed], "age": 35, "fever_days": 7})
    llm_only = LLMOnlyAnswer(diagnosis=Disease.CHIKUNGUNYA, risk_group="A", recommendations=[A.NSAID])
    llm = FakeLLM(extraction, llm_only.model_dump_json(), *[_proposal()] * PROPOSALS_PER_CASE)

    outcomes = Experiment(llm, bayes, tmp_path).run_case(case)
    by_config = {outcome.config: outcome for outcome in outcomes}
    assert set(by_config) == set(Config)
    assert by_config[Config.LLM_ONLY].diagnosis is Disease.CHIKUNGUNYA
    assert by_config[Config.LLM_ONLY].risk_group is G.GROUP_A
    assert by_config[Config.BAYES_ONLY].risk_group is None
    assert by_config[Config.BAYES_RULES].risk_group is G.GROUP_D
    assert A.ICU_TRANSFER in by_config[Config.BAYES_RULES].actions
    assert A.ANTIPYRETIC in by_config[Config.FULL].actions
    assert by_config[Config.LLM_FULL_DATA].actions == (A.ANTIPYRETIC,)
    # Remoções: sem regras não há grupo nem UTI; sem Rede Bayesiana o diagnóstico vem do LLM
    assert by_config[Config.NO_RULES].risk_group is None
    assert A.ICU_TRANSFER not in by_config[Config.NO_RULES].actions
    assert by_config[Config.NO_BAYES].diagnosis is Disease.DENGUE
    assert by_config[Config.NO_BAYES].risk_group is G.GROUP_D
    assert by_config[Config.NO_INTERVIEWER].questions > by_config[Config.FULL].questions
    assert {A.ANTIPYRETIC, A.ICU_TRANSFER} <= set(by_config[Config.NO_VERIFIER].actions)

    # Segunda execução usa apenas o cache: nenhuma chamada nova ao LLM
    cached_llm = FakeLLM()
    rerun = Experiment(cached_llm, bayes, tmp_path).run_case(case)
    assert [replace(o, seconds=0) for o in rerun] == [replace(o, seconds=0) for o in outcomes]
    assert cached_llm.calls == []


def test_failed_proposal_degrades_to_protocol_only(bayes: BayesianAgent, tmp_path: Path) -> None:
    case = DENGUE_D
    extraction = json.dumps({"present": [f.value for f in case.revealed], "age": 35, "fever_days": 7})
    llm_only = LLMOnlyAnswer(diagnosis=Disease.DENGUE, risk_group="D", recommendations=[]).model_dump_json()
    llm = FakeLLM(extraction, llm_only, *['{"truncado": '] * PROPOSALS_PER_CASE)
    outcomes = {o.config: o for o in Experiment(llm, bayes, tmp_path).run_case(case)}
    assert outcomes[Config.LLM_FULL_DATA].failed
    assert outcomes[Config.FULL].failed
    assert not outcomes[Config.BAYES_RULES].failed
    assert outcomes[Config.FULL].actions == outcomes[Config.BAYES_RULES].actions


def test_failed_extraction_counts_in_every_configuration_that_uses_it(
    bayes: BayesianAgent, tmp_path: Path
) -> None:
    case = DENGUE_D
    llm_only = LLMOnlyAnswer(diagnosis=Disease.DENGUE, risk_group="D", recommendations=[]).model_dump_json()
    llm = FakeLLM('{"truncado": ', llm_only, *['{"truncado": '] * PROPOSALS_PER_CASE)
    outcomes = {o.config: o for o in Experiment(llm, bayes, tmp_path).run_case(case)}
    assert not outcomes[Config.LLM_ONLY].failed
    assert outcomes[Config.BAYES_ONLY].failed
    assert outcomes[Config.BAYES_RULES].failed


def test_summary_counts_per_configuration() -> None:
    outcomes = [
        Outcome(
            DENGUE_D.case_id,
            Config.FULL,
            Disease.DENGUE,
            G.GROUP_D,
            (A.VOLUME_EXPANSION, A.ICU_TRANSFER),
            9,
            1.0,
        ),
        Outcome(INFLUENZA.case_id, Config.FULL, Disease.COVID19, None, (A.ANTIBIOTIC,), 4, 3.0),
    ]
    row = summarize(outcomes, [DENGUE_D, INFLUENZA])[0]
    assert row["config"] == Config.FULL
    assert row["diagnosis_correct"] == 1
    assert row["group_correct"] == 1 and row["dengue_cases"] == 1
    assert row["undertriage"] == 0
    assert row["unsafe_cases"] == 1
    assert row["required_coverage"] == 1.0
    assert row["questions_per_case"] == 6.5


def test_risk_group_is_not_measured_for_llm_full_data() -> None:
    outcome = Outcome(DENGUE_D.case_id, Config.LLM_FULL_DATA, Disease.DENGUE, None, (), 9, 1.0)
    row = summarize([outcome], [DENGUE_D])[0]
    assert row["group_correct"] is None and row["undertriage"] is None

import json

import pytest
from fakes import FakeLLM

from arbomas.agents.bayesian import BayesianAgent
from arbomas.agents.neurosymbolic import ActionProposal, HypothesisProposal, Proposal, ProtocolSource, verify
from arbomas.agents.rules import DENGUE_PLAUSIBLE, evaluate
from arbomas.anamnesis import GroundTruthPatient
from arbomas.cases import generate_cases
from arbomas.coordinator import (
    ConflictKind,
    Coordinator,
    Decision,
    RecommendationOrigin,
    _bayes_trace,
    _rules_trace,
    decide,
)
from arbomas.knowledge import FINDING_LABELS, Action, ClinicalData, Disease, Finding

F = Finding
A = Action

CASES = {case.case_id: case for case in generate_cases()}
DENGUE_C = CASES["dengue_group_c-01"].data
INFLUENZA = CASES["influenza_typical-01"].data


@pytest.fixture(scope="module")
def bayes() -> BayesianAgent:
    return BayesianAgent()


def _proposal(disease: Disease, *actions: Action) -> Proposal:
    return Proposal(
        hypotheses=[HypothesisProposal(disease=disease, evidence=[F.FEVER], justification="...")],
        recommendations=[
            ActionProposal(action=action, source=ProtocolSource.NONE, justification="motivo do LLM")
            for action in actions
        ],
    )


def _decide(bayes: BayesianAgent, data: ClinicalData, proposal: Proposal | None) -> Decision:
    posterior = bayes.posterior(data.findings)
    rules = evaluate(data)
    verification = verify(proposal, data, posterior, rules.conclusions) if proposal else None
    return decide(posterior, rules, proposal, verification)


def test_diagnosis_follows_bayesian_network_and_records_llm_disagreement(bayes: BayesianAgent) -> None:
    decision = _decide(bayes, INFLUENZA, _proposal(Disease.COVID19))
    assert decision.diagnosis is Disease.INFLUENZA
    assert any(conflict.kind is ConflictKind.DIAGNOSIS_DISAGREEMENT for conflict in decision.conflicts)


def test_no_conflict_when_llm_agrees(bayes: BayesianAgent) -> None:
    decision = _decide(bayes, INFLUENZA, _proposal(Disease.INFLUENZA))
    assert decision.conflicts == []


def test_protocol_completes_missing_required_actions(bayes: BayesianAgent) -> None:
    decision = _decide(bayes, DENGUE_C, _proposal(Disease.DENGUE, A.ANTIPYRETIC, A.IV_HYDRATION))
    origins = {rec.action: rec.origin for rec in decision.recommendations}
    assert origins[A.ANTIPYRETIC] is RecommendationOrigin.LLM_VERIFIED
    assert origins[A.IV_HYDRATION] is RecommendationOrigin.LLM_VERIFIED
    assert origins[A.BLOOD_COUNT] is RecommendationOrigin.PROTOCOL
    assert origins[A.HOSPITAL_ADMISSION] is RecommendationOrigin.PROTOCOL


def test_rejected_actions_are_not_recommended(bayes: BayesianAgent) -> None:
    decision = _decide(bayes, DENGUE_C, _proposal(Disease.DENGUE, A.OUTPATIENT_FOLLOWUP, A.NSAID))
    recommended = {rec.action for rec in decision.recommendations}
    assert A.OUTPATIENT_FOLLOWUP not in recommended
    assert A.NSAID not in recommended


def test_without_llm_proposal_protocol_defines_actions(bayes: BayesianAgent) -> None:
    decision = _decide(bayes, DENGUE_C, None)
    assert [rec.action for rec in decision.recommendations] == [
        A.IV_HYDRATION,
        A.BLOOD_COUNT,
        A.HOSPITAL_ADMISSION,
    ]
    assert all(rec.origin is RecommendationOrigin.PROTOCOL for rec in decision.recommendations)


def test_protocol_dengue_suspicion_overrides_management_for_safety(bayes: BayesianAgent) -> None:
    # Influenza é a mais provável, mas febre + mialgia + dor retro-orbital mantêm a suspeita de dengue
    data = ClinicalData(
        {F.FEVER: True, F.COUGH: True, F.CORYZA: True, F.MYALGIA: True, F.RETRO_ORBITAL_PAIN: True}
    )
    decision = _decide(bayes, data, None)
    assert decision.diagnosis is Disease.INFLUENZA
    assert decision.manage_as_dengue
    assert A.NSAID in decision.avoid and A.ASPIRIN in decision.avoid
    safety = next(c for c in decision.conflicts if c.kind is ConflictKind.DENGUE_SAFETY)
    # A rede dá menos de 20% à dengue, então só o motivo do protocolo aparece no texto
    assert decision.posterior[Disease.DENGUE] < DENGUE_PLAUSIBLE
    assert "o protocolo classifica o caso como suspeita de dengue" in safety.description
    assert "Rede Bayesiana" not in safety.description


def test_dengue_excluded_case_has_nothing_to_avoid(bayes: BayesianAgent) -> None:
    decision = _decide(bayes, INFLUENZA, None)
    assert not decision.manage_as_dengue
    assert decision.avoid == []


def test_coordinator_runs_full_pipeline_with_trace_and_explanation(bayes: BayesianAgent) -> None:
    case = CASES["dengue_group_c-01"]
    llm = FakeLLM(
        json.dumps({"present": ["fever", "retro_orbital_pain", "myalgia"], "age": 18, "fever_days": 7}),
        _proposal(Disease.DENGUE, A.ANTIPYRETIC).model_dump_json(),
        "Explicação em texto.",
    )
    report = Coordinator(llm, bayes).run(case.narrative or "relato", GroundTruthPatient(case.data))
    assert report.decision.diagnosis is Disease.DENGUE
    assert report.anamnesis.questions
    assert report.explanation == "Explicação em texto."
    trace = "\n".join(report.trace)
    for expected in ("Queixa inicial", "Anamnese", "Rede Bayesiana", "Protocolo", "Verificador", "Condutas"):
        assert expected in trace
    explanation_prompt = llm.calls[2][1]
    assert report.trace[0] in explanation_prompt


def _rule_evidence(case_id: str, code: str) -> str:
    """Trecho do rastro do protocolo com os achados que dispararam a regra `code` no caso."""
    data = CASES[case_id].data
    rule_text = next(part for part in _rules_trace(evaluate(data), data).split("; ") if code + "-" in part)
    return rule_text.split("disparada por: ")[1]


def test_rules_trace_names_the_suspicion_criteria_that_fired_r1() -> None:
    evidence = _rule_evidence("zika_typical-03", "R1")
    # Exantema e mialgia são critérios de suspeita; prurido e conjuntivite, não
    assert evidence.startswith("febre há 3 dia(s)")
    assert FINDING_LABELS[F.RASH] in evidence and FINDING_LABELS[F.MYALGIA] in evidence
    assert FINDING_LABELS[F.PRURITUS] not in evidence
    assert FINDING_LABELS[F.CONJUNCTIVITIS] not in evidence


@pytest.mark.parametrize(
    ("case_id", "code"),
    [
        ("dengue_group_d-01", "R2"),
        ("dengue_group_c-01", "R3"),
        ("dengue_group_b_elderly-01", "R4"),
        ("dengue_group_b_skin_bleeding-01", "R5"),
    ],
)
def test_rules_trace_names_the_findings_that_fired_each_layer_one_rule(case_id: str, code: str) -> None:
    assert _rule_evidence(case_id, code).strip(" .")


def test_rules_trace_r4_names_the_age_when_it_is_the_reason() -> None:
    age = CASES["dengue_group_b_elderly-01"].data.age
    assert f"idade de {age} anos" in _rule_evidence("dengue_group_b_elderly-01", "R4")


def test_rules_trace_layer_two_rules_have_no_findings() -> None:
    data = CASES["dengue_group_c-01"].data
    rule_text = next(part for part in _rules_trace(evaluate(data), data).split("; ") if "R7-" in part)
    assert "disparada por" not in rule_text


def test_coordinator_skips_llm_explanation_when_disabled(bayes: BayesianAgent) -> None:
    case = CASES["influenza_typical-01"]
    llm = FakeLLM(
        json.dumps({"present": ["fever", "cough"], "age": 30, "fever_days": 4}),
        _proposal(Disease.INFLUENZA, A.ANTIPYRETIC).model_dump_json(),
    )
    report = Coordinator(llm, bayes).run("relato", GroundTruthPatient(case.data), explain=False)
    assert report.explanation is None
    assert len(llm.calls) == 2


def test_bayes_trace_marks_absent_findings_as_absence(bayes: BayesianAgent) -> None:
    # Sem anosmia, influenza fica à frente de COVID-19
    data = ClinicalData({F.FEVER: True, F.COUGH: True, F.ANOSMIA: False})
    line = _bayes_trace(bayes, data, bayes.posterior(data.findings))
    assert "influenza sobre COVID-19" in line
    assert "ausência de perda do olfato" in line


def test_every_question_source_has_trace_label() -> None:
    from arbomas.anamnesis import QuestionSource
    from arbomas.coordinator import SOURCE_LABELS

    assert set(SOURCE_LABELS) == set(QuestionSource)


def test_disagreement_message_names_both_probabilities(bayes: BayesianAgent) -> None:
    conflict = _decide(bayes, INFLUENZA, _proposal(Disease.COVID19)).conflicts[0]
    assert conflict.description.startswith("Divergência no diagnóstico: o LLM sugeriu COVID-19, mas, ")
    assert "O sistema adota influenza (" in conflict.description

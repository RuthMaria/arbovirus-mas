import pytest

from arbomas.agents.bayesian import BayesianAgent
from arbomas.agents.rules import evaluate
from arbomas.anamnesis import (
    MAX_CONFIRMATIONS,
    GroundTruthPatient,
    Question,
    QuestionSource,
    StopReason,
    next_step,
    record_answer,
    run_anamnesis,
)
from arbomas.cases import generate_cases
from arbomas.knowledge import (
    SEVERITY_SIGNS,
    SKIN_BLEEDING_SIGNS,
    SPECIAL_CONDITIONS,
    WARNING_SIGNS,
    ClinicalData,
    Finding,
)

F = Finding

DENGUE_COMPLAINT = ClinicalData({F.FEVER: True, F.MYALGIA: True, F.HEADACHE: True}, fever_days=3, age=30)


class AlwaysNo:
    def answer(self, finding: Finding) -> bool | None:
        return False


class NeverKnows:
    def answer(self, finding: Finding) -> bool | None:
        return None


@pytest.fixture(scope="module")
def bayes() -> BayesianAgent:
    return BayesianAgent()


def test_ground_truth_patient_answers_from_gold() -> None:
    patient = GroundTruthPatient(ClinicalData({F.COUGH: True, F.RASH: False}))
    assert patient.answer(F.COUGH) is True
    assert patient.answer(F.RASH) is False
    assert patient.answer(F.ANOSMIA) is None


def test_suspected_dengue_asks_every_risk_finding_first(bayes: BayesianAgent) -> None:
    result = run_anamnesis(DENGUE_COMPLAINT, AlwaysNo(), bayes)
    safety = SEVERITY_SIGNS + WARNING_SIGNS + SKIN_BLEEDING_SIGNS + SPECIAL_CONDITIONS
    protocol_questions = [q.finding for q in result.questions if q.source is QuestionSource.PROTOCOL]
    assert protocol_questions == list(safety)
    assert result.questions[0].source is QuestionSource.PROTOCOL
    assert all(result.data.findings[sign] is False for sign in safety)


def test_answers_are_written_to_clinical_data(bayes: BayesianAgent) -> None:
    result = run_anamnesis(DENGUE_COMPLAINT, AlwaysNo(), bayes)
    assert all(result.data.findings[q.finding] is q.answer for q in result.questions)
    assert result.data.age == DENGUE_COMPLAINT.age
    assert result.data.fever_days == DENGUE_COMPLAINT.fever_days


def test_stops_without_questions_when_already_confident(bayes: BayesianAgent) -> None:
    result = run_anamnesis(ClinicalData({F.COUGH: True}), AlwaysNo(), bayes, stop_confidence=0.1)
    assert result.questions == []
    assert result.stop_reason is StopReason.CONFIDENT


def test_diagnostic_questions_respect_budget(bayes: BayesianAgent) -> None:
    result = run_anamnesis(ClinicalData({F.COUGH: True}), AlwaysNo(), bayes, max_diagnostic_questions=2)
    assert sum(q.source is QuestionSource.BAYES for q in result.questions) <= 2


def test_unknown_answers_are_not_asked_again(bayes: BayesianAgent) -> None:
    result = run_anamnesis(
        DENGUE_COMPLAINT, NeverKnows(), bayes, max_diagnostic_questions=50, stop_confidence=1.0
    )
    asked = [q.finding for q in result.questions]
    assert len(asked) == len(set(asked))
    assert result.stop_reason is StopReason.NO_INFORMATIVE_QUESTION


def test_anamnesis_from_initial_complaint_recovers_dengue_risk_group(bayes: BayesianAgent) -> None:
    for case in generate_cases():
        if case.expected_group is None:
            continue
        complaint = ClinicalData(
            {finding: True for finding in case.revealed}, fever_days=case.data.fever_days, age=case.data.age
        )
        result = run_anamnesis(complaint, GroundTruthPatient(case.data), bayes)
        assert case.expected_group in evaluate(result.data).conclusions, case.case_id


def test_plausible_dengue_checks_missing_suspicion_criteria(bayes: BayesianAgent) -> None:
    # Cefaleia e dor retro-orbital contam como um único critério: ainda não há suspeita
    complaint = ClinicalData({F.FEVER: True, F.HEADACHE: True, F.RETRO_ORBITAL_PAIN: True}, fever_days=3)
    result = run_anamnesis(complaint, AlwaysNo(), bayes)
    assert result.questions[0].source is QuestionSource.DENGUE_SUSPICION
    assert result.questions[0].finding is F.NAUSEA_VOMITING


def test_record_answer_keeps_unknown_answers_out_of_clinical_data() -> None:
    data, asked = record_answer(DENGUE_COMPLAINT, [], Question(F.RASH, QuestionSource.BAYES, None))
    assert F.RASH not in data.findings
    assert asked == [Question(F.RASH, QuestionSource.BAYES, None)]
    data, asked = record_answer(data, asked, Question(F.COUGH, QuestionSource.BAYES, False))
    assert data.findings[F.COUGH] is False
    assert len(asked) == 2


def test_next_step_matches_first_question_of_full_run(bayes: BayesianAgent) -> None:
    step = next_step(DENGUE_COMPLAINT, [], bayes)
    first = run_anamnesis(DENGUE_COMPLAINT, AlwaysNo(), bayes).questions[0]
    assert step == (first.finding, first.source)


class DeniesSwelling:
    def answer(self, finding: Finding) -> bool | None:
        return finding is not F.JOINT_SWELLING


# Extração com erro típico do LLM: "juntas doendo" lido como inchaço articular
MISREAD_COMPLAINT = ClinicalData(
    {F.FEVER: True, F.JOINT_SWELLING: True, F.HEADACHE: True, F.NAUSEA_VOMITING: True}, fever_days=7, age=35
)


def test_heavy_extracted_finding_is_confirmed_and_corrected(bayes: BayesianAgent) -> None:
    result = run_anamnesis(MISREAD_COMPLAINT, DeniesSwelling(), bayes)
    confirmations = [q for q in result.questions if q.source is QuestionSource.CONFIRMATION]
    assert Question(F.JOINT_SWELLING, QuestionSource.CONFIRMATION, False) in confirmations
    assert result.data.findings[F.JOINT_SWELLING] is False


def test_confirmations_are_capped(bayes: BayesianAgent) -> None:
    result = run_anamnesis(MISREAD_COMPLAINT, AlwaysNo(), bayes)
    confirmations = [q for q in result.questions if q.source is QuestionSource.CONFIRMATION]
    assert 0 < len(confirmations) <= MAX_CONFIRMATIONS


def test_unsure_confirmation_makes_finding_unknown_again() -> None:
    data, _ = record_answer(
        MISREAD_COMPLAINT, [], Question(F.JOINT_SWELLING, QuestionSource.CONFIRMATION, None)
    )
    assert F.JOINT_SWELLING not in data.findings


def test_bayes_only_policy_asks_no_protocol_questions(bayes: BayesianAgent) -> None:
    result = run_anamnesis(DENGUE_COMPLAINT, AlwaysNo(), bayes, sources={QuestionSource.BAYES})
    assert result.questions
    assert all(q.source is QuestionSource.BAYES for q in result.questions)


def test_without_bayes_asks_protocol_and_suspicion_then_stops(bayes: BayesianAgent) -> None:
    sources = {QuestionSource.PROTOCOL, QuestionSource.DENGUE_SUSPICION}
    # Só febre: sem a rede para dizer se a dengue é plausível, os critérios de suspeita são checados
    result = run_anamnesis(ClinicalData({F.FEVER: True}), AlwaysNo(), bayes, sources=sources)
    assert result.questions
    assert {q.source for q in result.questions} <= sources
    assert result.stop_reason is StopReason.NO_INFORMATIVE_QUESTION

import json

import pytest
from fakes import FakeLLM

from arbomas.agents.interviewer import AnswerInterpretation, ExtractedFacts, InterviewerAgent
from arbomas.knowledge import FINDING_LABELS, SYMPTOMS, ClinicalData, Finding

F = Finding


def _response(present: list[str], age: int | None, fever_days: int | None) -> str:
    return json.dumps({"present": present, "age": age, "fever_days": fever_days})


def test_extract_maps_llm_facts_to_clinical_data() -> None:
    llm = FakeLLM(_response(["fever", "intense_arthralgia"], 34, 3))
    data = InterviewerAgent(llm).extract("Tenho 34 anos, febre há 3 dias e muita dor nas juntas.")
    assert data == ClinicalData({F.FEVER: True, F.INTENSE_ARTHRALGIA: True}, fever_days=3, age=34)


def test_extract_sends_text_with_restricted_schema() -> None:
    llm = FakeLLM(_response([], None, None))
    InterviewerAgent(llm).extract("Estou com manchas no corpo.")
    system, prompt, schema = llm.calls[0]
    assert schema is ExtractedFacts
    assert "Estou com manchas no corpo." in prompt
    assert "intense_arthralgia" in system
    assert "hepatomegaly" not in system


def test_schema_only_accepts_symptom_codes() -> None:
    items = ExtractedFacts.model_json_schema()["properties"]["present"]["items"]
    assert items["enum"] == [symptom.value for symptom in SYMPTOMS]


def test_non_symptom_findings_are_ignored() -> None:
    llm = FakeLLM(_response(["fever", "hepatomegaly"], None, None))
    data = InterviewerAgent(llm).extract("Estou com febre.")
    assert data.findings == {F.FEVER: True}


def test_missing_age_and_fever_days_stay_unknown() -> None:
    llm = FakeLLM(_response(["rash"], None, None))
    data = InterviewerAgent(llm).extract("Apareceram manchas.")
    assert data.age is None
    assert data.fever_days is None


def test_formulate_question_uses_finding_label() -> None:
    llm = FakeLLM("  Você sente dor atrás dos olhos?\n")
    question = InterviewerAgent(llm).formulate_question(F.RETRO_ORBITAL_PAIN)
    assert question == "Você sente dor atrás dos olhos?"
    assert FINDING_LABELS[F.RETRO_ORBITAL_PAIN] in llm.calls[0][1]


@pytest.mark.parametrize(("answer", "expected"), [("yes", True), ("no", False), ("unknown", None)])
def test_interpret_answer_maps_llm_label(answer: str, expected: bool | None) -> None:
    llm = FakeLLM(json.dumps({"answer": answer}))
    result = InterviewerAgent(llm).interpret_answer(
        F.COUGH, "Você tem tosse?", "Acho que não, só um pigarro."
    )
    assert result is expected
    system, prompt, schema = llm.calls[0]
    assert schema is AnswerInterpretation
    assert "Você tem tosse?" in prompt and "só um pigarro" in prompt

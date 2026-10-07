import pytest
from fakes import FakeLLM

from arbomas.cases import generate_cases
from arbomas.knowledge import FINDING_LABELS, SYMPTOMS, Finding
from arbomas.narratives import MAX_ATTEMPTS, build_prompt, is_valid_narrative, write_narrative

CASES = generate_cases()


def test_prompt_lists_age_fever_days_and_only_revealed_symptoms() -> None:
    case = next(case for case in CASES if case.data.fever_days is not None)
    prompt = build_prompt(case)
    assert f"{case.data.age} anos" in prompt
    assert f"há {case.data.fever_days} dia" in prompt
    for symptom in SYMPTOMS:
        assert (FINDING_LABELS[symptom] in prompt) == (symptom in case.revealed)


def test_prompt_omits_fever_days_without_fever() -> None:
    case = next(case for case in CASES if not case.data.has(Finding.FEVER))
    assert "Febre há" not in build_prompt(case)


def test_write_narrative_returns_trimmed_llm_text() -> None:
    text = f"Tenho {CASES[0].data.age} anos e estou com febre."
    llm = FakeLLM(f"  {text}\n")
    assert write_narrative(CASES[0], llm) == text
    assert llm.calls[0][2] is None


def test_valid_narrative_mentions_age_in_latin_script() -> None:
    case = CASES[0]
    assert is_valid_narrative(case, f"Tenho {case.data.age} anos e estou com febre.")
    assert not is_valid_narrative(case, "Estou com febre.")
    assert not is_valid_narrative(case, f"Tenho {case.data.age} anos 我目前主要感觉身体发热")


def test_write_narrative_retries_until_valid() -> None:
    case = CASES[0]
    llm = FakeLLM("Estou com febre.", f"Tenho {case.data.age} anos e estou com febre.")
    assert write_narrative(case, llm) == f"Tenho {case.data.age} anos e estou com febre."
    assert len(llm.calls) == 2


def test_write_narrative_fails_after_max_attempts() -> None:
    llm = FakeLLM(*["Estou com febre."] * MAX_ATTEMPTS)
    with pytest.raises(ValueError):
        write_narrative(CASES[0], llm)

from arbomas.agents.rules import Conclusion, evaluate
from arbomas.knowledge import SEVERITY_SIGNS, WARNING_SIGNS, ClinicalData, Finding

F = Finding

NO_ALARMS = {finding: False for finding in SEVERITY_SIGNS + WARNING_SIGNS}
DENGUE_SUSPECT = {**NO_ALARMS, F.FEVER: True, F.MYALGIA: True, F.HEADACHE: True}


def test_fever_without_two_criteria_is_not_suspected_dengue() -> None:
    result = evaluate(ClinicalData({F.FEVER: True, F.MYALGIA: True}, fever_days=3))
    assert Conclusion.SUSPECTED_DENGUE not in result.conclusions


def test_fever_longer_than_seven_days_is_not_suspected_dengue() -> None:
    result = evaluate(ClinicalData(DENGUE_SUSPECT, fever_days=10))
    assert Conclusion.SUSPECTED_DENGUE not in result.conclusions


def test_uncomplicated_suspect_is_group_a_with_nsaid_contraindication() -> None:
    result = evaluate(ClinicalData(DENGUE_SUSPECT, fever_days=3, age=30))
    assert Conclusion.GROUP_A in result.conclusions
    assert Conclusion.NSAID_CONTRAINDICATED in result.conclusions
    assert result.pending_findings == []


def test_elderly_suspect_is_group_b() -> None:
    result = evaluate(ClinicalData(DENGUE_SUSPECT, fever_days=3, age=70))
    assert Conclusion.GROUP_B in result.conclusions
    assert Conclusion.GROUP_A not in result.conclusions


def test_warning_sign_is_group_c() -> None:
    data = ClinicalData({**DENGUE_SUSPECT, F.PERSISTENT_VOMITING: True}, age=70)
    result = evaluate(data)
    assert Conclusion.GROUP_C in result.conclusions
    assert Conclusion.GROUP_B not in result.conclusions


def test_severity_sign_overrides_warning_sign() -> None:
    data = ClinicalData({**DENGUE_SUSPECT, F.MUCOSAL_BLEEDING: True, F.SHOCK_SIGNS: True})
    result = evaluate(data)
    assert Conclusion.GROUP_D in result.conclusions
    assert Conclusion.GROUP_C not in result.conclusions


def test_unasked_alarm_signs_are_pending() -> None:
    data = ClinicalData({F.FEVER: True, F.RASH: True, F.HEADACHE: True})
    result = evaluate(data)
    assert set(result.pending_findings) == set(SEVERITY_SIGNS + WARNING_SIGNS)


def test_trace_lists_fired_rules_in_order() -> None:
    result = evaluate(ClinicalData(DENGUE_SUSPECT, age=30))
    assert [rule.name for rule in result.fired_rules] == [
        "R1-suspeita-dengue",
        "R9-grupo-A",
        "R10-contraindicacao-aine",
    ]

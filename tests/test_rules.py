from arbomas.agents.rules import (
    REQUIRED_ACTIONS,
    Conclusion,
    evaluate,
    missing_suspicion_findings,
    risk_group,
)
from arbomas.knowledge import (
    CARE_LEVELS,
    SEVERITY_SIGNS,
    SKIN_BLEEDING_SIGNS,
    SPECIAL_CONDITIONS,
    WARNING_SIGNS,
    ClinicalData,
    Finding,
)

F = Finding

RISK_FINDINGS = SEVERITY_SIGNS + WARNING_SIGNS + SKIN_BLEEDING_SIGNS + SPECIAL_CONDITIONS
NOTHING_PENDING = {finding: False for finding in RISK_FINDINGS}
DENGUE_SUSPECT = {**NOTHING_PENDING, F.FEVER: True, F.MYALGIA: True, F.HEADACHE: True}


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


def test_unasked_risk_findings_are_pending() -> None:
    data = ClinicalData({F.FEVER: True, F.RASH: True, F.HEADACHE: True})
    result = evaluate(data)
    assert result.pending_findings == list(RISK_FINDINGS)


def test_group_c_only_keeps_severity_signs_pending() -> None:
    data = ClinicalData({F.FEVER: True, F.RASH: True, F.HEADACHE: True, F.LETHARGY: True})
    result = evaluate(data)
    assert Conclusion.GROUP_C in result.conclusions
    assert result.pending_findings == list(SEVERITY_SIGNS)


def test_group_b_only_keeps_severity_and_warning_signs_pending() -> None:
    data = ClinicalData({F.FEVER: True, F.RASH: True, F.HEADACHE: True}, age=70)
    result = evaluate(data)
    assert Conclusion.GROUP_B in result.conclusions
    assert result.pending_findings == list(SEVERITY_SIGNS + WARNING_SIGNS)


def test_group_d_has_nothing_pending() -> None:
    data = ClinicalData({F.FEVER: True, F.RASH: True, F.HEADACHE: True, F.SHOCK_SIGNS: True})
    assert evaluate(data).pending_findings == []


def test_no_dengue_suspicion_has_nothing_pending() -> None:
    assert evaluate(ClinicalData({F.COUGH: True, F.CORYZA: True})).pending_findings == []


def test_trace_lists_fired_rules_in_order() -> None:
    result = evaluate(ClinicalData(DENGUE_SUSPECT, age=30))
    assert [rule.name for rule in result.fired_rules] == [
        "R1-suspeita-dengue",
        "R9-grupo-A",
        "R10-contraindicacao-aine",
    ]


def test_missing_suspicion_findings_skip_satisfied_criteria() -> None:
    data = ClinicalData({F.FEVER: True, F.HEADACHE: True, F.RASH: False})
    assert missing_suspicion_findings(data) == [
        F.NAUSEA_VOMITING,
        F.MYALGIA,
        F.INTENSE_ARTHRALGIA,
        F.PETECHIAE,
        F.POSITIVE_TOURNIQUET_TEST,
        F.LEUKOPENIA,
    ]


def test_missing_suspicion_findings_ask_fever_first_when_unknown() -> None:
    assert missing_suspicion_findings(ClinicalData({F.RASH: True}))[0] is F.FEVER


def test_no_suspicion_findings_without_fever_or_outside_window() -> None:
    assert missing_suspicion_findings(ClinicalData({F.FEVER: False})) == []
    assert missing_suspicion_findings(ClinicalData({F.FEVER: True}, fever_days=10)) == []


def test_risk_group_is_the_single_group_concluded() -> None:
    assert (
        risk_group(evaluate(ClinicalData(DENGUE_SUSPECT, fever_days=3, age=70)).conclusions)
        is Conclusion.GROUP_B
    )
    assert risk_group(evaluate(ClinicalData({F.COUGH: True})).conclusions) is None


def test_every_group_requires_one_care_level() -> None:
    for group, actions in REQUIRED_ACTIONS.items():
        assert sum(action in CARE_LEVELS for action in actions) == 1, group
        assert actions[-1] in CARE_LEVELS, group

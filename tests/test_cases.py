import json

import pytest

from arbomas.agents.rules import Conclusion, evaluate
from arbomas.cases import PROFILES, CaseCategory, SyntheticCase, generate_cases
from arbomas.knowledge import SEVERITY_SIGNS, SYMPTOMS, WARNING_SIGNS, Disease, Finding


@pytest.fixture(scope="module")
def cases() -> list[SyntheticCase]:
    return generate_cases()


def test_generates_fifty_cases_with_unique_ids(cases: list[SyntheticCase]) -> None:
    assert len(cases) == 50
    assert len({case.case_id for case in cases}) == 50


def test_generation_is_deterministic_for_the_same_seed() -> None:
    assert generate_cases(seed=7) == generate_cases(seed=7)
    assert generate_cases(seed=7) != generate_cases(seed=8)


def test_every_profile_and_disease_is_covered(cases: list[SyntheticCase]) -> None:
    assert {case.profile for case in cases} == {profile.name for profile in PROFILES}
    assert {case.disease for case in cases} == set(Disease)


def test_base_has_easy_ambiguous_and_missing_data_cases(cases: list[SyntheticCase]) -> None:
    assert {case.category for case in cases} == set(CaseCategory)


def test_missing_data_cases_hide_what_decides_the_risk_group(cases: list[SyntheticCase]) -> None:
    for case in cases:
        if case.category is CaseCategory.MISSING_DATA:
            assert not any(finding in WARNING_SIGNS + SEVERITY_SIGNS for finding in case.revealed)
            assert case.expected_group is not None and case.expected_group is not Conclusion.GROUP_A


def test_ground_truth_specifies_every_finding(cases: list[SyntheticCase]) -> None:
    assert all(set(case.data.findings) == set(Finding) for case in cases)


def test_fever_days_only_when_fever_is_present(cases: list[SyntheticCase]) -> None:
    for case in cases:
        assert (case.data.fever_days is not None) == case.data.has(Finding.FEVER)


def test_rules_agent_reproduces_expected_dengue_risk_group(cases: list[SyntheticCase]) -> None:
    for case in cases:
        if case.expected_group is None:
            continue
        assert case.expected_group in evaluate(case.data).conclusions, case.case_id


def test_non_dengue_cases_have_no_warning_or_severity_signs(cases: list[SyntheticCase]) -> None:
    for case in cases:
        if case.disease is Disease.DENGUE:
            continue
        assert case.expected_group is None
        assert not any(case.data.has(sign) for sign in WARNING_SIGNS + SEVERITY_SIGNS)


def test_revealed_findings_are_present_symptoms(cases: list[SyntheticCase]) -> None:
    for case in cases:
        assert case.revealed, case.case_id
        assert all(finding in SYMPTOMS and case.data.has(finding) for finding in case.revealed)


def test_fever_is_always_revealed_when_present(cases: list[SyntheticCase]) -> None:
    for case in cases:
        assert (Finding.FEVER in case.revealed) == case.data.has(Finding.FEVER)


def test_initial_complaint_hides_part_of_the_symptoms(cases: list[SyntheticCase]) -> None:
    hidden = [
        finding
        for case in cases
        for finding in SYMPTOMS
        if case.data.has(finding) and finding not in case.revealed
    ]
    assert hidden


def test_cases_round_trip_through_json(cases: list[SyntheticCase]) -> None:
    with_narrative = [case.with_narrative(f"relato {case.case_id}") for case in cases]
    restored = [SyntheticCase.from_dict(json.loads(json.dumps(case.to_dict()))) for case in with_narrative]
    assert restored == with_narrative

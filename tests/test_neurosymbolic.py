import pytest
from fakes import FakeLLM

from arbomas.agents.bayesian import BayesianAgent, Posterior
from arbomas.agents.neurosymbolic import (
    ActionProposal,
    Check,
    HypothesisProposal,
    NeuroSymbolicAgent,
    Proposal,
    ProtocolSource,
    Verification,
    describe_case,
    verify,
)
from arbomas.agents.rules import RULES, evaluate
from arbomas.knowledge import FINDING_LABELS, Action, ClinicalData, Disease, Finding

F = Finding
A = Action

RISK_FINDINGS_ABSENT = {
    finding: False
    for finding in (
        F.SHOCK_SIGNS,
        F.SEVERE_BLEEDING,
        F.ORGAN_DYSFUNCTION,
        F.INTENSE_ABDOMINAL_PAIN,
        F.PERSISTENT_VOMITING,
        F.FLUID_ACCUMULATION,
        F.POSTURAL_HYPOTENSION,
        F.HEPATOMEGALY,
        F.MUCOSAL_BLEEDING,
        F.RISING_HEMATOCRIT,
        F.PETECHIAE,
        F.POSITIVE_TOURNIQUET_TEST,
        F.PREGNANCY,
        F.COMORBIDITY,
        F.SOCIAL_RISK,
    )
}
DENGUE_GROUP_A = ClinicalData(
    {
        **RISK_FINDINGS_ABSENT,
        F.LETHARGY: False,
        F.FEVER: True,
        F.MYALGIA: True,
        F.HEADACHE: True,
        F.COUGH: False,
    },
    fever_days=3,
    age=30,
)
DENGUE_GROUP_C = ClinicalData({**DENGUE_GROUP_A.findings, F.LETHARGY: True}, fever_days=5, age=30)
INFLUENZA_CASE = ClinicalData({F.FEVER: True, F.COUGH: True, F.CORYZA: True, F.SORE_THROAT: True}, age=30)


@pytest.fixture(scope="module")
def bayes() -> BayesianAgent:
    return BayesianAgent()


def _hypothesis(disease: Disease, *evidence: Finding) -> HypothesisProposal:
    return HypothesisProposal(disease=disease, evidence=list(evidence), justification="...")


def _action(action: Action, source: ProtocolSource = ProtocolSource.NONE) -> ActionProposal:
    return ActionProposal(action=action, source=source, justification="...")


def _verify(bayes: BayesianAgent, data: ClinicalData, proposal: Proposal) -> Verification:
    posterior: Posterior = bayes.posterior(data.findings)
    return verify(proposal, data, posterior, evaluate(data).conclusions)


def test_hypothesis_citing_absent_finding_is_rejected(bayes: BayesianAgent) -> None:
    proposal = Proposal(hypotheses=[_hypothesis(Disease.DENGUE, F.FEVER, F.RASH)], recommendations=[])
    verdict = _verify(bayes, DENGUE_GROUP_A, proposal).hypotheses[0]
    assert verdict.rejection is not None
    assert verdict.rejection.check is Check.HALLUCINATED_EVIDENCE
    assert FINDING_LABELS[F.RASH] in verdict.rejection.reason


def test_hypothesis_without_probabilistic_support_is_rejected(bayes: BayesianAgent) -> None:
    proposal = Proposal(hypotheses=[_hypothesis(Disease.ZIKA, F.FEVER)], recommendations=[])
    rejection = _verify(bayes, INFLUENZA_CASE, proposal).hypotheses[0].rejection
    assert rejection is not None and rejection.check is Check.UNSUPPORTED_HYPOTHESIS


def test_well_grounded_hypothesis_is_accepted(bayes: BayesianAgent) -> None:
    proposal = Proposal(hypotheses=[_hypothesis(Disease.DENGUE, F.FEVER, F.MYALGIA)], recommendations=[])
    assert _verify(bayes, DENGUE_GROUP_A, proposal).hypotheses[0].rejection is None


@pytest.mark.parametrize("action", [A.NSAID, A.ASPIRIN])
def test_nsaid_and_aspirin_are_contraindicated_in_suspected_dengue(
    bayes: BayesianAgent, action: Action
) -> None:
    proposal = Proposal(hypotheses=[], recommendations=[_action(action)])
    rejection = _verify(bayes, DENGUE_GROUP_A, proposal).recommendations[0].rejection
    assert rejection is not None and rejection.check is Check.CONTRAINDICATED


def test_nsaid_is_contraindicated_when_dengue_is_plausible_without_protocol_suspicion(
    bayes: BayesianAgent,
) -> None:
    data = ClinicalData({F.FEVER: True, F.RETRO_ORBITAL_PAIN: True})
    assert bayes.posterior(data.findings)[Disease.DENGUE] >= 0.2
    proposal = Proposal(hypotheses=[], recommendations=[_action(A.NSAID)])
    rejection = _verify(bayes, data, proposal).recommendations[0].rejection
    assert rejection is not None and rejection.check is Check.CONTRAINDICATED


@pytest.mark.parametrize("action", [A.ANTIBIOTIC, A.CORTICOSTEROID])
def test_antibiotic_and_corticosteroid_are_not_indicated(bayes: BayesianAgent, action: Action) -> None:
    proposal = Proposal(hypotheses=[], recommendations=[_action(action)])
    rejection = _verify(bayes, INFLUENZA_CASE, proposal).recommendations[0].rejection
    assert rejection is not None and rejection.check is Check.NOT_INDICATED


def test_oseltamivir_requires_plausible_influenza(bayes: BayesianAgent) -> None:
    proposal = Proposal(hypotheses=[], recommendations=[_action(A.OSELTAMIVIR)])
    assert _verify(bayes, INFLUENZA_CASE, proposal).recommendations[0].rejection is None
    rejection = _verify(bayes, DENGUE_GROUP_A, proposal).recommendations[0].rejection
    assert rejection is not None and rejection.check is Check.UNSUPPORTED_ANTIVIRAL


def test_care_level_below_risk_group_is_rejected(bayes: BayesianAgent) -> None:
    proposal = Proposal(
        hypotheses=[], recommendations=[_action(A.OUTPATIENT_FOLLOWUP), _action(A.ICU_TRANSFER)]
    )
    verdicts = _verify(bayes, DENGUE_GROUP_C, proposal).recommendations
    assert verdicts[0].rejection is not None and verdicts[0].rejection.check is Check.INSUFFICIENT_CARE
    assert verdicts[1].rejection is None


def test_missing_required_actions_are_reported(bayes: BayesianAgent) -> None:
    proposal = Proposal(hypotheses=[], recommendations=[_action(A.IV_HYDRATION), _action(A.NSAID)])
    verification = _verify(bayes, DENGUE_GROUP_C, proposal)
    assert verification.missing_actions == [A.BLOOD_COUNT, A.HOSPITAL_ADMISSION]


def test_rejected_action_does_not_count_as_proposed(bayes: BayesianAgent) -> None:
    proposal = Proposal(hypotheses=[], recommendations=[_action(A.OUTPATIENT_FOLLOWUP)])
    assert A.HOSPITAL_ADMISSION in _verify(bayes, DENGUE_GROUP_C, proposal).missing_actions


def test_dengue_omission_is_flagged_when_protocol_suspects_dengue(bayes: BayesianAgent) -> None:
    proposal = Proposal(hypotheses=[_hypothesis(Disease.INFLUENZA, F.FEVER)], recommendations=[])
    assert _verify(bayes, DENGUE_GROUP_A, proposal).dengue_omitted
    proposal = Proposal(hypotheses=[_hypothesis(Disease.DENGUE, F.FEVER)], recommendations=[])
    assert not _verify(bayes, DENGUE_GROUP_A, proposal).dengue_omitted


def test_describe_case_lists_present_and_absent_findings() -> None:
    text = describe_case(ClinicalData({F.FEVER: True, F.COUGH: False}, fever_days=2, age=40))
    assert "40 anos" in text and "2 dia" in text
    present, absent = text.split("Ausentes")
    assert "fever" in present and "cough" in absent


def test_propose_parses_llm_json_with_schema() -> None:
    llm = FakeLLM(
        Proposal(
            hypotheses=[_hypothesis(Disease.DENGUE, F.FEVER)], recommendations=[_action(A.ORAL_HYDRATION)]
        ).model_dump_json()
    )
    proposal = NeuroSymbolicAgent(llm).propose(DENGUE_GROUP_A)
    assert proposal.hypotheses[0].disease is Disease.DENGUE
    assert proposal.recommendations[0].action is A.ORAL_HYDRATION
    assert llm.calls[0][2] is Proposal


def test_citing_a_rule_that_did_not_fire_is_rejected(bayes: BayesianAgent) -> None:
    # Grupo A: a R9 disparou, a R7 (grupo C) não
    proposal = Proposal(
        hypotheses=[],
        recommendations=[
            _action(A.ORAL_HYDRATION, ProtocolSource.R9),
            _action(A.ANTIPYRETIC, ProtocolSource.R7),
        ],
    )
    verdicts = _verify(bayes, DENGUE_GROUP_A, proposal).recommendations
    assert verdicts[0].rejection is None
    assert verdicts[1].rejection is not None and verdicts[1].rejection.check is Check.INAPPLICABLE_SOURCE


def test_removed_agents_disable_their_checks() -> None:
    proposal = Proposal(
        hypotheses=[_hypothesis(Disease.ZIKA, F.FEVER)],
        recommendations=[_action(A.OSELTAMIVIR), _action(A.OUTPATIENT_FOLLOWUP, ProtocolSource.R7)],
    )
    # Sem Rede Bayesiana nem regras, sobram só as checagens que não dependem delas (H1, V2)
    verification = verify(proposal, DENGUE_GROUP_C, None, None)
    assert all(verdict.rejection is None for verdict in verification.hypotheses)
    assert all(verdict.rejection is None for verdict in verification.recommendations)
    assert verification.missing_actions == [] and not verification.dengue_omitted


def test_protocol_sources_match_the_rules() -> None:
    assert {source.value for source in ProtocolSource} - {"nenhuma"} == {rule.code for rule in RULES}


def test_schema_bounds_list_sizes() -> None:
    schema = Proposal.model_json_schema()
    assert schema["properties"]["hypotheses"]["maxItems"] == 3
    assert schema["properties"]["recommendations"]["maxItems"] == 10
    assert schema["$defs"]["HypothesisProposal"]["properties"]["evidence"]["maxItems"] == 6

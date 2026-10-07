"""Agente neuro-simbólico: o LLM propõe, o verificador simbólico aceita ou rejeita.

A parte neural (LLM) lê o caso e propõe hipóteses diagnósticas e condutas. A proposta é
restrita por schema à ontologia do domínio: doenças e achados do vocabulário e ações de um
catálogo fechado, cada uma com justificativa em texto livre. A parte simbólica confere cada
afirmação contra as evidências do caso, o posterior da Rede Bayesiana e as conclusões do
protocolo. Toda rejeição registra a verificação que falhou e o motivo, para a explicação final.

Conteúdo educacional baseado em casos fictícios — não usar para decisões clínicas reais.
"""

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, Field

from arbomas.agents.bayesian import Posterior
from arbomas.agents.rules import (
    CONTRAINDICATED_ACTIONS,
    DENGUE_PLAUSIBLE,
    REQUIRED_ACTIONS,
    Conclusion,
    risk_group,
)
from arbomas.knowledge import (
    ACTION_LABELS,
    CARE_LEVELS,
    DISEASE_LABELS,
    FINDING_LABELS,
    Action,
    ClinicalData,
    Disease,
    Finding,
)
from arbomas.llm import LLM

# Abaixo disso, a Rede Bayesiana considera a hipótese sem suporte nas evidências
MIN_HYPOTHESIS_PROBABILITY = 0.05
MIN_ANTIVIRAL_PROBABILITY = 0.2
DENGUE_CONTRAINDICATED = (Action.NSAID, Action.ASPIRIN)
NOT_INDICATED = (Action.ANTIBIOTIC, Action.CORTICOSTEROID)
# Limites de tamanho no schema: sem eles, o modelo às vezes entra em loop listando evidências
MAX_HYPOTHESES = 3
MAX_EVIDENCE = 6
MAX_RECOMMENDATIONS = 10


class HypothesisProposal(BaseModel):
    disease: Disease
    evidence: list[Finding] = Field(
        description="Achados do caso que sustentam a hipótese", max_length=MAX_EVIDENCE
    )
    justification: str


class ActionProposal(BaseModel):
    action: Action
    justification: str


class Proposal(BaseModel):
    hypotheses: list[HypothesisProposal] = Field(
        description="Hipóteses em ordem decrescente de probabilidade", max_length=MAX_HYPOTHESES
    )
    recommendations: list[ActionProposal] = Field(max_length=MAX_RECOMMENDATIONS)


class Check(StrEnum):
    HALLUCINATED_EVIDENCE = "H1-evidencia-alucinada"
    UNSUPPORTED_HYPOTHESIS = "H2-hipotese-sem-suporte"
    CONTRAINDICATED = "V1-contraindicacao"
    NOT_INDICATED = "V2-sem-indicacao"
    UNSUPPORTED_ANTIVIRAL = "V3-antiviral-sem-suporte"
    INSUFFICIENT_CARE = "V4-cuidado-insuficiente"


@dataclass(frozen=True)
class Rejection:
    check: Check
    reason: str


@dataclass(frozen=True)
class HypothesisVerdict:
    proposal: HypothesisProposal
    rejection: Rejection | None


@dataclass(frozen=True)
class ActionVerdict:
    proposal: ActionProposal
    rejection: Rejection | None


@dataclass(frozen=True)
class Verification:
    hypotheses: list[HypothesisVerdict]
    recommendations: list[ActionVerdict]
    # Condutas exigidas pelo grupo de risco que não foram propostas (ou foram rejeitadas)
    missing_actions: list[Action]
    # Protocolo suspeita de dengue, mas nenhuma hipótese aceita é dengue
    dengue_omitted: bool


def _labels(findings: list[Finding]) -> str:
    return ", ".join(FINDING_LABELS[finding] for finding in findings)


def _check_hypothesis(
    hypothesis: HypothesisProposal, data: ClinicalData, posterior: Posterior
) -> Rejection | None:
    not_present = [finding for finding in hypothesis.evidence if not data.has(finding)]
    if not_present:
        return Rejection(
            Check.HALLUCINATED_EVIDENCE,
            f"Cita achados que não estão presentes no caso: {_labels(not_present)}.",
        )
    probability = posterior[hypothesis.disease]
    if probability < MIN_HYPOTHESIS_PROBABILITY:
        return Rejection(
            Check.UNSUPPORTED_HYPOTHESIS,
            f"A Rede Bayesiana atribui apenas {probability:.1%} a {DISEASE_LABELS[hypothesis.disease]} "
            "com as evidências do caso.",
        )
    return None


def _dengue_contraindication(
    action: Action, posterior: Posterior, conclusions: set[Conclusion]
) -> str | None:
    if any(action in CONTRAINDICATED_ACTIONS.get(conclusion, ()) for conclusion in conclusions):
        return "contraindicado pelo protocolo na suspeita de dengue (risco de sangramento)"
    if action in DENGUE_CONTRAINDICATED and posterior[Disease.DENGUE] >= DENGUE_PLAUSIBLE:
        return (
            f"dengue ainda é plausível ({posterior[Disease.DENGUE]:.0%} pela Rede Bayesiana) "
            "e o medicamento aumenta o risco de sangramento"
        )
    return None


def _check_action(
    proposal: ActionProposal, posterior: Posterior, conclusions: set[Conclusion]
) -> Rejection | None:
    action = proposal.action
    label = ACTION_LABELS[action].capitalize()
    contraindication = _dengue_contraindication(action, posterior, conclusions)
    if contraindication:
        return Rejection(Check.CONTRAINDICATED, f"{label}: {contraindication}.")
    if action in NOT_INDICATED:
        return Rejection(
            Check.NOT_INDICATED,
            f"{label}: sem indicação em síndrome febril viral sem complicação bacteriana.",
        )
    if action is Action.OSELTAMIVIR and posterior[Disease.INFLUENZA] < MIN_ANTIVIRAL_PROBABILITY:
        return Rejection(
            Check.UNSUPPORTED_ANTIVIRAL,
            f"{label}: influenza tem apenas {posterior[Disease.INFLUENZA]:.0%} pela Rede Bayesiana.",
        )
    group = risk_group(conclusions)
    if group is not None and action in CARE_LEVELS:
        required_care = REQUIRED_ACTIONS[group][-1]
        if CARE_LEVELS.index(action) < CARE_LEVELS.index(required_care):
            return Rejection(
                Check.INSUFFICIENT_CARE,
                f"{label}: o grupo de risco exige no mínimo {ACTION_LABELS[required_care]}.",
            )
    return None


def verify(
    proposal: Proposal, data: ClinicalData, posterior: Posterior, conclusions: set[Conclusion]
) -> Verification:
    hypotheses = [HypothesisVerdict(h, _check_hypothesis(h, data, posterior)) for h in proposal.hypotheses]
    recommendations = [
        ActionVerdict(r, _check_action(r, posterior, conclusions)) for r in proposal.recommendations
    ]

    accepted_actions = {verdict.proposal.action for verdict in recommendations if verdict.rejection is None}
    group = risk_group(conclusions)
    required = REQUIRED_ACTIONS[group] if group is not None else ()
    accepted_diseases = {verdict.proposal.disease for verdict in hypotheses if verdict.rejection is None}
    return Verification(
        hypotheses=hypotheses,
        recommendations=recommendations,
        missing_actions=[action for action in required if action not in accepted_actions],
        dengue_omitted=Conclusion.SUSPECTED_DENGUE in conclusions and Disease.DENGUE not in accepted_diseases,
    )


def describe_case(data: ClinicalData) -> str:
    """Resumo do caso em português, com o código de cada achado para o LLM citar como evidência."""

    def listing(present: bool) -> str:
        items = [
            f"{finding.value} ({FINDING_LABELS[finding]})"
            for finding, p in data.findings.items()
            if p is present
        ]
        return "; ".join(items) or "nenhum"

    lines = [f"Idade: {data.age} anos" if data.age is not None else "Idade: não informada"]
    if data.fever_days is not None:
        lines.append(f"Febre há {data.fever_days} dia(s)")
    lines += [f"Presentes: {listing(True)}", f"Ausentes: {listing(False)}"]
    return "\n".join(lines)


_DISEASES = "\n".join(f"- {disease.value}: {label}" for disease, label in DISEASE_LABELS.items())
_ACTIONS = "\n".join(f"- {action.value}: {label}" for action, label in ACTION_LABELS.items())

SYSTEM_PROMPT = f"""Você apoia o raciocínio clínico em um sistema educacional (casos fictícios).
Dado um caso de síndrome febril aguda, proponha:
1. "hypotheses": de 1 a 3 diagnósticos, do mais ao menos provável, entre:
{_DISEASES}
   Em "evidence", cite apenas códigos de achados PRESENTES no caso.
2. "recommendations": as condutas indicadas, escolhidas entre:
{_ACTIONS}
Justifique cada item em uma frase, em português. Responda somente com o JSON."""


class NeuroSymbolicAgent:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def propose(self, data: ClinicalData) -> Proposal:
        raw = self._llm.complete(SYSTEM_PROMPT, f"Caso:\n{describe_case(data)}", Proposal)
        return Proposal.model_validate_json(raw)

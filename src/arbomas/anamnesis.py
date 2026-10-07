"""Ciclo de anamnese: protocolo e Rede Bayesiana decidem juntos o que perguntar.

Prioridades a cada rodada, cada pergunta registrada no rastro com a sua origem:
1. Protocolo: achados que faltam para fechar a classificação de risco da dengue.
2. Suspeita de dengue: se a Rede Bayesiana considera dengue plausível e o protocolo ainda
   não confirmou a suspeita, verifica os critérios de suspeita que faltam (a hipótese
   probabilística dispara a checagem simbólica, sem deixar a dengue ser descartada cedo).
3. Parada, se a Rede Bayesiana está confiante ou o orçamento diagnóstico acabou.
4. Rede Bayesiana: o sintoma de maior ganho de informação.
"""

from collections.abc import Collection
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Protocol

from arbomas.agents.bayesian import BayesianAgent, Posterior
from arbomas.agents.rules import Conclusion, evaluate, missing_suspicion_findings
from arbomas.knowledge import ClinicalData, Disease, Finding

MAX_DIAGNOSTIC_QUESTIONS = 6
STOP_CONFIDENCE = 0.9
# Probabilidade de dengue a partir da qual a suspeita precisa ser verificada pelo protocolo
DENGUE_PLAUSIBLE = 0.2


class Respondent(Protocol):
    def answer(self, finding: Finding) -> bool | None:
        """Presença do achado; None quando o paciente não sabe responder."""
        ...


class GroundTruthPatient:
    """Paciente simulado do experimento: responde a partir do gabarito do caso."""

    def __init__(self, truth: ClinicalData) -> None:
        self._truth = truth

    def answer(self, finding: Finding) -> bool | None:
        return self._truth.findings.get(finding)


class QuestionSource(StrEnum):
    PROTOCOL = "protocol"
    DENGUE_SUSPICION = "dengue_suspicion"
    BAYES = "bayes"


class StopReason(StrEnum):
    CONFIDENT = "confident"
    BUDGET_EXHAUSTED = "budget_exhausted"
    NO_INFORMATIVE_QUESTION = "no_informative_question"


@dataclass(frozen=True)
class Question:
    finding: Finding
    source: QuestionSource
    answer: bool | None


@dataclass(frozen=True)
class AnamnesisResult:
    data: ClinicalData
    questions: list[Question]
    posterior: Posterior
    stop_reason: StopReason


def _first_not_asked(findings: list[Finding], asked: Collection[Finding]) -> Finding | None:
    return next((finding for finding in findings if finding not in asked), None)


def _protocol_question(
    data: ClinicalData, posterior: Posterior, asked: Collection[Finding]
) -> tuple[Finding, QuestionSource] | None:
    rules = evaluate(data)
    pending = _first_not_asked(rules.pending_findings, asked)
    if pending is not None:
        return pending, QuestionSource.PROTOCOL
    if Conclusion.SUSPECTED_DENGUE in rules.conclusions or posterior[Disease.DENGUE] < DENGUE_PLAUSIBLE:
        return None
    criterion = _first_not_asked(missing_suspicion_findings(data), asked)
    return (criterion, QuestionSource.DENGUE_SUSPICION) if criterion is not None else None


def _next_question(
    data: ClinicalData,
    asked: list[Question],
    bayes: BayesianAgent,
    max_diagnostic_questions: int,
    stop_confidence: float,
) -> tuple[Finding, QuestionSource] | StopReason:
    asked_findings = {question.finding for question in asked}
    posterior = bayes.posterior(data.findings)
    protocol_question = _protocol_question(data, posterior, asked_findings)
    if protocol_question is not None:
        return protocol_question
    if max(posterior.values()) >= stop_confidence:
        return StopReason.CONFIDENT
    if sum(question.source is QuestionSource.BAYES for question in asked) >= max_diagnostic_questions:
        return StopReason.BUDGET_EXHAUSTED
    bayes_finding = bayes.next_question(data.findings, skip=asked_findings)
    if bayes_finding is None:
        return StopReason.NO_INFORMATIVE_QUESTION
    return bayes_finding, QuestionSource.BAYES


def run_anamnesis(
    initial: ClinicalData,
    respondent: Respondent,
    bayes: BayesianAgent,
    max_diagnostic_questions: int = MAX_DIAGNOSTIC_QUESTIONS,
    stop_confidence: float = STOP_CONFIDENCE,
) -> AnamnesisResult:
    data = initial
    questions: list[Question] = []
    while True:
        decision = _next_question(data, questions, bayes, max_diagnostic_questions, stop_confidence)
        if isinstance(decision, StopReason):
            return AnamnesisResult(data, questions, bayes.posterior(data.findings), decision)
        finding, source = decision
        answer = respondent.answer(finding)
        questions.append(Question(finding, source, answer))
        if answer is not None:
            data = replace(data, findings={**data.findings, finding: answer})

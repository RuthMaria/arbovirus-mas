"""Ciclo de anamnese: protocolo e Rede Bayesiana decidem juntos o que perguntar.

Prioridades a cada rodada, cada pergunta registrada no rastro com a sua origem:
1. Protocolo: achados que faltam para fechar a classificação de risco da dengue.
2. Confirmação: achados extraídos do relato pelo LLM que mais pesam entre as duas hipóteses
   líderes são confirmados com o paciente (um erro de extração não volta a ser perguntado e
   pode decidir o diagnóstico sozinho).
3. Suspeita de dengue: se a Rede Bayesiana considera dengue plausível e o protocolo ainda
   não confirmou a suspeita, verifica os critérios de suspeita que faltam (a hipótese
   probabilística dispara a checagem simbólica, sem deixar a dengue ser descartada cedo).
4. Parada, se a Rede Bayesiana está confiante ou o orçamento diagnóstico acabou.
5. Rede Bayesiana: o sintoma de maior ganho de informação.
"""

from collections.abc import Collection
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Protocol

from arbomas.agents.bayesian import BayesianAgent, Posterior
from arbomas.agents.rules import DENGUE_PLAUSIBLE, Conclusion, evaluate, missing_suspicion_findings
from arbomas.knowledge import ClinicalData, Disease, Finding

MAX_DIAGNOSTIC_QUESTIONS = 6
STOP_CONFIDENCE = 0.9
MAX_CONFIRMATIONS = 3
# Peso mínimo (|log10 da razão de verossimilhança|) para um achado extraído ser confirmado
CONFIRMATION_MIN_WEIGHT = 0.5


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
    CONFIRMATION = "confirmation"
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


def _protocol_question(data: ClinicalData, asked: Collection[Finding]) -> Finding | None:
    return _first_not_asked(evaluate(data).pending_findings, asked)


def _confirmation_question(
    data: ClinicalData, posterior: Posterior, asked: list[Question], bayes: BayesianAgent
) -> Finding | None:
    """Achado do relato, ainda não confirmado, de maior peso entre as duas hipóteses líderes."""
    if sum(question.source is QuestionSource.CONFIRMATION for question in asked) >= MAX_CONFIRMATIONS:
        return None
    asked_findings = {question.finding for question in asked}
    # Todo achado presente que não veio de uma pergunta veio da extração do relato
    unconfirmed = {finding for finding, present in data.findings.items() if present} - asked_findings
    first, second = sorted(posterior, key=posterior.__getitem__, reverse=True)[:2]
    heavy = [
        finding
        for finding, weight in bayes.contrast(data.findings, first, second)
        if finding in unconfirmed and abs(weight) >= CONFIRMATION_MIN_WEIGHT
    ]
    return heavy[0] if heavy else None


def _suspicion_question(
    data: ClinicalData, posterior: Posterior, asked: Collection[Finding]
) -> Finding | None:
    if (
        Conclusion.SUSPECTED_DENGUE in evaluate(data).conclusions
        or posterior[Disease.DENGUE] < DENGUE_PLAUSIBLE
    ):
        return None
    return _first_not_asked(missing_suspicion_findings(data), asked)


def next_step(
    data: ClinicalData,
    asked: list[Question],
    bayes: BayesianAgent,
    max_diagnostic_questions: int = MAX_DIAGNOSTIC_QUESTIONS,
    stop_confidence: float = STOP_CONFIDENCE,
    bayes_only: bool = False,
) -> tuple[Finding, QuestionSource] | StopReason:
    """Próxima pergunta (achado e origem) ou o motivo de encerrar a anamnese.

    `bayes_only` desliga protocolo, confirmação e suspeita de dengue (configuração de ablação).
    """
    asked_findings = {question.finding for question in asked}
    posterior = bayes.posterior(data.findings)
    if not bayes_only:
        if (finding := _protocol_question(data, asked_findings)) is not None:
            return finding, QuestionSource.PROTOCOL
        if (finding := _confirmation_question(data, posterior, asked, bayes)) is not None:
            return finding, QuestionSource.CONFIRMATION
        if (finding := _suspicion_question(data, posterior, asked_findings)) is not None:
            return finding, QuestionSource.DENGUE_SUSPICION
    if max(posterior.values()) >= stop_confidence:
        return StopReason.CONFIDENT
    if sum(question.source is QuestionSource.BAYES for question in asked) >= max_diagnostic_questions:
        return StopReason.BUDGET_EXHAUSTED
    bayes_finding = bayes.next_question(data.findings, skip=asked_findings)
    if bayes_finding is None:
        return StopReason.NO_INFORMATIVE_QUESTION
    return bayes_finding, QuestionSource.BAYES


def record_answer(
    data: ClinicalData, asked: list[Question], question: Question
) -> tuple[ClinicalData, list[Question]]:
    """Registra a pergunta no rastro e a resposta no caso.

    "Não sei" deixa o achado desconhecido, inclusive quando ele vinha do relato (confirmação).
    """
    findings = {
        finding: present for finding, present in data.findings.items() if finding is not question.finding
    }
    if question.answer is not None:
        findings[question.finding] = question.answer
    return replace(data, findings=findings), [*asked, question]


def run_anamnesis(
    initial: ClinicalData,
    respondent: Respondent,
    bayes: BayesianAgent,
    max_diagnostic_questions: int = MAX_DIAGNOSTIC_QUESTIONS,
    stop_confidence: float = STOP_CONFIDENCE,
    bayes_only: bool = False,
) -> AnamnesisResult:
    data = initial
    questions: list[Question] = []
    while True:
        step = next_step(data, questions, bayes, max_diagnostic_questions, stop_confidence, bayes_only)
        if isinstance(step, StopReason):
            return AnamnesisResult(data, questions, bayes.posterior(data.findings), step)
        finding, source = step
        data, questions = record_answer(
            data, questions, Question(finding, source, respondent.answer(finding))
        )

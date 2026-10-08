"""Coordenador: conduz o caso pelos agentes, resolve conflitos e explica a conclusão.

Pipeline: relato → Entrevistador (extração) → anamnese (protocolo + Rede Bayesiana) →
Protocolar (classificação de risco) → Neuro-simbólico (proposta + verificação) → decisão → explicação.

A decisão é determinística, com regras explícitas de resolução de conflitos:
- diagnóstico: vale a Rede Bayesiana (calibrada); discordância do LLM fica registrada;
- segurança acima da probabilidade: enquanto a dengue não for excluída, o manejo segue o
  protocolo da dengue, mesmo que outro diagnóstico seja mais provável;
- condutas: as do LLM aprovadas pelo verificador, completadas pelas exigidas pelo protocolo.

A explicação é ancorada no rastro: uma lista determinística de fatos produzidos pelos agentes,
que o LLM apenas redige em texto corrido, sem acrescentar fatos.
"""

from dataclasses import dataclass
from enum import StrEnum

from arbomas.agents.bayesian import BayesianAgent, Posterior
from arbomas.agents.interviewer import InterviewerAgent
from arbomas.agents.neurosymbolic import (
    ActionVerdict,
    HypothesisVerdict,
    NeuroSymbolicAgent,
    Proposal,
    Verification,
    verify,
)
from arbomas.agents.rules import (
    CONTRAINDICATED_ACTIONS,
    DENGUE_PLAUSIBLE,
    REQUIRED_ACTIONS,
    Conclusion,
    RulesResult,
    evaluate,
    risk_group,
)
from arbomas.anamnesis import AnamnesisResult, QuestionSource, Respondent, StopReason, run_anamnesis
from arbomas.knowledge import (
    ACTION_LABELS,
    DISEASE_LABELS,
    FINDING_LABELS,
    Action,
    ClinicalData,
    Disease,
    Finding,
)
from arbomas.llm import LLM

TOP_CONTRAST_FINDINGS = 3


class ConflictKind(StrEnum):
    DIAGNOSIS_DISAGREEMENT = "diagnosis_disagreement"
    DENGUE_SAFETY = "dengue_safety"


class RecommendationOrigin(StrEnum):
    LLM_VERIFIED = "llm_verified"
    PROTOCOL = "protocol"


@dataclass(frozen=True)
class Conflict:
    kind: ConflictKind
    description: str


@dataclass(frozen=True)
class Recommendation:
    action: Action
    origin: RecommendationOrigin
    justification: str


@dataclass(frozen=True)
class Decision:
    diagnosis: Disease
    posterior: Posterior
    risk_group: Conclusion | None
    # Dengue não excluída: manejo pelo protocolo da dengue e contraindicações valendo
    manage_as_dengue: bool
    recommendations: list[Recommendation]
    avoid: list[Action]
    conflicts: list[Conflict]


@dataclass(frozen=True)
class CaseReport:
    initial: ClinicalData
    anamnesis: AnamnesisResult
    rules: RulesResult
    proposal: Proposal
    verification: Verification
    decision: Decision
    trace: list[str]
    explanation: str | None


def _ranking(posterior: Posterior) -> list[Disease]:
    return sorted(posterior, key=posterior.__getitem__, reverse=True)


def _percent(probability: float) -> str:
    return f"{probability:.0%}"


def _conflicts(
    diagnosis: Disease, posterior: Posterior, proposal: Proposal | None, manage_as_dengue: bool
) -> list[Conflict]:
    conflicts = []
    llm_top = proposal.hypotheses[0].disease if proposal and proposal.hypotheses else None
    if llm_top is not None and llm_top is not diagnosis:
        conflicts.append(
            Conflict(
                ConflictKind.DIAGNOSIS_DISAGREEMENT,
                f"Divergência no diagnóstico: o LLM sugeriu {DISEASE_LABELS[llm_top]}, mas, pelas evidências "
                f"do caso, a Rede Bayesiana estima só {_percent(posterior[llm_top])} de chance para essa "
                f"doença. O sistema adota {DISEASE_LABELS[diagnosis]} ({_percent(posterior[diagnosis])}), "
                "porque as probabilidades da rede são calculadas a partir dos achados.",
            )
        )
    if manage_as_dengue and diagnosis is not Disease.DENGUE:
        conflicts.append(
            Conflict(
                ConflictKind.DENGUE_SAFETY,
                f"O diagnóstico mais provável é {DISEASE_LABELS[diagnosis]}, mas a dengue não foi excluída "
                f"({_percent(posterior[Disease.DENGUE])} pela Rede Bayesiana, ou suspeita pelo protocolo); "
                "por segurança, o manejo segue o protocolo da dengue.",
            )
        )
    return conflicts


def _recommendations(group: Conclusion | None, verification: Verification | None) -> list[Recommendation]:
    accepted = [
        Recommendation(
            verdict.proposal.action, RecommendationOrigin.LLM_VERIFIED, verdict.proposal.justification
        )
        for verdict in (verification.recommendations if verification else [])
        if verdict.rejection is None
    ]
    required = REQUIRED_ACTIONS[group] if group is not None else ()
    already = {recommendation.action for recommendation in accepted}
    group_label = group.value.removeprefix("group_").upper() if group else ""
    completed = [
        Recommendation(
            action, RecommendationOrigin.PROTOCOL, f"Exigido pelo protocolo para o grupo {group_label}."
        )
        for action in required
        if action not in already
    ]
    return accepted + completed


def decide(
    posterior: Posterior, rules: RulesResult, proposal: Proposal | None, verification: Verification | None
) -> Decision:
    diagnosis = _ranking(posterior)[0]
    group = risk_group(rules.conclusions)
    manage_as_dengue = (
        Conclusion.SUSPECTED_DENGUE in rules.conclusions or posterior[Disease.DENGUE] >= DENGUE_PLAUSIBLE
    )
    avoid = list(CONTRAINDICATED_ACTIONS[Conclusion.NSAID_CONTRAINDICATED]) if manage_as_dengue else []
    return Decision(
        diagnosis=diagnosis,
        posterior=posterior,
        risk_group=group,
        manage_as_dengue=manage_as_dengue,
        recommendations=_recommendations(group, verification),
        avoid=avoid,
        conflicts=_conflicts(diagnosis, posterior, proposal, manage_as_dengue),
    )


SOURCE_LABELS = {
    QuestionSource.PROTOCOL: "do protocolo",
    QuestionSource.CONFIRMATION: "de confirmação de achados do relato",
    QuestionSource.DENGUE_SUSPICION: "de verificação da suspeita de dengue",
    QuestionSource.BAYES: "da Rede Bayesiana",
}
STOP_LABELS = {
    StopReason.CONFIDENT: "a Rede Bayesiana atingiu a confiança mínima",
    StopReason.BUDGET_EXHAUSTED: "o limite de perguntas diagnósticas foi atingido",
    StopReason.NO_INFORMATIVE_QUESTION: "não havia mais pergunta informativa",
}
ORIGIN_LABELS = {
    RecommendationOrigin.LLM_VERIFIED: "LLM verificado",
    RecommendationOrigin.PROTOCOL: "protocolo",
}


def _findings_text(findings: list[Finding]) -> str:
    return ", ".join(FINDING_LABELS[finding] for finding in findings) or "nenhum"


def _anamnesis_trace(anamnesis: AnamnesisResult) -> list[str]:
    counts = {source: sum(q.source is source for q in anamnesis.questions) for source in QuestionSource}
    summary = "; ".join(f"{count} {SOURCE_LABELS[source]}" for source, count in counts.items() if count)
    positives = [q.finding for q in anamnesis.questions if q.answer is True]
    return [
        f"Anamnese: {len(anamnesis.questions)} pergunta(s) ({summary or 'nenhuma'}); "
        f"encerrada porque {STOP_LABELS[anamnesis.stop_reason]}.",
        f"Anamnese — respostas positivas: {_findings_text(positives)}.",
    ]


def _bayes_trace(bayes: BayesianAgent, data: ClinicalData, posterior: Posterior) -> str:
    first, second = _ranking(posterior)[:2]
    weights = [(f, w) for f, w in bayes.contrast(data.findings, first, second) if w > 0][
        :TOP_CONTRAST_FINDINGS
    ]
    # Um achado ausente também é evidência (ex.: sem tosse favorece dengue sobre influenza)
    evidence = ", ".join(
        FINDING_LABELS[finding] if data.findings[finding] else f"ausência de {FINDING_LABELS[finding]}"
        for finding, _ in weights
    )
    evidence = evidence or "nenhum achado específico"
    return (
        f"Rede Bayesiana: {DISEASE_LABELS[first]} ({_percent(posterior[first])}), seguida de "
        f"{DISEASE_LABELS[second]} ({_percent(posterior[second])}). Achados que mais favorecem "
        f"{DISEASE_LABELS[first]} sobre {DISEASE_LABELS[second]}: {evidence}."
    )


def _rules_trace(rules: RulesResult) -> str:
    fired = "; ".join(f"{rule.name} ({rule.description})" for rule in rules.fired_rules)
    return f"Protocolo: {fired or 'nenhuma regra disparada (sem suspeita de dengue)'}."


def _verifier_trace(verification: Verification) -> list[str]:
    verdicts: list[HypothesisVerdict | ActionVerdict] = [
        *verification.hypotheses,
        *verification.recommendations,
    ]
    rejected = [verdict.rejection for verdict in verdicts if verdict.rejection is not None]
    accepted_count = len(verdicts) - len(rejected)
    lines = [f"Verificador: {accepted_count} afirmação(ões) do LLM aceitas, {len(rejected)} rejeitadas."]
    lines += [f"Verificador — rejeitado ({rejection.check}): {rejection.reason}" for rejection in rejected]
    if verification.dengue_omitted:
        lines.append("Verificador: o LLM omitiu a dengue, embora o protocolo a considere suspeita.")
    return lines


def _decision_trace(decision: Decision) -> list[str]:
    actions = "; ".join(
        f"{ACTION_LABELS[rec.action]} ({ORIGIN_LABELS[rec.origin]})" for rec in decision.recommendations
    )
    lines = [f"Conflito resolvido: {conflict.description}" for conflict in decision.conflicts]
    lines.append(f"Condutas: {actions or 'nenhuma'}.")
    if decision.avoid:
        lines.append(f"Condutas a evitar: {', '.join(ACTION_LABELS[action] for action in decision.avoid)}.")
    return lines


def build_trace(
    bayes: BayesianAgent,
    initial: ClinicalData,
    anamnesis: AnamnesisResult,
    rules: RulesResult,
    verification: Verification,
    decision: Decision,
) -> list[str]:
    reported = [finding for finding, present in initial.findings.items() if present]
    return [
        f"Queixa inicial: {_findings_text(reported)} "
        f"(idade: {initial.age}; dias de febre: {initial.fever_days}).",
        *_anamnesis_trace(anamnesis),
        _bayes_trace(bayes, anamnesis.data, decision.posterior),
        _rules_trace(rules),
        *_verifier_trace(verification),
        *_decision_trace(decision),
    ]


EXPLANATION_SYSTEM_PROMPT = """Você explica a conclusão de um sistema educacional de apoio ao diagnóstico
(casos fictícios) para um estudante de medicina. Escreva em português do Brasil, em 2 ou 3 parágrafos curtos:
o diagnóstico mais provável e por quê, a classificação de risco e as condutas, e os conflitos resolvidos.
Use SOMENTE os fatos do rastro abaixo; não acrescente sintomas, exames, probabilidades ou condutas."""


class Coordinator:
    def __init__(self, llm: LLM, bayes: BayesianAgent | None = None) -> None:
        self._llm = llm
        self._bayes = bayes or BayesianAgent()
        self._interviewer = InterviewerAgent(llm)
        self._neurosymbolic = NeuroSymbolicAgent(llm)

    @property
    def interviewer(self) -> InterviewerAgent:
        return self._interviewer

    @property
    def bayes(self) -> BayesianAgent:
        return self._bayes

    def run(self, narrative: str, respondent: Respondent, explain: bool = True) -> CaseReport:
        initial = self._interviewer.extract(narrative)
        anamnesis = run_anamnesis(initial, respondent, self._bayes)
        return self.conclude(initial, anamnesis, explain)

    def conclude(self, initial: ClinicalData, anamnesis: AnamnesisResult, explain: bool = True) -> CaseReport:
        """Etapas após a anamnese: protocolo, proposta verificada, decisão e explicação."""
        data, posterior = anamnesis.data, anamnesis.posterior
        rules = evaluate(data)
        proposal = self._neurosymbolic.propose(data)
        verification = verify(proposal, data, posterior, rules.conclusions)
        decision = decide(posterior, rules, proposal, verification)
        trace = build_trace(self._bayes, initial, anamnesis, rules, verification, decision)
        explanation = self._explain(trace) if explain else None
        return CaseReport(initial, anamnesis, rules, proposal, verification, decision, trace, explanation)

    def _explain(self, trace: list[str]) -> str:
        return self._llm.complete(EXPLANATION_SYSTEM_PROMPT, "Rastro:\n" + "\n".join(trace)).strip()

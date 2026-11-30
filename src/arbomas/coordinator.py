"""Coordenador: o orquestrador do sistema multiagente, que conduz o caso, decide e explica.

O QUE ESTE ARQUIVO FAZ
Os agentes não conversam entre si. Cada um lê o estado do caso e publica o seu resultado, e o
coordenador chama cada agente na ordem certa, reúne tudo num único registro e toma a decisão
final. Esse registro (`CaseReport`) faz o papel de "quadro-negro" compartilhado: guarda o relato
extraído, a anamnese, o resultado do protocolo, a proposta do LLM, o parecer do verificador, a
decisão, o rastro e a explicação. Guardar todas as etapas, e não só a decisão, permite auditar o
raciocínio na interface e avaliar cada agente separadamente no experimento.

COMO FUNCIONA (`Coordinator.run` e `Coordinator.conclude`)
O caminho completo é: relato -> Entrevistador (extração) -> anamnese (protocolo + Rede
Bayesiana) -> agente de regras (classificação de risco) -> neuro-simbólico (proposta +
verificação) -> decisão -> rastro -> explicação. Passo a passo:
1. Extração (`run`): o Entrevistador transforma o relato livre em ficha clínica (`ClinicalData`).
   Ex.: "febre há 3 dias e dor atrás dos olhos" vira achados marcados como presentes.
2. Anamnese (`run`): `run_anamnesis` faz perguntas escolhidas pelo protocolo e pela Rede
   Bayesiana até atingir um critério de parada, e devolve a ficha completada e as probabilidades.
3. Regras (`conclude`): `evaluate` aplica o protocolo da dengue ao caso já completado (suspeita,
   grupo de risco A a D, condutas exigidas e proibidas).
4. Proposta do LLM (`conclude`): o agente neuro-simbólico pede ao LLM hipóteses e condutas.
5. Verificação (`conclude`): `verify` confere a proposta contra o caso, a Rede Bayesiana e o
   protocolo, aprovando ou rejeitando cada afirmação do LLM.
6. Decisão (`decide`): combina tudo pelas regras de resolução de conflitos descritas abaixo.
7. Rastro (`build_trace`): uma lista de frases geradas por código, na ordem do pipeline (queixa
   inicial, anamnese, Rede Bayesiana, protocolo, verificador e decisão).
8. Explicação (opcional, parâmetro `explain`): o LLM reescreve o rastro em 2 ou 3 parágrafos.
`run` faz os passos 1 e 2 e chama `conclude`, que faz os demais. A separação existe porque a
interface (app.py) conduz a anamnese de forma interativa, uma pergunta por vez, e só depois chama
`conclude`.

COMO `decide` RESOLVE CONFLITOS
A decisão é determinística: sempre as mesmas regras, na mesma ordem.
- Diagnóstico: é a doença líder da Rede Bayesiana, cujas probabilidades vêm dos achados. Se o
  LLM sugeriu outra doença, a discordância fica registrada, mas não muda o diagnóstico.
- Segurança acima da probabilidade: enquanto a dengue não for excluída (suspeita pelo protocolo
  ou probabilidade de ao menos 20% na rede, `DENGUE_PLAUSIBLE`), o manejo segue o protocolo da
  dengue, mesmo que outro diagnóstico seja mais provável, e anti-inflamatórios e ácido
  acetilsalicílico entram nas condutas a evitar (risco de sangramento).
- Condutas: ficam as do LLM aprovadas pelo verificador; as reprovadas são descartadas. Depois,
  toda conduta exigida pelo grupo de risco que o LLM não propôs (ou que foi rejeitada) é
  acrescentada, para garantir o mínimo do protocolo.
`proposal` e `verification` aceitam None, para a decisão funcionar também sem o LLM: no
experimento, a configuração "Rede Bayesiana + regras" usa `decide(posterior, rules, None, None)`.

TIPOS DE CONFLITO (`ConflictKind`)
- `DIAGNOSIS_DISAGREEMENT`: a primeira hipótese do LLM é diferente da líder da Rede Bayesiana.
  Ex.: num caso de influenza, o LLM sugere COVID-19; o sistema registra "Divergência no
  diagnóstico: o LLM sugeriu COVID-19, mas, pelas evidências do caso, a Rede Bayesiana estima só
  X% de chance para essa doença. O sistema adota influenza (Y%)..." e segue com influenza.
- `DENGUE_SAFETY`: outra doença é a mais provável, mas a dengue não foi excluída. Ex.: zika é a
  líder, mas a dengue ainda é plausível; o diagnóstico continua zika e o manejo segue a dengue.
Cada conflito é exibido ao usuário na interface e entra no rastro como "Conflito resolvido: ...".

ORIGEM DAS CONDUTAS (`RecommendationOrigin`)
- `LLM_VERIFIED`: proposta pelo LLM e aprovada pelo verificador, com a justificativa do LLM;
- `PROTOCOL`: acrescentada pelo coordenador, com a justificativa "Exigido pelo protocolo para o
  grupo B." (ou o grupo do caso).

O QUE ELE DEVOLVE
- `decide` devolve uma `Decision`: diagnóstico, probabilidades, grupo de risco (None quando não
  há suspeita de dengue), se o manejo é de dengue, condutas com origem, condutas a evitar e
  conflitos;
- `run` e `conclude` devolvem o `CaseReport` completo, com `explanation` igual a None quando a
  explicação não foi pedida (ela custa uma chamada extra ao LLM).

QUEM USA ESTE ARQUIVO
- app.py: cria o `Coordinator`, chama `conclude` ao fim da anamnese interativa e exibe o
  `CaseReport` (usa também `ORIGIN_LABELS` na tabela de condutas);
- experiment.py: chama `decide` diretamente nas configurações "Rede Bayesiana + regras",
  "Sistema completo", "Sem entrevistador" e "Sem verificador", e `combine_recommendations` nas
  configurações "Sem Rede Bayesiana" e "Sem regras" (não usa a classe `Coordinator`);
- tests/test_coordinator.py: testa as regras de `decide` e o pipeline de `run`.

POR QUE UM COORDENADOR, E POR QUE UM RASTRO
Só o coordenador decide, e sempre pelas mesmas regras, o que torna o resultado reprodutível e
auditável. A explicação é ancorada no rastro: cada linha dele é um fato produzido por código a
partir dos resultados dos agentes (nada vem do LLM), e o LLM apenas redige esses fatos em texto
corrido, proibido pelo prompt de acrescentar sintomas, exames, probabilidades ou condutas. Assim
o rastro é a fonte de verdade, e a etapa final fica protegida contra alucinação.
"""

from dataclasses import dataclass
from enum import StrEnum

from arbomas.agents.bayesian import BayesianAgent, Posterior
from arbomas.agents.interviewer import InterviewerAgent
from arbomas.agents.neurosymbolic import (
    ActionProposal,
    ActionVerdict,
    HypothesisVerdict,
    NeuroSymbolicAgent,
    Proposal,
    ProtocolSource,
    Verification,
    verify,
)
from arbomas.agents.rules import (
    CONTRAINDICATED_ACTIONS,
    DENGUE_PLAUSIBLE,
    REQUIRED_ACTIONS,
    Conclusion,
    Rule,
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

# Quantos achados, no máximo, o rastro cita como os que mais favorecem a doença líder
TOP_CONTRAST_FINDINGS = 3


class ConflictKind(StrEnum):
    """Tipos de conflito entre agentes que o coordenador resolve e registra."""

    # O LLM propôs como principal uma doença diferente da líder na Rede Bayesiana
    DIAGNOSIS_DISAGREEMENT = "diagnosis_disagreement"
    # Outra doença é a mais provável, mas a dengue não foi excluída e o manejo segue o protocolo dela
    DENGUE_SAFETY = "dengue_safety"


class RecommendationOrigin(StrEnum):
    """De onde veio cada conduta final: do LLM (após aprovação do verificador) ou do protocolo."""

    LLM_VERIFIED = "llm_verified"
    PROTOCOL = "protocol"


@dataclass(frozen=True)
class Conflict:
    """Conflito resolvido, com a descrição em linguagem natural exibida ao usuário e no rastro."""

    kind: ConflictKind
    description: str


@dataclass(frozen=True)
class Recommendation:
    """Conduta final, com a origem e a justificativa (do LLM ou do protocolo)."""

    action: Action
    origin: RecommendationOrigin
    justification: str


@dataclass(frozen=True)
class Decision:
    """Decisão final do sistema: diagnóstico, risco, condutas, condutas a evitar e conflitos."""

    diagnosis: Disease
    posterior: Posterior
    # Grupo de risco da dengue (A a D) pelo protocolo; None quando não há suspeita de dengue
    risk_group: Conclusion | None
    # Dengue não excluída: manejo pelo protocolo da dengue e contraindicações valendo
    manage_as_dengue: bool
    recommendations: list[Recommendation]
    avoid: list[Action]
    conflicts: list[Conflict]


@dataclass(frozen=True)
class CaseReport:
    """Registro completo do caso: o que cada agente produziu, a decisão, o rastro e a explicação.

    Guardar todas as etapas (e não só a decisão) permite auditar o raciocínio na interface e
    avaliar cada agente separadamente no experimento.
    """

    initial: ClinicalData
    anamnesis: AnamnesisResult
    rules: RulesResult
    proposal: Proposal
    verification: Verification
    decision: Decision
    trace: list[str]
    # None quando a explicação em texto não foi pedida (ela custa uma chamada extra ao LLM)
    explanation: str | None


def _ranking(posterior: Posterior) -> list[Disease]:
    """Doenças da mais à menos provável segundo a Rede Bayesiana."""
    return sorted(posterior, key=posterior.__getitem__, reverse=True)


def _percent(probability: float) -> str:
    """Probabilidade formatada como porcentagem inteira (ex.: 0.734 → "73%")."""
    return f"{probability:.0%}"


# --- Decisão: regras determinísticas de resolução de conflitos ------------------------------------


def _dengue_reasons(posterior: Posterior, suspected: bool) -> list[str]:
    """Motivos que mantêm a dengue em aberto: só os que de fato dispararam a regra de segurança."""
    reasons = ["o protocolo classifica o caso como suspeita de dengue"] if suspected else []
    if posterior[Disease.DENGUE] >= DENGUE_PLAUSIBLE:
        reasons.append(f"a Rede Bayesiana ainda dá {_percent(posterior[Disease.DENGUE])} à dengue")
    return reasons


def _conflicts(
    diagnosis: Disease, posterior: Posterior, proposal: Proposal | None, dengue_reasons: list[str]
) -> list[Conflict]:
    """Detecta e descreve os conflitos entre os agentes e como cada um foi resolvido."""
    conflicts = []
    # Hipótese principal do LLM (a primeira, pois ele as lista em ordem decrescente de probabilidade)
    llm_top = proposal.hypotheses[0].disease if proposal and proposal.hypotheses else None
    # Conflito 1: LLM e Rede Bayesiana discordam; prevalece a rede, cujas probabilidades vêm dos achados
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
    # Conflito 2: probabilidade x segurança; o manejo da dengue prevalece enquanto ela não for excluída
    if dengue_reasons and diagnosis is not Disease.DENGUE:
        conflicts.append(
            Conflict(
                ConflictKind.DENGUE_SAFETY,
                f"O diagnóstico mais provável é {DISEASE_LABELS[diagnosis]}, mas a dengue não foi excluída: "
                f"{' e '.join(dengue_reasons)}. Por segurança, o manejo segue o protocolo da dengue.",
            )
        )
    return conflicts


def _llm_justification(proposal: ActionProposal) -> str:
    """Justificativa do LLM, com a regra do protocolo que ele citou como fonte (quando citou)."""
    if proposal.source is ProtocolSource.NONE:
        return proposal.justification
    return f"{proposal.justification} (protocolo: {proposal.source.value})"


def combine_recommendations(
    group: Conclusion | None, verification: Verification | None
) -> list[Recommendation]:
    """Condutas finais: as do LLM aprovadas pelo verificador, completadas pelas do protocolo.

    O LLM contribui com condutas e justificativas, mas o protocolo garante o mínimo: toda conduta
    exigida pelo grupo de risco que o LLM não propôs (ou que foi rejeitada) é acrescentada.
    """
    # Condutas propostas pelo LLM que passaram por todas as checagens do verificador
    accepted = [
        Recommendation(
            verdict.proposal.action, RecommendationOrigin.LLM_VERIFIED, _llm_justification(verdict.proposal)
        )
        for verdict in (verification.recommendations if verification else [])
        if verdict.rejection is None
    ]
    # Condutas exigidas pelo grupo de risco (nenhuma quando não há suspeita de dengue)
    required = REQUIRED_ACTIONS[group] if group is not None else ()
    already = {recommendation.action for recommendation in accepted}
    # "group_b" → "B", para a justificativa legível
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
    """Combina os resultados dos agentes numa decisão única, sempre pelas mesmas regras.

    `proposal` e `verification` aceitam None para que a decisão também funcione sem o LLM
    (no experimento, a configuração "Rede Bayesiana + regras" decide com
    `decide(posterior, rules, None, None)`).
    """
    # Regra 1: o diagnóstico é a doença líder da Rede Bayesiana, não a sugestão do LLM
    diagnosis = _ranking(posterior)[0]
    group = risk_group(rules.conclusions)
    # Regra 2 (segurança acima da probabilidade): dengue suspeita pelo protocolo OU ainda plausível
    # pela rede basta para manejar como dengue
    dengue_reasons = _dengue_reasons(posterior, Conclusion.SUSPECTED_DENGUE in rules.conclusions)
    manage_as_dengue = bool(dengue_reasons)
    # Manejo como dengue implica evitar anti-inflamatórios e ácido acetilsalicílico (risco de sangramento)
    avoid = list(CONTRAINDICATED_ACTIONS[Conclusion.NSAID_CONTRAINDICATED]) if manage_as_dengue else []
    return Decision(
        diagnosis=diagnosis,
        posterior=posterior,
        risk_group=group,
        manage_as_dengue=manage_as_dengue,
        # Regra 3: condutas do LLM verificadas + condutas obrigatórias do protocolo
        recommendations=combine_recommendations(group, verification),
        avoid=avoid,
        conflicts=_conflicts(diagnosis, posterior, proposal, dengue_reasons),
    )


# --- Rastro: fatos em texto, gerados de forma determinística a partir dos resultados dos agentes ---

# Rótulos em português usados nas frases do rastro e na interface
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
    """Lista de achados em português, separada por vírgulas ("nenhum" se vazia)."""
    return ", ".join(FINDING_LABELS[finding] for finding in findings) or "nenhum"


def _or_unknown(value: int | None) -> str:
    """Número do relato em texto, ou "não informado" quando o relato não trouxe o dado."""
    return "não informado" if value is None else str(value)


def _anamnesis_trace(anamnesis: AnamnesisResult) -> list[str]:
    """Resumo da anamnese: quantas perguntas de cada origem, motivo da parada e respostas positivas."""
    counts = {source: sum(q.source is source for q in anamnesis.questions) for source in QuestionSource}
    # Só as origens que de fato geraram perguntas aparecem no resumo
    summary = "; ".join(f"{count} {SOURCE_LABELS[source]}" for source, count in counts.items() if count)
    positives = [q.finding for q in anamnesis.questions if q.answer is True]
    return [
        f"Anamnese: {len(anamnesis.questions)} pergunta(s) ({summary or 'nenhuma'}); "
        f"encerrada porque {STOP_LABELS[anamnesis.stop_reason]}.",
        f"Anamnese — respostas positivas: {_findings_text(positives)}.",
    ]


def _bayes_trace(bayes: BayesianAgent, data: ClinicalData, posterior: Posterior) -> str:
    """Explica a Rede Bayesiana: as duas líderes e os achados que mais favorecem a primeira.

    Usa o contraste por razão de verossimilhança entre a primeira e a segunda colocadas, que é a
    pergunta que um estudante faria: "por que esta doença e não aquela?".
    """
    first, second = _ranking(posterior)[:2]
    # Só pesos positivos (a favor da líder), já ordenados por influência, limitados aos mais fortes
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


def _fired_rule_text(rule: Rule, data: ClinicalData) -> str:
    """Uma regra disparada: nome, descrição e, nas regras da camada 1, os achados que a dispararam."""
    text = f"{rule.name} ({rule.description})"
    return f"{text}, disparada por: {', '.join(rule.evidence(data))}" if rule.evidence else text


def _rules_trace(rules: RulesResult, data: ClinicalData) -> str:
    """Regras do protocolo que dispararam (encadeamento para a frente), com o motivo concreto.

    Sem os achados que dispararam cada regra, o LLM da explicação preenchia a lacuna com outros
    achados do rastro (ex.: atribuía a suspeita de dengue aos achados que a Rede Bayesiana destaca).
    """
    fired = "; ".join(_fired_rule_text(rule, data) for rule in rules.fired_rules)
    return f"Protocolo: {fired or 'nenhuma regra disparada (sem suspeita de dengue)'}."


def _verifier_trace(verification: Verification) -> list[str]:
    """Saldo do verificador neuro-simbólico: afirmações do LLM aceitas, rejeitadas e por quê."""
    # Hipóteses e condutas são tratadas juntas como "afirmações" do LLM sujeitas a verificação
    verdicts: list[HypothesisVerdict | ActionVerdict] = [
        *verification.hypotheses,
        *verification.recommendations,
    ]
    rejected = [verdict.rejection for verdict in verdicts if verdict.rejection is not None]
    accepted_count = len(verdicts) - len(rejected)
    lines = [f"Verificador: {accepted_count} afirmação(ões) do LLM aceitas, {len(rejected)} rejeitadas."]
    # Uma linha por rejeição, com o código da checagem violada (ex.: V1-contraindicacao)
    lines += [f"Verificador — rejeitado ({rejection.check}): {rejection.reason}" for rejection in rejected]
    if verification.dengue_omitted:
        lines.append("Verificador: o LLM omitiu a dengue, embora o protocolo a considere suspeita.")
    return lines


def _decision_trace(decision: Decision) -> list[str]:
    """Conflitos resolvidos, condutas finais (com origem) e condutas a evitar."""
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
    """Monta o rastro completo, na ordem do pipeline: relato, anamnese, rede, protocolo,
    verificador e decisão.

    Cada linha é um fato gerado por código a partir dos resultados dos agentes (nada vem do
    LLM), por isso o rastro é a fonte de verdade da explicação.
    """
    # Achados positivos extraídos do relato inicial (antes de qualquer pergunta)
    reported = [finding for finding, present in initial.findings.items() if present]
    return [
        f"Queixa inicial: {_findings_text(reported)} "
        f"(idade: {_or_unknown(initial.age)}; dias de febre: {_or_unknown(initial.fever_days)}).",
        *_anamnesis_trace(anamnesis),
        _bayes_trace(bayes, anamnesis.data, decision.posterior),
        _rules_trace(rules, anamnesis.data),
        *_verifier_trace(verification),
        *_decision_trace(decision),
    ]


# Prompt da explicação: o LLM só reescreve o rastro em prosa, proibido de acrescentar fatos
# (mitigação de alucinação na etapa final)
EXPLANATION_SYSTEM_PROMPT = """Você explica a conclusão de um sistema educacional de apoio ao diagnóstico
(casos fictícios) para um estudante de medicina. Escreva em português do Brasil, em 2 ou 3 parágrafos curtos:
o diagnóstico mais provável e por quê, a classificação de risco e as condutas, e os conflitos resolvidos.
Use SOMENTE os fatos do rastro abaixo; não acrescente sintomas, exames, probabilidades ou condutas."""


class Coordinator:
    """Orquestra os agentes de um caso, do relato livre ao relatório final.

    Mantém uma única instância de cada agente: o LLM é compartilhado pelo Entrevistador e pelo
    agente neuro-simbólico, e a Rede Bayesiana é construída uma vez (a construção tem custo).
    O agente de regras não precisa de instância: é a função pura `evaluate`.
    """

    def __init__(self, llm: LLM, bayes: BayesianAgent | None = None) -> None:
        self._llm = llm
        # Permite injetar uma rede já construída (ex.: compartilhada no experimento); senão cria uma
        self._bayes = bayes or BayesianAgent()
        self._interviewer = InterviewerAgent(llm)
        self._neurosymbolic = NeuroSymbolicAgent(llm)

    # Expostos para a interface, que conduz a anamnese passo a passo fora de `run`
    @property
    def interviewer(self) -> InterviewerAgent:
        return self._interviewer

    @property
    def bayes(self) -> BayesianAgent:
        return self._bayes

    def run(self, narrative: str, respondent: Respondent, explain: bool = True) -> CaseReport:
        """Pipeline completo e não interativo: extração do relato, anamnese e conclusão."""
        initial = self._interviewer.extract(narrative)
        anamnesis = run_anamnesis(initial, respondent, self._bayes)
        return self.conclude(initial, anamnesis, explain)

    def conclude(self, initial: ClinicalData, anamnesis: AnamnesisResult, explain: bool = True) -> CaseReport:
        """Etapas após a anamnese: protocolo, proposta verificada, decisão e explicação.

        Separada de `run` porque a interface faz a anamnese interativamente e só depois chama esta
        etapa; `run` encadeia as duas (usado nos testes). O experimento em lote não usa esta classe:
        ele chama `run_anamnesis` e `decide` diretamente, para montar cada configuração da ablação.
        """
        data, posterior = anamnesis.data, anamnesis.posterior
        # Agente de regras: classificação de risco pelo protocolo com o caso já completado
        rules = evaluate(data)
        # Agente neuro-simbólico: o LLM propõe hipóteses e condutas...
        proposal = self._neurosymbolic.propose(data)
        # ...e o verificador simbólico as confere contra o caso, a Rede Bayesiana e o protocolo
        verification = verify(proposal, data, posterior, rules.conclusions)
        decision = decide(posterior, rules, proposal, verification)
        trace = build_trace(self._bayes, initial, anamnesis, rules, verification, decision)
        explanation = self._explain(trace) if explain else None
        return CaseReport(initial, anamnesis, rules, proposal, verification, decision, trace, explanation)

    def _explain(self, trace: list[str]) -> str:
        """Pede ao LLM a explicação em prosa, passando apenas o rastro como fonte de fatos."""
        return self._llm.complete(EXPLANATION_SYSTEM_PROMPT, "Rastro:\n" + "\n".join(trace)).strip()

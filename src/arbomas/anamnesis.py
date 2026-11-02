"""Ciclo de anamnese guiada: o protocolo e a Rede Bayesiana decidem juntos o que perguntar.

O QUE ESTE ARQUIVO FAZ
Depois que o entrevistador extrai os achados do relato, o caso ainda está incompleto. Este
arquivo conduz a entrevista que completa a ficha: a cada rodada escolhe UM achado para perguntar,
registra a resposta (sim, não ou não sei) e decide se continua ou para. Cada pergunta entra no
rastro com a sua origem (`QuestionSource`), para a explicação dizer por que ela foi feita.

A ORDEM DAS PERGUNTAS (`next_step`)
A cada rodada a Rede Bayesiana recalcula as probabilidades com tudo o que já se sabe, e as
fontes abaixo são consultadas em ordem; a primeira que tiver pergunta vence:
1. Protocolo: achados que faltam para fechar a classificação de risco da dengue (as pendências do
   agente de regras). Só existem quando há suspeita de dengue, e vêm na ordem que pode agravar o
   grupo: gravidade, alarme, sangramento de pele e condições especiais. No grupo B, só gravidade e
   alarme; no grupo C, só os sinais de gravidade; no grupo D, nada. Ex.: suspeita de dengue no
   grupo A -> "tem dor abdominal intensa e contínua?" (um sinal de alarme levaria o caso para o
   grupo C).
2. Confirmação: o LLM pode ter extraído do relato um sintoma que o paciente não disse, e um achado
   já conhecido nunca é perguntado de novo; sem confirmação, esse erro decidiria o diagnóstico
   sozinho. Por isso confirma-se com o paciente o achado do relato que mais separa as duas doenças
   mais prováveis, desde que pese ao menos 0,5 (`CONFIRMATION_MIN_WEIGHT`, |log10 da razão de
   verossimilhança|, ou seja, um achado cerca de 3 vezes mais provável numa doença do que na
   outra), até 3 confirmações (`MAX_CONFIRMATIONS`), para a entrevista não virar uma repetição do
   relato. Ex.: líderes zika e dengue, e o relato trouxe conjuntivite -> "você está com os olhos
   vermelhos?".
3. Suspeita de dengue: se a Rede Bayesiana dá à dengue 20% ou mais (`DENGUE_PLAUSIBLE`) e o
   protocolo ainda não confirmou a suspeita, pergunta os critérios de suspeita que faltam: primeiro
   a febre (sem ela não há suspeita), depois os achados dos critérios ainda não satisfeitos. É a
   hipótese probabilística disparando a checagem simbólica, para a dengue não ser descartada só
   porque o relato inicial não trazia critérios suficientes. Ex.: rede com 30% de dengue, relato
   com febre e dor no corpo apenas -> pergunta por náusea ou vômito.
4. Parada: a entrevista termina se a doença líder chegou a 90% (`STOP_CONFIDENCE`, motivo
   `CONFIDENT`) ou se a Rede Bayesiana já fez 6 perguntas (`MAX_DIAGNOSTIC_QUESTIONS`, motivo
   `BUDGET_EXHAUSTED`).
5. Rede Bayesiana: o sintoma de maior ganho de informação (`next_question`). Se nenhum sintoma
   restante reduz a incerteza, a entrevista para (motivo `NO_INFORMATIVE_QUESTION`).
Um achado respondido com "não sei" continua desconhecido, mas não é perguntado de novo.

AS FUNÇÕES
- `next_step(caso, perguntas feitas)`: decide só a rodada atual e devolve a próxima pergunta
  (achado e origem) ou o motivo da parada. Não altera nada. O parâmetro `sources` liga só algumas
  fontes, para a ablação: ex.: só a fonte 5 na configuração "só Rede Bayesiana"; sem a fonte 5, a
  Rede Bayesiana sai por inteiro e a entrevista para depois das perguntas do protocolo.
- `record_answer(caso, perguntas, pergunta)`: registra a pergunta no rastro e a resposta no caso,
  devolvendo cópias novas. A resposta substitui o valor anterior; "não sei" deixa o achado
  desconhecido, inclusive quando ele vinha do relato (confirmação).
- `run_anamnesis(caso, respondente, rede)`: repete `next_step` -> resposta -> `record_answer` até
  surgir um motivo de parada. Sempre termina: cada rodada pergunta um achado novo, e o conjunto de
  achados é finito.

O PACIENTE SIMULADO (`GroundTruthPatient`)
Nos experimentos não há uma pessoa para responder. O paciente simulado responde a partir do
gabarito do caso sintético, que contém todos os achados do caso, inclusive os que o relato não
menciona. Um achado que não está no gabarito devolve None, simulando um "não sei". Qualquer
objeto com o método `answer(achado)` pode responder (`Respondent`), o que permite trocar o
respondente nos testes sem mudar o ciclo.

O QUE ELE DEVOLVE (`AnamnesisResult`)
- o caso enriquecido pelas respostas;
- o rastro completo das perguntas, cada uma com origem e resposta;
- as probabilidades finais da Rede Bayesiana;
- o motivo da parada.

QUEM USA ESTE ARQUIVO
- coordinator.py: `run_anamnesis` no pipeline completo;
- experiment.py e figures.py: `run_anamnesis` com `GroundTruthPatient`, com as fontes de cada
  configuração da ablação;
- app.py (interface Streamlit): `next_step` e `record_answer`, uma pergunta por vez, esperando a
  resposta digitada pelo usuário; no modo de demonstração, `run_anamnesis` com o paciente simulado.

POR QUE ESSA ORDEM
Segurança vem antes de eficiência. As três primeiras fontes são "obrigações" (classificar o
risco, não confiar cegamente no LLM, não descartar dengue cedo) e por isso não consomem o
orçamento diagnóstico nem são interrompidas pela confiança da rede. Só depois delas o critério de
parada é consultado, e a pergunta de maior ganho de informação é a busca propriamente
diagnóstica, limitada por `MAX_DIAGNOSTIC_QUESTIONS`. O módulo é puro (sem interface nem LLM):
por isso o mesmo ciclo serve ao experimento em lote e à interface.
"""

from collections.abc import Collection
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Protocol

from arbomas.agents.bayesian import BayesianAgent, Posterior
from arbomas.agents.rules import DENGUE_PLAUSIBLE, Conclusion, evaluate, missing_suspicion_findings
from arbomas.knowledge import ClinicalData, Disease, Finding

# --- Parâmetros do ciclo -------------------------------------------------------------------------
# Orçamento de perguntas escolhidas pela Rede Bayesiana (as de protocolo, confirmação e suspeita
# de dengue não contam): limita o tamanho da entrevista sem cortar perguntas de segurança.
MAX_DIAGNOSTIC_QUESTIONS = 6
# Probabilidade a posteriori da doença líder a partir da qual a rede é considerada confiante.
STOP_CONFIDENCE = 0.9
# Teto de confirmações de achados do relato, para a entrevista não virar uma repetição do relato.
MAX_CONFIRMATIONS = 3
# Peso mínimo (|log10 da razão de verossimilhança|) para um achado extraído ser confirmado
# (0,5 equivale a um achado cerca de 3 vezes mais provável numa hipótese do que na outra).
CONFIRMATION_MIN_WEIGHT = 0.5


class Respondent(Protocol):
    """Quem responde às perguntas da anamnese (interface estrutural, "duck typing").

    Permite trocar o respondente sem mudar o ciclo: no experimento é o paciente simulado
    (`GroundTruthPatient`); nos testes pode ser um dublê qualquer com o método `answer`.
    """

    def answer(self, finding: Finding) -> bool | None:
        """Presença do achado; None quando o paciente não sabe responder."""
        ...


class GroundTruthPatient:
    """Paciente simulado do experimento: responde a partir do gabarito do caso.

    O gabarito contém todos os achados do caso sintético, inclusive os que o relato não menciona;
    achados ausentes do gabarito devolvem None, simulando um "não sei".
    """

    def __init__(self, truth: ClinicalData) -> None:
        self._truth = truth

    def answer(self, finding: Finding) -> bool | None:
        return self._truth.findings.get(finding)


class QuestionSource(StrEnum):
    """Origem de cada pergunta, registrada no rastro para explicar por que ela foi feita."""

    PROTOCOL = "protocol"
    CONFIRMATION = "confirmation"
    DENGUE_SUSPICION = "dengue_suspicion"
    BAYES = "bayes"


# Fontes de pergunta ativas por padrão. Na ablação, retirar um agente desliga as fontes que dependem
# dele: sem a Rede Bayesiana, não há confirmação nem perguntas por ganho de informação, e a suspeita
# de dengue passa a ser checada sempre; sem as regras, não há protocolo nem critérios de suspeita.
ALL_SOURCES = frozenset(QuestionSource)


class StopReason(StrEnum):
    """Motivo do encerramento da anamnese, também reportado no rastro."""

    # A doença líder atingiu `STOP_CONFIDENCE`
    CONFIDENT = "confident"
    # As perguntas da Rede Bayesiana chegaram a `MAX_DIAGNOSTIC_QUESTIONS`
    BUDGET_EXHAUSTED = "budget_exhausted"
    # Nenhum sintoma restante reduz a incerteza (todos já investigados ou com ganho nulo)
    NO_INFORMATIVE_QUESTION = "no_informative_question"


@dataclass(frozen=True)
class Question:
    """Uma rodada da anamnese: o achado perguntado, a origem da pergunta e a resposta obtida."""

    finding: Finding
    source: QuestionSource
    answer: bool | None


@dataclass(frozen=True)
class AnamnesisResult:
    """Resultado da anamnese, entregue ao coordenador para as etapas seguintes.

    `data` é o caso enriquecido pelas respostas, `questions` o rastro completo das perguntas,
    `posterior` a distribuição final da Rede Bayesiana e `stop_reason` o motivo da parada.
    """

    data: ClinicalData
    questions: list[Question]
    posterior: Posterior
    stop_reason: StopReason


def _first_not_asked(findings: list[Finding], asked: Collection[Finding]) -> Finding | None:
    """Primeiro achado da lista ainda não perguntado.

    Necessário porque um "não sei" mantém o achado desconhecido: sem esse filtro, a mesma
    pergunta voltaria em todas as rodadas.
    """
    return next((finding for finding in findings if finding not in asked), None)


def _protocol_question(data: ClinicalData, asked: Collection[Finding]) -> Finding | None:
    """Prioridade 1: achado pendente para o protocolo fechar a classificação de risco da dengue.

    `evaluate` só devolve pendências quando há suspeita de dengue (sinais de gravidade, de alarme,
    sangramento de pele e condições especiais), na ordem em que decidem os grupos D, C e B.
    """
    return _first_not_asked(evaluate(data).pending_findings, asked)


def _confirmation_question(
    data: ClinicalData, posterior: Posterior, asked: list[Question], bayes: BayesianAgent
) -> Finding | None:
    """Achado do relato, ainda não confirmado, de maior peso entre as duas hipóteses líderes.

    Prioridade 2. O LLM pode extrair um sintoma que o paciente não relatou; como achados já
    conhecidos nunca são perguntados de novo, esse erro decidiria o diagnóstico sem chance de
    correção. Por isso o sistema confirma com o paciente só os achados que realmente separam as
    duas doenças mais prováveis (peso pela razão de verossimilhança), até `MAX_CONFIRMATIONS`.
    """
    # Limite de confirmações já atingido: passa a vez para as próximas prioridades
    if sum(question.source is QuestionSource.CONFIRMATION for question in asked) >= MAX_CONFIRMATIONS:
        return None
    asked_findings = {question.finding for question in asked}
    # Todo achado presente que não veio de uma pergunta veio da extração do relato
    unconfirmed = {finding for finding, present in data.findings.items() if present} - asked_findings
    # As duas hipóteses líderes definem o contraste que importa neste momento
    first, second = sorted(posterior, key=posterior.__getitem__, reverse=True)[:2]
    # `contrast` já vem ordenado do achado mais influente ao menos; filtra os não confirmados e pesados
    heavy = [
        finding
        for finding, weight in bayes.contrast(data.findings, first, second)
        if finding in unconfirmed and abs(weight) >= CONFIRMATION_MIN_WEIGHT
    ]
    return heavy[0] if heavy else None


def _suspicion_question(
    data: ClinicalData, posterior: Posterior | None, asked: Collection[Finding]
) -> Finding | None:
    """Prioridade 3: verifica critérios de suspeita de dengue quando a rede a considera plausível.

    Integração neuro-simbólica no sentido probabilístico → simbólico: a probabilidade da Rede
    Bayesiana (≥ `DENGUE_PLAUSIBLE`) dispara a checagem dos critérios do protocolo, para que a
    dengue não seja descartada só porque o relato inicial não trazia critérios suficientes. Sem a
    Rede Bayesiana (`posterior` None, na ablação), os critérios são checados sempre.
    """
    # Nada a verificar se o protocolo já confirmou a suspeita ou se a rede considera dengue improvável
    if Conclusion.SUSPECTED_DENGUE in evaluate(data).conclusions or (
        posterior is not None and posterior[Disease.DENGUE] < DENGUE_PLAUSIBLE
    ):
        return None
    return _first_not_asked(missing_suspicion_findings(data), asked)


def next_step(
    data: ClinicalData,
    asked: list[Question],
    bayes: BayesianAgent,
    max_diagnostic_questions: int = MAX_DIAGNOSTIC_QUESTIONS,
    stop_confidence: float = STOP_CONFIDENCE,
    sources: Collection[QuestionSource] = ALL_SOURCES,
) -> tuple[Finding, QuestionSource] | StopReason:
    """Próxima pergunta (achado e origem) ou o motivo de encerrar a anamnese.

    `sources` limita as fontes de pergunta usadas (ablação). Sem `QuestionSource.BAYES`, a Rede
    Bayesiana fica de fora por inteiro: a entrevista faz só as perguntas das outras fontes e para.

    Função sem efeitos colaterais: recebe o estado (caso e perguntas feitas) e devolve só a decisão
    da rodada. Isso permite que a interface pergunte uma coisa por vez e espere o usuário, enquanto
    `run_anamnesis` executa o mesmo raciocínio em laço.
    """
    asked_findings = {question.finding for question in asked}
    # A posteriori recalculada a cada rodada com todas as evidências conhecidas até agora
    posterior = bayes.posterior(data.findings) if QuestionSource.BAYES in sources else None
    # Prioridades 1 a 3 (segurança), em ordem; a primeira que tiver pergunta vence
    if QuestionSource.PROTOCOL in sources and (finding := _protocol_question(data, asked_findings)):
        return finding, QuestionSource.PROTOCOL
    if (
        QuestionSource.CONFIRMATION in sources
        and posterior is not None
        and (finding := _confirmation_question(data, posterior, asked, bayes))
    ):
        return finding, QuestionSource.CONFIRMATION
    if QuestionSource.DENGUE_SUSPICION in sources and (
        finding := _suspicion_question(data, posterior, asked_findings)
    ):
        return finding, QuestionSource.DENGUE_SUSPICION
    # Sem a Rede Bayesiana não há critério de confiança nem pergunta por ganho de informação
    if posterior is None:
        return StopReason.NO_INFORMATIVE_QUESTION
    # Prioridade 4: critérios de parada, avaliados só depois das obrigações de segurança
    if max(posterior.values()) >= stop_confidence:
        return StopReason.CONFIDENT
    # O orçamento conta apenas perguntas da Rede Bayesiana
    if sum(question.source is QuestionSource.BAYES for question in asked) >= max_diagnostic_questions:
        return StopReason.BUDGET_EXHAUSTED
    # Prioridade 5: sintoma de maior ganho de informação (maior redução esperada de entropia);
    # `skip` evita repetir perguntas respondidas com "não sei"
    bayes_finding = bayes.next_question(data.findings, skip=asked_findings)
    if bayes_finding is None:
        return StopReason.NO_INFORMATIVE_QUESTION
    return bayes_finding, QuestionSource.BAYES


def record_answer(
    data: ClinicalData, asked: list[Question], question: Question
) -> tuple[ClinicalData, list[Question]]:
    """Registra a pergunta no rastro e a resposta no caso.

    "Não sei" deixa o achado desconhecido, inclusive quando ele vinha do relato (confirmação).

    Não altera os objetos recebidos: devolve um novo `ClinicalData` (via `replace`) e uma nova lista
    de perguntas, o que mantém o estado previsível também na interface Streamlit.
    """
    # Remove o valor anterior do achado (por exemplo, o extraído do relato) antes de aplicar a resposta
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
    sources: Collection[QuestionSource] = ALL_SOURCES,
) -> AnamnesisResult:
    """Executa a anamnese completa sem interação humana (experimento e modo de demonstração).

    Repete `next_step` → resposta do `respondent` → `record_answer` até surgir um motivo de parada.
    O laço sempre termina: cada rodada pergunta um achado ainda não perguntado, e o conjunto de
    achados é finito.
    """
    data = initial
    questions: list[Question] = []
    while True:
        step = next_step(data, questions, bayes, max_diagnostic_questions, stop_confidence, sources)
        if isinstance(step, StopReason):
            return AnamnesisResult(data, questions, bayes.posterior(data.findings), step)
        finding, source = step
        data, questions = record_answer(
            data, questions, Question(finding, source, respondent.answer(finding))
        )

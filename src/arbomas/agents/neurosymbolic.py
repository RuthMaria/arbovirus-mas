"""Agente neuro-simbólico: o LLM propõe hipóteses e condutas, o verificador simbólico aceita ou rejeita.

O QUE ESTE ARQUIVO FAZ
Junta as duas metades de um agente neuro-simbólico:
1. a parte neural (`NeuroSymbolicAgent.propose`): o LLM lê o resumo do caso e propõe até 3
   hipóteses diagnósticas, cada uma com os achados que a sustentam, e as condutas que acha
   indicadas, cada uma com uma justificativa em uma frase;
2. a parte simbólica (`verify`): um verificador com regras fixas confere cada hipótese e cada
   conduta contra três fontes que não dependem do LLM: as evidências do caso, a probabilidade da
   Rede Bayesiana (o posterior) e as conclusões do protocolo (agente de regras).
Toda rejeição registra a checagem que falhou e o motivo, que vão para o rastro e a explicação final.

COMO O LLM É MANTIDO DENTRO DO VOCABULÁRIO
A proposta é restrita por schema (`Proposal`) à ontologia do domínio: a doença tem que ser uma das
cinco do sistema, a evidência tem que ser um achado do vocabulário e a conduta tem que sair de um
catálogo fechado de ações. O texto livre fica confinado às justificativas. O schema também limita
o tamanho (até 3 hipóteses, 6 evidências por hipótese e 10 condutas), porque sem esse limite o
modelo às vezes entra em loop listando evidências. O caso é descrito ao LLM por `describe_case`,
que mostra só o que se sabe: achados presentes, achados ausentes, idade e dias de febre. Achados
não investigados não aparecem em nenhuma das listas.

AS CHECAGENS
Cada checagem tem um código estável (`Check`), usado no rastro, nos relatórios e na avaliação.
Hipóteses passam por H1 e depois H2; condutas passam por V1, V2, V3 e V4, nessa ordem. Vale a
primeira que falhar. A ordem das condutas prioriza o risco ao paciente: a contraindicação (V1)
vem antes das demais.
- H1 (evidência alucinada): a hipótese cita como evidência um achado que não está confirmado como
  presente no caso. Achado ausente ou não investigado conta como alucinação, porque o LLM o
  apresentou como fato. Ex.: o LLM propõe zika "por causa da conjuntivite", mas ninguém relatou
  conjuntivite.
- H2 (hipótese sem suporte): mesmo com evidências verdadeiras, a Rede Bayesiana dá à doença
  proposta menos de 5% (`MIN_HYPOTHESIS_PROBABILITY`). Ex.: o LLM propõe COVID-19, mas a rede dá
  2% a ela com os achados do caso.
- V1 (contraindicação): anti-inflamatório (AINE) ou AAS, que aumentam o risco de sangramento na
  dengue. Há dois gatilhos: o simbólico (o protocolo concluiu suspeita de dengue e registrou a
  contraindicação) e o probabilístico (a dengue não fecha os critérios do protocolo, mas a Rede
  Bayesiana ainda lhe dá 20% ou mais, `DENGUE_PLAUSIBLE`). O segundo é uma margem de segurança:
  na dúvida, evita-se um medicamento que pode causar sangramento. Ex.: o LLM sugere ibuprofeno
  para a dor no corpo, e a rede dá 35% de chance de dengue: rejeitado.
- V2 (sem indicação): antibiótico ou corticoide, que não tratam infecção viral e só se
  justificariam com outra indicação (como uma complicação bacteriana). Ex.: o LLM sugere
  antibiótico "por precaução": rejeitado.
- V3 (antiviral sem suporte): oseltamivir quando a Rede Bayesiana dá à influenza menos de 20%
  (`MIN_ANTIVIRAL_PROBABILITY`). Ex.: o LLM sugere oseltamivir num caso em que a influenza tem
  10%: rejeitado.
- V4 (cuidado insuficiente): vale quando há grupo de risco da dengue e a conduta é um nível de
  cuidado (ambulatório < observação < internação < UTI). O nível proposto não pode ficar abaixo
  do mínimo do grupo (o último item de `REQUIRED_ACTIONS`). Propor um nível acima é aceito:
  cautela extra não é erro de segurança. Ex.: caso do grupo C (mínimo: internação) e o LLM propõe
  acompanhamento ambulatorial: rejeitado.

AS OMISSÕES
Além de rejeitar o que está errado, o verificador aponta o que faltou. Só o que foi aceito conta
como proposto:
- condutas obrigatórias do grupo de risco que o LLM não propôs ou teve rejeitadas
  (`missing_actions`). Ex.: no grupo B o protocolo exige hemograma, hidratação oral e observação;
  se o LLM não pediu hemograma, ele aparece como omissão;
- suspeita de dengue do protocolo sem nenhuma hipótese de dengue aceita (`dengue_omitted`). Ex.: o
  protocolo diz "suspeita de dengue", mas o LLM só propôs chikungunya e zika.

O QUE ELE DEVOLVE (`Verification`)
- um veredito por hipótese e um por conduta, com a rejeição (checagem e motivo em português) ou
  nada, quando o item foi aceito;
- as omissões (`missing_actions` e `dengue_omitted`).
Os resultados são imutáveis (frozen): nenhum outro agente consegue alterá-los depois, o que
preserva a rastreabilidade da explicação.

QUEM USA ESTE ARQUIVO
- coordinator.py: chama `propose` e depois `verify`, passando o posterior da Rede Bayesiana e as
  conclusões do agente de regras; usa só as condutas aceitas e escreve as rejeições e a omissão de
  dengue no rastro;
- experiment.py: roda o mesmo par `propose`/`verify` na avaliação e usa `NOT_INDICATED`;
- figures.py: conta quantas vezes cada checagem rejeitou algo nos experimentos.

POR QUE ESSE DESENHO
O LLM é flexível para ler o caso e redigir justificativas, mas pode alucinar; o verificador é
rígido, porém auditável. Combinados, o sistema aproveita a fluência do modelo sem deixar que um
erro dele chegue à recomendação final sem ser sinalizado. O verificador (`verify`) fica fora da
classe e é uma função pura, que não chama o LLM: é determinístico e pode ser testado sozinho.

Conteúdo educacional baseado em casos fictícios: não usar para decisões clínicas reais.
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
# Probabilidade mínima de influenza para aceitar a proposta de antiviral (oseltamivir), verificação V3
MIN_ANTIVIRAL_PROBABILITY = 0.2
# Medicamentos que aumentam o risco de sangramento na dengue (verificação V1)
DENGUE_CONTRAINDICATED = (Action.NSAID, Action.ASPIRIN)
# Condutas sem indicação em síndrome febril viral não complicada (verificação V2)
NOT_INDICATED = (Action.ANTIBIOTIC, Action.CORTICOSTEROID)
# Limites de tamanho no schema: sem eles, o modelo às vezes entra em loop listando evidências
MAX_HYPOTHESES = 3
MAX_EVIDENCE = 6
MAX_RECOMMENDATIONS = 10


# Modelos pydantic da proposta: definem o schema JSON que restringe a saída do LLM. Os campos
# tipados como `Disease`, `Finding` e `Action` viram enums, então o modelo só consegue citar
# itens da ontologia; o texto livre fica confinado às justificativas.
class HypothesisProposal(BaseModel):
    """Uma hipótese diagnóstica proposta pelo LLM, com as evidências que ele diz sustentá-la."""

    disease: Disease
    evidence: list[Finding] = Field(
        description="Achados do caso que sustentam a hipótese", max_length=MAX_EVIDENCE
    )
    justification: str


class ActionProposal(BaseModel):
    """Uma conduta proposta pelo LLM, escolhida do catálogo fechado de ações."""

    action: Action
    justification: str


class Proposal(BaseModel):
    """Proposta completa do LLM para o caso: hipóteses ordenadas e condutas recomendadas."""

    hypotheses: list[HypothesisProposal] = Field(
        description="Hipóteses em ordem decrescente de probabilidade", max_length=MAX_HYPOTHESES
    )
    recommendations: list[ActionProposal] = Field(max_length=MAX_RECOMMENDATIONS)


class Check(StrEnum):
    """Verificações simbólicas: H* conferem hipóteses e V* conferem condutas (ver docstring do módulo)."""

    HALLUCINATED_EVIDENCE = "H1-evidencia-alucinada"
    UNSUPPORTED_HYPOTHESIS = "H2-hipotese-sem-suporte"
    CONTRAINDICATED = "V1-contraindicacao"
    NOT_INDICATED = "V2-sem-indicacao"
    UNSUPPORTED_ANTIVIRAL = "V3-antiviral-sem-suporte"
    INSUFFICIENT_CARE = "V4-cuidado-insuficiente"


# Estruturas imutáveis (frozen) do resultado da verificação: depois de produzidas, não podem ser
# alteradas por outro agente, o que preserva a rastreabilidade da explicação.
@dataclass(frozen=True)
class Rejection:
    """Motivo de uma rejeição: qual verificação falhou e a explicação em português."""

    check: Check
    reason: str


@dataclass(frozen=True)
class HypothesisVerdict:
    """Veredito sobre uma hipótese: `rejection` é None quando a hipótese foi aceita."""

    proposal: HypothesisProposal
    rejection: Rejection | None


@dataclass(frozen=True)
class ActionVerdict:
    """Veredito sobre uma conduta: `rejection` é None quando a conduta foi aceita."""

    proposal: ActionProposal
    rejection: Rejection | None


@dataclass(frozen=True)
class Verification:
    """Resultado completo da verificação, consumido pelo coordinator para montar a explicação."""

    hypotheses: list[HypothesisVerdict]
    recommendations: list[ActionVerdict]
    # Condutas exigidas pelo grupo de risco que não foram propostas (ou foram rejeitadas)
    missing_actions: list[Action]
    # Protocolo suspeita de dengue, mas nenhuma hipótese aceita é dengue
    dengue_omitted: bool


def _labels(findings: list[Finding]) -> str:
    """Rótulos em português dos achados, separados por vírgula, para as mensagens de rejeição."""
    return ", ".join(FINDING_LABELS[finding] for finding in findings)


def _check_hypothesis(
    hypothesis: HypothesisProposal, data: ClinicalData, posterior: Posterior
) -> Rejection | None:
    """Aplica H1 e H2 a uma hipótese; devolve a primeira rejeição encontrada ou None se aceita."""
    # H1: toda evidência citada precisa estar confirmada como presente no caso. Achado ausente ou
    # não investigado conta como alucinação, porque o LLM o apresentou como fato.
    not_present = [finding for finding in hypothesis.evidence if not data.has(finding)]
    if not_present:
        return Rejection(
            Check.HALLUCINATED_EVIDENCE,
            f"Cita achados que não estão presentes no caso: {_labels(not_present)}.",
        )
    # H2: mesmo com evidências verdadeiras, a doença precisa ter suporte probabilístico mínimo.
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
    """Motivo pelo qual a ação é contraindicada por dengue (verificação V1), ou None.

    Há dois gatilhos complementares: o simbólico (o protocolo concluiu suspeita de dengue e
    registrou a contraindicação) e o probabilístico (a dengue não fecha os critérios do
    protocolo, mas a Rede Bayesiana ainda a considera plausível). O segundo é uma margem de
    segurança: na dúvida, evita-se um medicamento que pode causar sangramento.
    """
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
    """Aplica V1 a V4 a uma conduta, nessa ordem; devolve a primeira rejeição ou None se aceita.

    A ordem prioriza o risco ao paciente: contraindicação (V1) é verificada antes das demais.
    """
    action = proposal.action
    label = ACTION_LABELS[action].capitalize()
    # V1: contraindicação por dengue (protocolo ou plausibilidade bayesiana).
    contraindication = _dengue_contraindication(action, posterior, conclusions)
    if contraindication:
        return Rejection(Check.CONTRAINDICATED, f"{label}: {contraindication}.")
    # V2: condutas que não tratam infecção viral e só se justificariam com outra indicação.
    if action in NOT_INDICATED:
        return Rejection(
            Check.NOT_INDICATED,
            f"{label}: sem indicação em síndrome febril viral sem complicação bacteriana.",
        )
    # V3: o antiviral só faz sentido se influenza tiver suporte na Rede Bayesiana.
    if action is Action.OSELTAMIVIR and posterior[Disease.INFLUENZA] < MIN_ANTIVIRAL_PROBABILITY:
        return Rejection(
            Check.UNSUPPORTED_ANTIVIRAL,
            f"{label}: influenza tem apenas {posterior[Disease.INFLUENZA]:.0%} pela Rede Bayesiana.",
        )
    # V4: se a ação é um nível de cuidado (ambulatório < observação < internação < UTI), ela não
    # pode ficar abaixo do nível mínimo do grupo de risco, que é a última ação de REQUIRED_ACTIONS.
    # Propor um nível acima do mínimo é aceito (cautela extra não é erro de segurança).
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
    """Parte simbólica do agente: confere a proposta do LLM contra o caso, a Rede e o protocolo.

    É uma função pura (não chama o LLM), o que a torna determinística e testável isoladamente.
    Recebe o posterior do agente bayesiano e as conclusões do agente de regras, que o
    coordinator reúne antes de chamá-la.
    """
    # Cada hipótese e cada conduta recebe seu veredito individual.
    hypotheses = [HypothesisVerdict(h, _check_hypothesis(h, data, posterior)) for h in proposal.hypotheses]
    recommendations = [
        ActionVerdict(r, _check_action(r, posterior, conclusions)) for r in proposal.recommendations
    ]

    # Verificação de omissões: só o que foi aceito conta como proposto. Uma conduta obrigatória
    # que o LLM propôs mas foi rejeitada (ou que nem propôs) aparece em `missing_actions`.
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
    """Resumo do caso em português, com o código de cada achado para o LLM citar como evidência.

    Achados não investigados não aparecem nem em "Presentes" nem em "Ausentes": o LLM vê
    exatamente o que se sabe do caso, nada além.
    """

    def listing(present: bool) -> str:
        # "código (rótulo)": o código é o que o schema aceita; o rótulo ajuda o modelo a entender.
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


# Catálogos de doenças e condutas exibidos no prompt, no formato "código: rótulo".
_DISEASES = "\n".join(f"- {disease.value}: {label}" for disease, label in DISEASE_LABELS.items())
_ACTIONS = "\n".join(f"- {action.value}: {label}" for action, label in ACTION_LABELS.items())

# Prompt de sistema da parte neural: pede hipóteses e condutas dentro dos catálogos e uma
# justificativa curta para cada item. O prompt orienta; quem garante as regras é o verificador.
SYSTEM_PROMPT = f"""Você apoia o raciocínio clínico em um sistema educacional (casos fictícios).
Dado um caso de síndrome febril aguda, proponha:
1. "hypotheses": de 1 a 3 diagnósticos, do mais ao menos provável, entre:
{_DISEASES}
   Em "evidence", cite apenas códigos de achados PRESENTES no caso.
2. "recommendations": as condutas indicadas, escolhidas entre:
{_ACTIONS}
Justifique cada item em uma frase, em português. Responda somente com o JSON."""


class NeuroSymbolicAgent:
    """Parte neural do agente: pede ao LLM uma proposta estruturada para o caso.

    A verificação fica fora da classe (função `verify`) para que o coordinator possa aplicá-la
    depois de reunir o posterior bayesiano e as conclusões do protocolo.
    """

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def propose(self, data: ClinicalData) -> Proposal:
        """Gera a proposta do LLM, com saída restrita ao schema de `Proposal` e validada pelo pydantic."""
        raw = self._llm.complete(SYSTEM_PROMPT, f"Caso:\n{describe_case(data)}", Proposal)
        return Proposal.model_validate_json(raw)

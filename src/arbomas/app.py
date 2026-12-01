"""Interface Streamlit do FebriMAS: a tela em que o usuário atende um caso e vê os agentes trabalhando.

O QUE ESTE ARQUIVO FAZ
Mostra o sistema em funcionamento numa página web local. O usuário descreve a queixa do paciente
em linguagem livre, responde à anamnese em forma de chat e, no fim, recebe a conclusão do
coordenador com diagnóstico, risco, condutas, conflitos resolvidos e rastro. Ao lado do chat, um
gráfico mostra as probabilidades da Rede Bayesiana mudando a cada resposta.

COMO RODAR
Na raiz do projeto, com o Ollama ligado (o LLM roda localmente):
    streamlit run src/arbomas/app.py

AS FASES DA TELA
Modelo de execução do Streamlit: a cada interação (clique, texto enviado) o script inteiro é
executado de novo, de cima a baixo. Por isso o estado da conversa fica em `st.session_state`,
que sobrevive entre execuções, e a tela é uma máquina de estados simples guardada em
`st.session_state.phase`:
- "input": formulário do relato inicial (pré-preenchido com a narrativa, se um caso de exemplo
  foi escolhido na barra lateral);
- "anamnesis": chat com uma pergunta por vez, decidida por `next_step`, e o gráfico de
  probabilidades à direita;
- "done": conclusão do coordenador, abaixo do chat.
O botão "Novo caso" (`reset`) apaga a conversa e volta para "input", mas preserva as opções da
barra lateral.

O FLUXO DE UM ATENDIMENTO
1. Relato: o usuário digita a queixa (ou escolhe um caso de exemplo) e clica em "Iniciar
   atendimento".
2. Extração (`handle_start`): o Entrevistador (LLM) extrai os achados do relato, e o sistema
   mostra o que entendeu para o usuário conferir. Ex.: "Entendi: febre, dor atrás dos olhos
   (dor retro-orbital) (idade: 34; febre há 2 dia(s))."
3. Anamnese, de um de dois modos:
   - interativa (`render_current_question`): perguntas escolhidas pelo protocolo e pela Rede
     Bayesiana, cada uma com uma legenda que diz por que foi feita (ex.: "Rede Bayesiana:
     pergunta de maior ganho de informação."). Achados de exame (ex.: prova do laço) são
     respondidos por botões Sim / Não / Não sei, dirigidos ao examinador; sintomas são
     perguntados em linguagem leiga, redigidos pelo LLM, e respondidos em texto livre, que o LLM
     interpreta como sim, não ou "não sei". A interpretação fica visível no chat ("interpretado
     como: Sim") para o usuário perceber um eventual erro do LLM;
   - demonstração (opção "Responder pelo gabarito", só disponível com um caso de exemplo): o
     paciente simulado (`GroundTruthPatient`) responde tudo pelo gabarito via `run_anamnesis`, e
     as perguntas e respostas são reproduzidas no chat, sem esperar pelo usuário.
4. Conclusão (`finish_anamnesis`): quando a anamnese para, a tela monta o `AnamnesisResult` e
   chama `Coordinator.conclude` (protocolo, proposta do LLM, verificação, decisão e explicação).
5. Relatório (`render_report`): exibido na fase "done".

O QUE APARECE NO RELATÓRIO
Na ordem pensada para a leitura, do resumo ao detalhe:
- três métricas: diagnóstico mais provável, probabilidade pela Rede Bayesiana e classificação de
  risco (grupo A a D, ou "Sem suspeita de dengue");
- os conflitos resolvidos pelo coordenador, em destaque;
- a tabela de condutas, com a origem de cada uma (LLM verificado ou protocolo) e a justificativa;
- as condutas a evitar (ex.: anti-inflamatórios quando a dengue não foi excluída);
- a explicação em texto, se pedida na barra lateral, com o aviso de que, em caso de divergência,
  vale o rastro;
- recolhidos: o parecer do verificador para cada hipótese e conduta do LLM (aprovada, ou o código
  e o motivo da rejeição) e o rastro completo dos agentes.
Quando o caso é um exemplo sintético, aparece antes o gabarito (`render_ground_truth`), indicando
se o diagnóstico acertou e qual era o grupo de risco esperado.

QUEM ESTE ARQUIVO USA
- coordinator.py: `Coordinator` (criado uma única vez com `st.cache_resource`, junto da Rede
  Bayesiana) e `CaseReport`;
- anamnesis.py: `next_step` e `record_answer` para a anamnese passo a passo, e `run_anamnesis`
  no modo de demonstração;
- cases.py: os casos sintéticos do seletor de exemplos.

POR QUE A INTERFACE NÃO DECIDE NADA CLÍNICO
A interface só cuida de exibir e coletar respostas. Ela reutiliza `next_step`/`record_answer` da
anamnese (as mesmas funções que `run_anamnesis` usa no experimento) e `Coordinator.conclude`, que
chama o mesmo `decide` do experimento. Assim, o que a banca vê na tela é o mesmo raciocínio que
foi avaliado nos experimentos.
"""

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

# Ao abrir a página, a tela ficaria vazia até o script desenhar o primeiro elemento (na primeira
# execução do servidor, importar o pgmpy, o pandas e o altair leva alguns segundos). Por isso a
# configuração da página e um aviso de carregamento vêm antes dessas importações. O aviso só é
# mostrado na primeira execução de cada sessão (ainda sem "phase"), para não aparecer a cada clique,
# e é apagado ao final de `main()`.
st.set_page_config(page_title="FebriMAS", page_icon="🦟", layout="wide")
loading = st.empty()
if "phase" not in st.session_state:
    loading.info("Carregando o FebriMAS...", icon=":material/hourglass_top:")

import altair as alt
import pandas as pd

from arbomas.agents.bayesian import Posterior
from arbomas.anamnesis import (
    AnamnesisResult,
    GroundTruthPatient,
    Question,
    QuestionSource,
    StopReason,
    next_step,
    record_answer,
    run_anamnesis,
)
from arbomas.cases import DEFAULT_OUTPUT, SyntheticCase, load_cases
from arbomas.coordinator import ORIGIN_LABELS, CaseReport, Coordinator
from arbomas.knowledge import (
    ACTION_LABELS,
    DISEASE_LABELS,
    EXAM_FINDINGS,
    FINDING_LABELS,
    ClinicalData,
    Disease,
    Finding,
)
from arbomas.llm import OllamaLLM

# --- Constantes de apresentação ---------------------------------------------------------------------
# Gráfico: a doença líder em azul de destaque; as demais em cinza neutro, como contexto
ACCENT_COLOR = "#2a78d6"
CONTEXT_COLOR = "#a3a29c"
# Cor do rótulo de valor ao lado da barra: branco no tema escuro; no claro, o cinza dos eixos do Streamlit
LABEL_COLORS = {"dark": "#ffffff", "light": "#808495"}
AXIS_TICKS = [0, 0.25, 0.5, 0.75, 1]
# Respostas possíveis às perguntas: sim, não e "não sei" (None mantém o achado desconhecido)
ANSWER_LABELS = {True: "Sim", False: "Não", None: "Não sei"}
# Legenda exibida sob cada pergunta, explicando ao usuário por que ela está sendo feita
SOURCE_CAPTIONS = {
    QuestionSource.PROTOCOL: "Protocolo: achado necessário para a classificação de risco da dengue.",
    QuestionSource.CONFIRMATION: (
        "Confirmação: achado extraído do relato que pesa muito no diagnóstico (Rede Bayesiana)."
    ),
    QuestionSource.DENGUE_SUSPICION: (
        "Protocolo: dengue plausível pela Rede Bayesiana; verificando critérios de suspeita."
    ),
    QuestionSource.BAYES: "Rede Bayesiana: pergunta de maior ganho de informação.",
}
GROUP_LABELS = {"group_a": "Grupo A", "group_b": "Grupo B", "group_c": "Grupo C", "group_d": "Grupo D"}


@dataclass
class Message:
    """Mensagem do chat: papel ("user" ou "assistant"), texto e legenda opcional (origem)."""

    role: str
    text: str
    caption: str = ""


# --- Recursos compartilhados ------------------------------------------------------------------------
# `st.cache_resource` cria o objeto uma única vez por processo e o reutiliza em todas as execuções
# do script (e entre sessões), evitando reconstruir a Rede Bayesiana e reler os casos a cada clique.


@st.cache_resource
def get_coordinator() -> Coordinator:
    """Coordenador único da aplicação, com o LLM local via Ollama."""
    return Coordinator(OllamaLLM())


@st.cache_resource
def get_cases() -> dict[str, SyntheticCase]:
    """Casos sintéticos gerados pelo projeto, indexados pelo identificador, para o seletor de exemplos."""
    return {case.case_id: case for case in load_cases(Path(DEFAULT_OUTPUT))}


def reset() -> None:
    """Começa um novo caso: apaga o estado da conversa, mas preserva as opções da barra lateral."""
    for key in list(st.session_state):
        if key not in ("case_id", "auto_answer", "explain"):
            del st.session_state[key]
    st.session_state.phase = "input"


def posterior_chart(posterior: Posterior) -> alt.LayerChart:
    """Gráfico de barras horizontais com a probabilidade de cada doença pela Rede Bayesiana.

    Só a doença líder recebe cor de destaque e rótulo de porcentagem, para o olhar ir direto a
    ela; as demais ficam em cinza como contexto. A ordem das doenças é fixa (a do enum `Disease`)
    para as barras não trocarem de lugar a cada resposta, o que facilita ver a evolução.
    """
    leader = max(posterior, key=posterior.__getitem__)
    # Uma linha por doença; "leader" controla a cor e "label" só é preenchido para a líder
    rows = [
        {
            "disease": DISEASE_LABELS[disease],
            "probability": probability,
            "label": f"{probability:.0%}" if disease is leader else "",
            "leader": disease is leader,
        }
        for disease, probability in posterior.items()
    ]
    order = [DISEASE_LABELS[disease] for disease in Disease]
    # Codificação comum às duas camadas: doença no eixo Y, probabilidade (0 a 100%) no eixo X e o
    # tooltip com a probabilidade exata (nas duas camadas; sem ele, o rótulo de texto mostraria o
    # tooltip padrão do Streamlit, com os nomes internos das colunas)
    base = alt.Chart(pd.DataFrame(rows)).encode(
        y=alt.Y("disease:N", sort=order, title=None),
        x=alt.X(
            "probability:Q",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format="%", grid=False, values=AXIS_TICKS),
            title=None,
        ),
        tooltip=[
            alt.Tooltip("disease:N", title="doença"),
            alt.Tooltip("probability:Q", title="probabilidade", format=".1%"),
        ],
    )
    # Camada 1: barras
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.condition("datum.leader", alt.value(ACCENT_COLOR), alt.value(CONTEXT_COLOR)),
    )
    # Camada 2: texto ao lado da barra, com cor escolhida pelo tema ativo para manter a legibilidade
    label_color = LABEL_COLORS["dark" if st.context.theme.type == "dark" else "light"]
    labels = base.mark_text(align="left", dx=6, fontWeight="bold", color=label_color).encode(text="label:N")
    chart: alt.LayerChart = (bars + labels).properties(height=190)
    return chart


def question_text(finding: Finding, source: QuestionSource) -> str:
    """Texto da pergunta: achados de exame vão ao examinador; sintomas, ao paciente (via LLM).

    Achados de exame (ex.: leucopenia, prova do laço positiva) não podem ser respondidos pelo
    paciente, então recebem um texto fixo dirigido a quem examina. Para sintomas, o LLM formula
    uma pergunta em linguagem leiga; o texto fica em cache na sessão porque o Streamlit reexecuta
    o script a cada interação e, sem o cache, o LLM seria chamado de novo (e poderia mudar o texto).
    """
    if finding in EXAM_FINDINGS:
        return f"Pergunta ao examinador: o paciente apresenta {FINDING_LABELS[finding]}?"
    cached: dict[Finding, str] = st.session_state.setdefault("question_texts", {})
    if finding not in cached:
        with st.spinner("O entrevistador está formulando a pergunta..."):
            cached[finding] = get_coordinator().interviewer.formulate_question(finding)
    return cached[finding]


def template_question(finding: Finding) -> str:
    """Pergunta em formato fixo, usada no modo de demonstração (sem chamar o LLM para formular).

    O prefixo diz a quem a pergunta é dirigida, para não parecer que é o paciente quem pergunta.
    """
    recipient = "examinador" if finding in EXAM_FINDINGS else "paciente"
    return f"Pergunta ao {recipient}: {FINDING_LABELS[finding]}?"


def finish_anamnesis(stop_reason: StopReason) -> None:
    """Encerra a anamnese e roda as etapas finais do coordenador (protocolo, verificação, decisão).

    Monta o `AnamnesisResult` a partir do estado da sessão, já que na interface a anamnese foi
    conduzida passo a passo, e não por `run_anamnesis`.
    """
    coordinator = get_coordinator()
    data: ClinicalData = st.session_state.data
    anamnesis = AnamnesisResult(
        data, st.session_state.questions, coordinator.bayes.posterior(data.findings), stop_reason
    )
    with st.spinner(
        "Classificando o risco, verificando a proposta do LLM e decidindo (pode levar alguns minutos)..."
    ):
        st.session_state.report = coordinator.conclude(
            st.session_state.initial, anamnesis, explain=st.session_state.explain
        )
    st.session_state.phase = "done"


def answer_current(finding: Finding, source: QuestionSource, answer: bool | None, text: str) -> None:
    """Registra a resposta do usuário no chat e no caso clínico (via `record_answer` da anamnese)."""
    st.session_state.messages.append(Message("user", text))
    st.session_state.data, st.session_state.questions = record_answer(
        st.session_state.data, st.session_state.questions, Question(finding, source, answer)
    )


def handle_start(narrative: str) -> None:
    """Inicia o atendimento a partir do relato livre.

    O Entrevistador (LLM) extrai os achados do relato, e o sistema mostra o que entendeu para o
    usuário conferir. Depois, ou a anamnese segue de forma interativa (fase "anamnesis"), ou, no
    modo de demonstração, é respondida inteira pelo gabarito e vai direto à conclusão.
    """
    coordinator = get_coordinator()
    with st.spinner("O entrevistador está lendo o relato..."):
        initial = coordinator.interviewer.extract(narrative)
    # `initial` guarda o relato original (para o rastro); `data` evolui com as respostas
    st.session_state.initial = initial
    st.session_state.data = initial
    st.session_state.questions = []
    reported = [FINDING_LABELS[finding] for finding, present in initial.findings.items() if present]
    st.session_state.messages = [
        Message("user", narrative),
        Message(
            "assistant",
            f"Entendi: {', '.join(reported) or 'nenhum sintoma reconhecido'} "
            f"(idade: {'não informada' if initial.age is None else initial.age}; "
            f"febre há {'?' if initial.fever_days is None else initial.fever_days} dia(s)).",
            "Entrevistador (LLM): extração restrita ao vocabulário de sintomas.",
        ),
    ]
    case: SyntheticCase | None = get_cases().get(st.session_state.case_id)
    # O gabarito comparado na conclusão é o do caso escolhido agora, mesmo que a barra lateral mude depois
    st.session_state.started_case = case
    # Modo de demonstração: o paciente simulado responde tudo; as perguntas e respostas são
    # reproduzidas no chat para o usuário acompanhar o raciocínio
    if st.session_state.auto_answer and case is not None:
        anamnesis = run_anamnesis(initial, GroundTruthPatient(case.data), coordinator.bayes)
        for question in anamnesis.questions:
            st.session_state.messages.append(
                Message("assistant", template_question(question.finding), SOURCE_CAPTIONS[question.source])
            )
            st.session_state.messages.append(Message("user", ANSWER_LABELS[question.answer]))
        st.session_state.data, st.session_state.questions = anamnesis.data, anamnesis.questions
        finish_anamnesis(anamnesis.stop_reason)
    else:
        st.session_state.phase = "anamnesis"


def render_chat() -> None:
    """Redesenha todo o histórico do chat (necessário porque o script é reexecutado a cada interação)."""
    for message in st.session_state.messages:
        with st.chat_message(message.role):
            st.write(message.text)
            if message.caption:
                st.caption(message.caption)


def render_current_question() -> None:
    """Mostra a pergunta da rodada atual e coleta a resposta.

    A pergunta é decidida por `next_step`, o mesmo usado no experimento. Achados de exame são
    respondidos por botões (Sim / Não / Não sei); sintomas, por texto livre que o LLM interpreta
    como sim, não ou "não sei". Após cada resposta, `st.rerun()` recomeça o script para exibir a
    pergunta seguinte.
    """
    coordinator = get_coordinator()
    step = next_step(st.session_state.data, st.session_state.questions, coordinator.bayes)
    # Critério de parada atingido: conclui o caso e reexecuta para exibir a fase "done"
    if isinstance(step, StopReason):
        finish_anamnesis(step)
        st.rerun()
    finding, source = step
    text = question_text(finding, source)
    with st.chat_message("assistant"):
        st.write(text)
        st.caption(SOURCE_CAPTIONS[source])
        # Achado de exame: três botões; a chave inclui o achado para não colidir entre perguntas
        if finding in EXAM_FINDINGS:
            columns = st.columns(3)
            for column, answer in zip(columns, (True, False, None), strict=True):
                if column.button(ANSWER_LABELS[answer], key=f"{finding}-{answer}", width="stretch"):
                    # A pergunta só entra no histórico depois de respondida, para não duplicar no rerun
                    st.session_state.messages.append(Message("assistant", text, SOURCE_CAPTIONS[source]))
                    answer_current(finding, source, answer, ANSWER_LABELS[answer])
                    st.rerun()
    # Sintoma: resposta em linguagem natural, convertida pelo LLM; a interpretação fica visível
    # no chat para o usuário perceber (e corrigir num novo caso) um eventual erro do LLM
    if finding not in EXAM_FINDINGS and (reply := st.chat_input("Resposta do paciente")):
        with st.spinner("O entrevistador está interpretando a resposta..."):
            answer = coordinator.interviewer.interpret_answer(finding, text, reply)
        st.session_state.messages.append(Message("assistant", text, SOURCE_CAPTIONS[source]))
        answer_current(finding, source, answer, f"{reply}  \n_(interpretado como: {ANSWER_LABELS[answer]})_")
        st.rerun()


def render_report(report: CaseReport) -> None:
    """Exibe a conclusão do coordenador, do resumo ao detalhe.

    Ordem pensada para a leitura: métricas principais, conflitos resolvidos, condutas (com a
    origem de cada uma), explicação em texto e, recolhidos, o parecer do verificador e o rastro.
    """
    decision = report.decision
    group = (
        GROUP_LABELS.get(decision.risk_group.value, "—") if decision.risk_group else "Sem suspeita de dengue"
    )
    # Resumo em três métricas lado a lado
    first, second, third = st.columns(3)
    first.metric("Diagnóstico mais provável", DISEASE_LABELS[decision.diagnosis])
    second.metric("Probabilidade (Rede Bayesiana)", f"{decision.posterior[decision.diagnosis]:.0%}")
    third.metric("Classificação de risco", group)

    # Conflitos entre agentes, em destaque, para deixar claro qual regra de resolução foi aplicada
    for conflict in decision.conflicts:
        st.warning(conflict.description, icon="⚖️")

    st.subheader("Condutas")
    st.table(
        [
            {
                "Conduta": ACTION_LABELS[rec.action],
                "Origem": ORIGIN_LABELS[rec.origin],
                "Justificativa": rec.justification,
            }
            for rec in decision.recommendations
        ]
    )
    # Contraindicações (ex.: anti-inflamatórios quando a dengue não foi excluída)
    if decision.avoid:
        st.error("Evitar: " + "; ".join(ACTION_LABELS[action] for action in decision.avoid), icon="⛔")

    # A explicação é opcional e sempre subordinada ao rastro, que é a fonte de verdade
    if report.explanation:
        st.subheader("Explicação")
        st.write(report.explanation)
        st.caption("Texto redigido pelo LLM a partir do rastro; em caso de divergência, vale o rastro.")

    # Parecer do verificador neuro-simbólico para cada hipótese e conduta propostas pelo LLM
    with st.expander("Verificador neuro-simbólico: o que o LLM propôs"):
        for verdict in report.verification.hypotheses:
            status = (
                "✅"
                if verdict.rejection is None
                else f"❌ {verdict.rejection.check}: {verdict.rejection.reason}"
            )
            st.markdown(f"**Hipótese {DISEASE_LABELS[verdict.proposal.disease]}** — {status}")
        for action_verdict in report.verification.recommendations:
            rejection = action_verdict.rejection
            status = "✅" if rejection is None else f"❌ {rejection.check}: {rejection.reason}"
            st.markdown(f"**{ACTION_LABELS[action_verdict.proposal.action].capitalize()}** — {status}")

    # Rastro: a sequência de fatos produzida pelos agentes, para auditoria do raciocínio
    with st.expander("Rastro completo dos agentes"):
        for line in report.trace:
            st.markdown(f"- {line}")


def render_ground_truth(case: SyntheticCase, report: CaseReport) -> None:
    """Compara a conclusão com o gabarito do caso sintético (uso didático: acertou ou não)."""
    expected = (
        GROUP_LABELS[case.expected_group.value] if case.expected_group else "não se aplica (não é dengue)"
    )
    hit = "✅" if report.decision.diagnosis is case.disease else "❌"
    st.info(
        f"Gabarito do caso {case.case_id}: {DISEASE_LABELS[case.disease]} {hit}"
        f" · grupo de risco da dengue: {expected}"
    )


def render_sidebar(cases: dict[str, SyntheticCase]) -> None:
    """Barra lateral: aviso de uso educacional, seleção de caso de exemplo e opções de execução.

    Os widgets usam `key`, então os valores escolhidos ficam em `st.session_state` com esses nomes
    (`case_id`, `auto_answer`, `explain`) e são lidos pelo restante da interface.
    """
    with st.sidebar:
        st.title("FebriMAS")
        st.caption(
            "Sistema multiagente híbrido para apoio educacional ao diagnóstico de síndromes febris agudas. "
            "Casos fictícios: não usar para decisões clínicas reais."
        )
        # Opção vazia ("") significa relato livre digitado pelo usuário
        st.selectbox(
            "Caso de exemplo", ["", *cases], key="case_id", format_func=lambda c: c or "Relato livre"
        )
        # O modo de demonstração só faz sentido com um caso que tenha gabarito
        st.checkbox(
            "Responder pelo gabarito (demonstração)",
            key="auto_answer",
            disabled=not st.session_state.case_id,
            help="O paciente simulado responde a anamnese a partir do gabarito do caso.",
        )
        st.checkbox("Gerar explicação em texto (LLM, ~1 min)", key="explain", value=True)
        st.button("Novo caso", on_click=reset, width="stretch")


def main() -> None:
    """Ponto de entrada: desenha a tela conforme a fase atual da máquina de estados."""
    st.session_state.setdefault("phase", "input")
    cases = get_cases()
    render_sidebar(cases)
    case = cases.get(st.session_state.case_id)

    # Fase "input": relato inicial (pré-preenchido com a narrativa do caso de exemplo, se houver)
    if st.session_state.phase == "input":
        st.header("Relato do paciente")
        narrative = st.text_area(
            "Descreva a queixa em linguagem livre", value=case.narrative if case else "", height=140
        )
        if st.button("Iniciar atendimento", type="primary", disabled=not narrative.strip()):
            handle_start(narrative)
            st.rerun()
        return

    # Fases "anamnesis" e "done": chat à esquerda e probabilidades atualizadas à direita
    chat_column, side_column = st.columns([3, 2], gap="large")
    with side_column:
        st.subheader("Probabilidades (Rede Bayesiana)")
        # A posteriori recalculada com os achados atuais, para mostrar o efeito de cada resposta
        data: ClinicalData = st.session_state.data
        st.altair_chart(posterior_chart(get_coordinator().bayes.posterior(data.findings)), width="stretch")
        st.caption(f"{len(st.session_state.questions)} pergunta(s) feita(s) na anamnese.")
    with chat_column:
        st.subheader("Anamnese")
        render_chat()
        if st.session_state.phase == "anamnesis":
            render_current_question()

    # Fase "done": conclusão abaixo do chat (com o gabarito, quando o caso é sintético)
    if st.session_state.phase == "done":
        st.divider()
        st.header("Conclusão")
        started_case: SyntheticCase | None = st.session_state.started_case
        if started_case is not None:
            render_ground_truth(started_case, st.session_state.report)
        render_report(st.session_state.report)


# O Streamlit executa o arquivo como script, então `main()` é chamado no nível do módulo
main()
loading.empty()

"""Interface Streamlit do ArboMAS.

Uso: streamlit run src/arbomas/app.py

Fluxo: relato livre → anamnese em forma de chat (perguntas escolhidas pelo protocolo e pela
Rede Bayesiana, formuladas e interpretadas pelo LLM) → conclusão com diagnóstico, risco,
condutas, conflitos resolvidos e rastro. No modo de demonstração, um caso sintético é
respondido automaticamente pelo gabarito, sem esperar pelo usuário.
"""

from dataclasses import dataclass
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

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

ACCENT_COLOR = "#2a78d6"
CONTEXT_COLOR = "#a3a29c"
# Cor do rótulo de valor ao lado da barra: branco no tema escuro; no claro, o cinza dos eixos do Streamlit
LABEL_COLORS = {"dark": "#ffffff", "light": "#808495"}
AXIS_TICKS = [0, 0.25, 0.5, 0.75, 1]
ANSWER_LABELS = {True: "Sim", False: "Não", None: "Não sei"}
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
    role: str
    text: str
    caption: str = ""


@st.cache_resource
def get_coordinator() -> Coordinator:
    return Coordinator(OllamaLLM())


@st.cache_resource
def get_cases() -> dict[str, SyntheticCase]:
    return {case.case_id: case for case in load_cases(Path(DEFAULT_OUTPUT))}


def reset() -> None:
    for key in list(st.session_state):
        if key not in ("case_id", "auto_answer", "explain"):
            del st.session_state[key]
    st.session_state.phase = "input"


def posterior_chart(posterior: Posterior) -> alt.LayerChart:
    leader = max(posterior, key=posterior.__getitem__)
    rows = [
        {
            "doença": DISEASE_LABELS[disease],
            "probabilidade": probability,
            "rótulo": f"{probability:.0%}" if disease is leader else "",
            "líder": disease is leader,
        }
        for disease, probability in posterior.items()
    ]
    order = [DISEASE_LABELS[disease] for disease in Disease]
    base = alt.Chart(pd.DataFrame(rows)).encode(
        y=alt.Y("doença:N", sort=order, title=None),
        x=alt.X(
            "probabilidade:Q",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format="%", grid=False, values=AXIS_TICKS),
            title=None,
        ),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.condition("datum.líder", alt.value(ACCENT_COLOR), alt.value(CONTEXT_COLOR)),
        tooltip=[alt.Tooltip("doença:N"), alt.Tooltip("probabilidade:Q", format=".1%")],
    )
    label_color = LABEL_COLORS["dark" if st.context.theme.type == "dark" else "light"]
    labels = base.mark_text(align="left", dx=6, fontWeight="bold", color=label_color).encode(text="rótulo:N")
    chart: alt.LayerChart = (bars + labels).properties(height=190)
    return chart


def question_text(finding: Finding, source: QuestionSource) -> str:
    """Texto da pergunta: achados de exame vão ao examinador; sintomas, ao paciente (via LLM)."""
    if finding in EXAM_FINDINGS:
        return f"Pergunta ao examinador: o paciente apresenta {FINDING_LABELS[finding]}?"
    cached: dict[Finding, str] = st.session_state.setdefault("question_texts", {})
    if finding not in cached:
        with st.spinner("O entrevistador está formulando a pergunta..."):
            cached[finding] = get_coordinator().interviewer.formulate_question(finding)
    return cached[finding]


def template_question(finding: Finding) -> str:
    prefix = "Exame" if finding in EXAM_FINDINGS else "Paciente"
    return f"{prefix}: {FINDING_LABELS[finding]}?"


def finish_anamnesis(stop_reason: StopReason) -> None:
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
    st.session_state.messages.append(Message("user", text))
    st.session_state.data, st.session_state.questions = record_answer(
        st.session_state.data, st.session_state.questions, Question(finding, source, answer)
    )


def handle_start(narrative: str) -> None:
    coordinator = get_coordinator()
    with st.spinner("O entrevistador está lendo o relato..."):
        initial = coordinator.interviewer.extract(narrative)
    st.session_state.initial = initial
    st.session_state.data = initial
    st.session_state.questions = []
    reported = [FINDING_LABELS[finding] for finding, present in initial.findings.items() if present]
    st.session_state.messages = [
        Message("user", narrative),
        Message(
            "assistant",
            f"Entendi: {', '.join(reported) or 'nenhum sintoma reconhecido'} "
            f"(idade: {initial.age or 'não informada'}; febre há {initial.fever_days or '?'} dia(s)).",
            "Entrevistador (LLM): extração restrita ao vocabulário de sintomas.",
        ),
    ]
    case: SyntheticCase | None = get_cases().get(st.session_state.case_id)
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
    for message in st.session_state.messages:
        with st.chat_message(message.role):
            st.write(message.text)
            if message.caption:
                st.caption(message.caption)


def render_current_question() -> None:
    coordinator = get_coordinator()
    step = next_step(st.session_state.data, st.session_state.questions, coordinator.bayes)
    if isinstance(step, StopReason):
        finish_anamnesis(step)
        st.rerun()
    finding, source = step
    text = question_text(finding, source)
    with st.chat_message("assistant"):
        st.write(text)
        st.caption(SOURCE_CAPTIONS[source])
        if finding in EXAM_FINDINGS:
            columns = st.columns(3)
            for column, answer in zip(columns, (True, False, None), strict=True):
                if column.button(ANSWER_LABELS[answer], key=f"{finding}-{answer}", use_container_width=True):
                    st.session_state.messages.append(Message("assistant", text, SOURCE_CAPTIONS[source]))
                    answer_current(finding, source, answer, ANSWER_LABELS[answer])
                    st.rerun()
    if finding not in EXAM_FINDINGS and (reply := st.chat_input("Resposta do paciente")):
        with st.spinner("O entrevistador está interpretando a resposta..."):
            answer = coordinator.interviewer.interpret_answer(finding, text, reply)
        st.session_state.messages.append(Message("assistant", text, SOURCE_CAPTIONS[source]))
        answer_current(finding, source, answer, f"{reply}  \n_(interpretado como: {ANSWER_LABELS[answer]})_")
        st.rerun()


def render_report(report: CaseReport) -> None:
    decision = report.decision
    group = (
        GROUP_LABELS.get(decision.risk_group.value, "—") if decision.risk_group else "Sem suspeita de dengue"
    )
    first, second, third = st.columns(3)
    first.metric("Diagnóstico mais provável", DISEASE_LABELS[decision.diagnosis])
    second.metric("Probabilidade (Rede Bayesiana)", f"{decision.posterior[decision.diagnosis]:.0%}")
    third.metric("Classificação de risco", group)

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
    if decision.avoid:
        st.error("Evitar: " + "; ".join(ACTION_LABELS[action] for action in decision.avoid), icon="⛔")

    if report.explanation:
        st.subheader("Explicação")
        st.write(report.explanation)
        st.caption("Texto redigido pelo LLM a partir do rastro; em caso de divergência, vale o rastro.")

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

    with st.expander("Rastro completo dos agentes"):
        for line in report.trace:
            st.markdown(f"- {line}")


def render_ground_truth(case: SyntheticCase, report: CaseReport) -> None:
    expected = GROUP_LABELS[case.expected_group.value] if case.expected_group else "—"
    hit = "✅" if report.decision.diagnosis is case.disease else "❌"
    st.info(
        f"Gabarito do caso {case.case_id}: {DISEASE_LABELS[case.disease]} {hit} · risco esperado: {expected}"
    )


def render_sidebar(cases: dict[str, SyntheticCase]) -> None:
    with st.sidebar:
        st.title("ArboMAS")
        st.caption(
            "Sistema multiagente híbrido para apoio educacional ao diagnóstico de síndromes febris agudas. "
            "Casos fictícios: não usar para decisões clínicas reais."
        )
        st.selectbox(
            "Caso de exemplo", ["", *cases], key="case_id", format_func=lambda c: c or "Relato livre"
        )
        st.checkbox(
            "Responder pelo gabarito (demonstração)",
            key="auto_answer",
            disabled=not st.session_state.case_id,
            help="O paciente simulado responde a anamnese a partir do gabarito do caso.",
        )
        st.checkbox("Gerar explicação em texto (LLM, ~1 min)", key="explain", value=True)
        st.button("Novo caso", on_click=reset, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="ArboMAS", page_icon="🦟", layout="wide")
    st.session_state.setdefault("phase", "input")
    cases = get_cases()
    render_sidebar(cases)
    case = cases.get(st.session_state.case_id)

    if st.session_state.phase == "input":
        st.header("Relato do paciente")
        narrative = st.text_area(
            "Descreva a queixa em linguagem livre", value=case.narrative if case else "", height=140
        )
        if st.button("Iniciar atendimento", type="primary", disabled=not narrative.strip()):
            handle_start(narrative)
            st.rerun()
        return

    chat_column, side_column = st.columns([3, 2], gap="large")
    with side_column:
        st.subheader("Probabilidades (Rede Bayesiana)")
        data: ClinicalData = st.session_state.data
        st.altair_chart(
            posterior_chart(get_coordinator().bayes.posterior(data.findings)), use_container_width=True
        )
        st.caption(f"{len(st.session_state.questions)} pergunta(s) feita(s) na anamnese.")
    with chat_column:
        st.subheader("Anamnese")
        render_chat()
        if st.session_state.phase == "anamnesis":
            render_current_question()

    if st.session_state.phase == "done":
        st.divider()
        st.header("Conclusão")
        if case is not None:
            render_ground_truth(case, st.session_state.report)
        render_report(st.session_state.report)


main()

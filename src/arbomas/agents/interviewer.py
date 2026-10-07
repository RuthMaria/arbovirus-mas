"""Agente entrevistador (LLM): a ponte entre a linguagem do paciente e os fatos estruturados.

Extrai fatos do relato livre, formula em linguagem leiga as perguntas escolhidas pelos outros
agentes e interpreta as respostas como sim / não / não sei.

A saída do modelo é restrita por um schema JSON aos códigos de sintomas do vocabulário do domínio
(knowledge.py), de modo que o LLM interpreta a linguagem leiga, mas não inventa achados fora da
ontologia compartilhada com os demais agentes.

Do relato livre só se extraem achados presentes: na avaliação, o modelo marcava como negados
achados que o relato nem mencionava, o que esconderia sinais de alarme do agente de regras.
Negações entram no caso apenas como resposta a perguntas diretas da anamnese.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, WithJsonSchema

from arbomas.knowledge import FINDING_LABELS, SYMPTOMS, ClinicalData, Finding
from arbomas.llm import LLM

SYMPTOM_LIST_SCHEMA = {"type": "array", "items": {"type": "string", "enum": [s.value for s in SYMPTOMS]}}


class ExtractedFacts(BaseModel):
    present: Annotated[list[Finding], WithJsonSchema(SYMPTOM_LIST_SCHEMA)] = Field(
        description="Sintomas que o relato afirma estarem presentes"
    )
    age: int | None = Field(description="Idade em anos, se informada")
    fever_days: int | None = Field(description="Há quantos dias a febre começou, se informado")


_VOCABULARY = "\n".join(f"- {symptom.value}: {FINDING_LABELS[symptom]}" for symptom in SYMPTOMS)

SYSTEM_PROMPT = f"""Você extrai fatos clínicos do relato de um paciente para um sistema educacional.
Use apenas os códigos abaixo:
{_VOCABULARY}

Regras:
- "present": sintomas que o relato afirma claramente. Não deduza nem suponha.
- "age" e "fever_days" só quando o relato informar; caso contrário, null.
Responda somente com o JSON."""


QUESTION_SYSTEM_PROMPT = """Você é o entrevistador de um sistema educacional de saúde.
Formule UMA pergunta curta de sim ou não, em português do Brasil e linguagem leiga,
para saber se o paciente tem o achado indicado. Fale diretamente com o paciente, usando "você",
sem termos técnicos. Exemplo: para "dor atrás dos olhos (dor retro-orbital)", pergunte
"Você está sentindo dor atrás dos olhos?". Responda somente com a pergunta."""

ANSWER_SYSTEM_PROMPT = """Você interpreta a resposta de um paciente a uma pergunta de sim ou não.
Classifique a resposta em "yes" (confirma o achado), "no" (nega o achado) ou "unknown"
(não sabe, resposta vaga ou fora do assunto). Responda somente com o JSON."""


class AnswerInterpretation(BaseModel):
    answer: Literal["yes", "no", "unknown"]


ANSWER_VALUES: dict[str, bool | None] = {"yes": True, "no": False, "unknown": None}


class InterviewerAgent:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def extract(self, text: str) -> ClinicalData:
        """Sintomas presentes, idade e dias de febre relatados; o que não foi dito fica não investigado."""
        raw = self._llm.complete(SYSTEM_PROMPT, f"Relato:\n{text}", ExtractedFacts)
        facts = ExtractedFacts.model_validate_json(raw)
        findings = {finding: True for finding in facts.present if finding in SYMPTOMS}
        return ClinicalData(findings, fever_days=facts.fever_days, age=facts.age)

    def formulate_question(self, finding: Finding) -> str:
        return self._llm.complete(QUESTION_SYSTEM_PROMPT, f"Achado: {FINDING_LABELS[finding]}").strip()

    def interpret_answer(self, finding: Finding, question: str, answer: str) -> bool | None:
        prompt = f"Achado investigado: {FINDING_LABELS[finding]}\nPergunta: {question}\nResposta: {answer}"
        raw = self._llm.complete(ANSWER_SYSTEM_PROMPT, prompt, AnswerInterpretation)
        return ANSWER_VALUES[AnswerInterpretation.model_validate_json(raw).answer]

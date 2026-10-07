"""Agente entrevistador (LLM): transforma o relato em texto livre em fatos clínicos estruturados.

A saída do modelo é restrita por um schema JSON aos códigos de sintomas do vocabulário do domínio
(knowledge.py), de modo que o LLM interpreta a linguagem leiga, mas não inventa achados fora da
ontologia compartilhada com os demais agentes.

Do relato livre só se extraem achados presentes: na avaliação, o modelo marcava como negados
achados que o relato nem mencionava, o que esconderia sinais de alarme do agente de regras.
Negações entram no caso apenas como resposta a perguntas diretas da anamnese.
"""

from typing import Annotated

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


class InterviewerAgent:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def extract(self, text: str) -> ClinicalData:
        """Sintomas presentes, idade e dias de febre relatados; o que não foi dito fica não investigado."""
        raw = self._llm.complete(SYSTEM_PROMPT, f"Relato:\n{text}", ExtractedFacts)
        facts = ExtractedFacts.model_validate_json(raw)
        findings = {finding: True for finding in facts.present if finding in SYMPTOMS}
        return ClinicalData(findings, fever_days=facts.fever_days, age=facts.age)

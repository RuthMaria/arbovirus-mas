"""Agente entrevistador: o paradigma LLM do sistema.

O QUE ESTE ARQUIVO FAZ
É o tradutor entre a linguagem do paciente ("tô com uma dor atrás dos olhos") e os códigos que
os outros agentes entendem (`retro_orbital_pain`), nos dois sentidos. Não toma nenhuma decisão
clínica: só traduz.

AS TRÊS FUNÇÕES
1. `extract(relato)`: do texto livre para fatos. Devolve um `ClinicalData` com os sintomas
   presentes, a idade e há quantos dias está a febre.
   Ex.: "Tenho 30 anos, febre há 3 dias e muita dor no corpo" -> {fever: True, myalgia: True},
   idade 30, febre há 3 dias.
2. `formulate_question(achado)`: do código para uma pergunta leiga, sobre o achado que OUTRO
   agente escolheu perguntar. Ex.: `retro_orbital_pain` -> "Você está sentindo dor atrás dos olhos?"
3. `interpret_answer(achado, pergunta, resposta)`: da resposta livre para sim, não ou não sei.
   Ex.: "só um pouquinho à noite" -> sim; "acho que não reparei" -> não sei. A pergunta vai junto
   porque um "sim" ou "um pouco" só faz sentido sabendo o que foi perguntado. O "não sei" existe
   para não forçar uma resposta vaga a virar sim ou não, o que poria uma informação falsa na ficha.

COMO O LLM É MANTIDO SOB CONTROLE
- Schema JSON restrito: na extração, o LLM só consegue responder com códigos da lista de
  sintomas (`SYMPTOM_LIST_SCHEMA`); o Ollama bloqueia qualquer outro valor. Depois, o Python
  confere de novo (`if finding in SYMPTOMS`): são duas barreiras.
- Só se extrai o que está presente: na avaliação, o modelo marcava como ausentes sintomas que o
  relato nem mencionava, o que poderia esconder um sinal de alarme do agente de regras. Por isso,
  a ausência de um sintoma só entra na ficha como resposta a uma pergunta direta da anamnese.
- Prompts com regras explícitas: "não deduza nem suponha", porque um sintoma deduzido seria
  tratado pelos outros agentes como fato; a pergunta leva um exemplo (few-shot) para fixar o tom.

DIVISÃO DE TRABALHO
- A Rede Bayesiana (ganho de informação) e o agente de regras (pendências do protocolo) decidem
  O QUE perguntar;
- o entrevistador decide COMO perguntar e entende a resposta.
Assim o LLM fica com a tarefa em que é bom (linguagem natural), e o raciocínio clínico continua
em componentes auditáveis.

QUEM USA ESTE AGENTE
- coordinator.py e experiment.py: `extract`, para ler o relato inicial;
- app.py (interface): as três funções, na anamnese interativa.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, WithJsonSchema

from arbomas.knowledge import FINDING_LABELS, SYMPTOMS, ClinicalData, Finding
from arbomas.llm import LLM

# Schema JSON de uma lista de sintomas: cada item precisa ser um dos códigos de SYMPTOMS (enum).
# Com isso, a decodificação restrita do Ollama impede o modelo de gerar códigos inexistentes.
SYMPTOM_LIST_SCHEMA = {"type": "array", "items": {"type": "string", "enum": [s.value for s in SYMPTOMS]}}


class ExtractedFacts(BaseModel):
    """Formato da resposta da extração; o schema JSON gerado por esta classe vai para o LLM.

    `WithJsonSchema` substitui o schema padrão de `list[Finding]` (que aceitaria qualquer achado,
    inclusive sinais de alarme e condições especiais) pelo enum restrito aos sintomas. As
    descrições dos campos também entram no schema e orientam o modelo.
    """

    present: Annotated[list[Finding], WithJsonSchema(SYMPTOM_LIST_SCHEMA)] = Field(
        description="Sintomas que o relato afirma estarem presentes"
    )
    age: int | None = Field(description="Idade em anos, se informada")
    fever_days: int | None = Field(description="Há quantos dias a febre começou, se informado")


# Vocabulário controlado exibido no prompt: "código: rótulo em português", um por linha, para o
# modelo associar a expressão leiga do paciente ao código correto.
_VOCABULARY = "\n".join(f"- {symptom.value}: {FINDING_LABELS[symptom]}" for symptom in SYMPTOMS)

# Prompt de sistema da extração: reforça em texto o que o schema já impõe e proíbe inferências,
# porque achado deduzido (e não relatado) seria tratado pelos outros agentes como fato.
SYSTEM_PROMPT = f"""Você extrai fatos clínicos do relato de um paciente para um sistema educacional.
Use apenas os códigos abaixo:
{_VOCABULARY}

Regras:
- "present": sintomas que o relato afirma claramente. Não deduza nem suponha.
- "age" e "fever_days" só quando o relato informar; caso contrário, null.
Responda somente com o JSON."""


# Prompt da formulação de perguntas: traduz o rótulo técnico do achado para uma pergunta leiga
# de sim ou não, com um exemplo (few-shot) para fixar o tom e o formato.
QUESTION_SYSTEM_PROMPT = """Você é o entrevistador de um sistema educacional de saúde.
Formule UMA pergunta curta de sim ou não, em português do Brasil e linguagem leiga,
para saber se o paciente tem o achado indicado. Fale diretamente com o paciente, usando "você",
sem termos técnicos. Exemplo: para "dor atrás dos olhos (dor retro-orbital)", pergunte
"Você está sentindo dor atrás dos olhos?". Responda somente com a pergunta."""

# Prompt da interpretação de respostas: a opção "unknown" existe para que respostas vagas não
# sejam forçadas a sim ou não, o que introduziria evidência falsa no caso.
ANSWER_SYSTEM_PROMPT = """Você interpreta a resposta de um paciente a uma pergunta de sim ou não.
Classifique a resposta em "yes" (confirma o achado), "no" (nega o achado) ou "unknown"
(não sabe, resposta vaga ou fora do assunto). Responda somente com o JSON."""


class AnswerInterpretation(BaseModel):
    """Formato da resposta da interpretação: o `Literal` vira um enum de três valores no schema."""

    answer: Literal["yes", "no", "unknown"]


# Converte a classificação do LLM para o valor guardado no caso: True (presente), False (ausente)
# ou None (não sei; o achado continua não investigado e é pulado nas próximas perguntas).
ANSWER_VALUES: dict[str, bool | None] = {"yes": True, "no": False, "unknown": None}


class InterviewerAgent:
    """Agente de linguagem natural: extrai fatos, formula perguntas e interpreta respostas.

    Recebe o LLM por injeção de dependência (protocolo `LLM`), o que permite trocar o Ollama por
    um modelo falso nos testes, sem depender de um servidor rodando.
    """

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def extract(self, text: str) -> ClinicalData:
        """Sintomas presentes, idade e dias de febre relatados; o que não foi dito fica não investigado."""
        raw = self._llm.complete(SYSTEM_PROMPT, f"Relato:\n{text}", ExtractedFacts)
        # Valida o JSON com o pydantic: converte os códigos em `Finding` e falha se o formato vier errado.
        facts = ExtractedFacts.model_validate_json(raw)
        # Só achados presentes (True) entram no caso; o filtro por SYMPTOMS é uma segunda barreira,
        # do lado do Python, além da restrição do schema.
        findings = {finding: True for finding in facts.present if finding in SYMPTOMS}
        return ClinicalData(findings, fever_days=facts.fever_days, age=facts.age)

    def formulate_question(self, finding: Finding) -> str:
        """Pergunta de sim ou não, em linguagem leiga, sobre o achado escolhido por outro agente.

        Aqui não há schema: a saída é texto livre, apenas sem os espaços das bordas.
        """
        return self._llm.complete(QUESTION_SYSTEM_PROMPT, f"Achado: {FINDING_LABELS[finding]}").strip()

    def interpret_answer(self, finding: Finding, question: str, answer: str) -> bool | None:
        """Classifica a resposta do paciente em presente (True), ausente (False) ou não sei (None).

        O achado e a pergunta vão junto com a resposta porque respostas curtas ("sim", "um pouco",
        "só de noite") só têm sentido no contexto do que foi perguntado.
        """
        prompt = f"Achado investigado: {FINDING_LABELS[finding]}\nPergunta: {question}\nResposta: {answer}"
        raw = self._llm.complete(ANSWER_SYSTEM_PROMPT, prompt, AnswerInterpretation)
        return ANSWER_VALUES[AnswerInterpretation.model_validate_json(raw).answer]

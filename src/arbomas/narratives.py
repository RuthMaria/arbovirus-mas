"""Escreve com o LLM a queixa inicial (texto livre) de cada caso sintético.

O gabarito estruturado vem do gerador de casos; o LLM só redige o relato em linguagem leiga,
mencionando apenas os achados de `revealed`. Assim, o restante precisa ser descoberto na anamnese.

Uso: python -m arbomas.narratives [caminho/cases.json]
(retoma de onde parou: só escreve os casos ainda sem narrativa e grava após cada um)
"""

import re
import sys
from pathlib import Path

from arbomas.cases import DEFAULT_OUTPUT, SyntheticCase, load_cases, save_cases
from arbomas.knowledge import FINDING_LABELS
from arbomas.llm import LLM, OllamaLLM

# Temperatura maior que a da extração, para variar o estilo dos relatos
NARRATIVE_TEMPERATURE = 0.5
MAX_ATTEMPTS = 3
# Latim básico/estendido e pontuação geral: barra relatos que o modelo escreve em outro alfabeto
NON_LATIN_SCRIPT = re.compile(r"[^\u0000-\u024F\u2000-\u206F]")

SYSTEM_PROMPT = """Você escreve relatos fictícios de pacientes para um sistema educacional de saúde.
Escreva a queixa inicial em primeira pessoa, em português do Brasil coloquial, em 2 a 4 frases.
- Diga a idade em algarismos (ex.: "Tenho 34 anos").
- Mencione TODOS os sintomas listados, com palavras do dia a dia.
- NÃO mencione nenhum outro sintoma ou sensação, não negue sintomas e não cite doenças, exames ou remédios.
- Use expressões brasileiras ("faz 3 dias", "tô", "a gente"), nunca "desde há".

Exemplo de entrada:
Idade: 34 anos
Febre há 3 dia(s)
Sintomas a mencionar:
- febre
- dor forte nas juntas (artralgia intensa)

Exemplo de saída:
Tenho 34 anos e faz 3 dias que tô com febre. Minhas juntas doem tanto que mal consigo fechar a mão.

Responda somente com o relato."""


def build_prompt(case: SyntheticCase) -> str:
    lines = [f"Idade: {case.data.age} anos"]
    if case.data.fever_days is not None:
        lines.append(f"Febre há {case.data.fever_days} dia(s)")
    lines.append("Sintomas a mencionar:")
    lines += [f"- {FINDING_LABELS[finding]}" for finding in case.revealed]
    return "\n".join(lines)


def is_valid_narrative(case: SyntheticCase, text: str) -> bool:
    mentions_age = re.search(rf"\b{case.data.age}\b", text) is not None
    return mentions_age and not NON_LATIN_SCRIPT.search(text)


def write_narrative(case: SyntheticCase, llm: LLM) -> str:
    """Relato validado; o LLM é chamado de novo (até MAX_ATTEMPTS) quando a resposta é inválida."""
    for _ in range(MAX_ATTEMPTS):
        text = llm.complete(SYSTEM_PROMPT, build_prompt(case)).strip()
        if is_valid_narrative(case, text):
            return text
    raise ValueError(f"Nenhuma narrativa válida para {case.case_id} em {MAX_ATTEMPTS} tentativas")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    cases = load_cases(path)
    llm = OllamaLLM(temperature=NARRATIVE_TEMPERATURE)
    for index, case in enumerate(cases):
        if case.narrative:
            continue
        cases[index] = case.with_narrative(write_narrative(case, llm))
        save_cases(cases, path)
        print(f"[{index + 1}/{len(cases)}] {case.case_id}: {cases[index].narrative}")

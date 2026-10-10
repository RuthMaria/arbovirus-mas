"""Escreve com o LLM a queixa inicial (texto livre) de cada caso sintético.

O gabarito estruturado vem do gerador de casos; o LLM só redige o relato em linguagem leiga,
mencionando apenas os achados de `revealed`. Assim, o restante precisa ser descoberto na anamnese.

Este é o segundo passo da preparação dos dados do experimento: `cases.py` sorteia os achados
(o "paciente" verdadeiro) e este módulo transforma parte deles numa fala de paciente. Separar as
duas etapas mantém o gabarito sob controle total do código; o LLM entra só na parte linguística,
que é justamente o que o agente entrevistador terá de interpretar.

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
# Número de tentativas antes de desistir de um caso (o LLM pode errar de forma aleatória)
MAX_ATTEMPTS = 3
# Latim básico/estendido e pontuação geral: barra relatos que o modelo escreve em outro alfabeto
# (modelos multilíngues como o Qwen às vezes "escapam" para caracteres chineses no meio do texto)
NON_LATIN_SCRIPT = re.compile(r"[^\u0000-\u024F\u2000-\u206F]")

# Instrução de sistema do LLM. As regras evitam que o relato contamine o experimento: citar sintomas
# extras ou negar sintomas daria ao entrevistador informação fora do gabarito, e citar a doença
# entregaria a resposta. O exemplo de entrada/saída (few-shot) mostra o tom coloquial esperado.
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
    """Monta a mensagem do usuário no mesmo formato do exemplo do SYSTEM_PROMPT.

    Só entram idade, dias de febre e os achados de `revealed`; os demais achados do gabarito ficam
    de fora de propósito, para que só possam ser descobertos pelas perguntas da anamnese.
    """
    lines = [f"Idade: {case.data.age} anos"]
    if case.data.fever_days is not None:
        lines.append(f"Febre há {case.data.fever_days} dia(s)")
    lines.append("Sintomas a mencionar:")
    lines += [f"- {FINDING_LABELS[finding]}" for finding in case.revealed]
    return "\n".join(lines)


def is_valid_narrative(case: SyntheticCase, text: str) -> bool:
    """Checagem automática e barata da resposta do LLM.

    Exige que a idade apareça em algarismos (o entrevistador precisa extraí-la, pois idade define
    grupo de risco) e que não haja caracteres de outro alfabeto. `\\b` delimita a palavra, para que a
    idade 3 não seja "encontrada" dentro de 34, por exemplo. A presença de cada sintoma não é checada
    aqui porque o LLM os descreve com palavras livres, difíceis de verificar por expressão regular.
    """
    mentions_age = re.search(rf"\b{case.data.age}\b", text) is not None
    return mentions_age and not NON_LATIN_SCRIPT.search(text)


def write_narrative(case: SyntheticCase, llm: LLM) -> str:
    """Relato validado; o LLM é chamado de novo (até MAX_ATTEMPTS) quando a resposta é inválida."""
    for _ in range(MAX_ATTEMPTS):
        text = llm.complete(SYSTEM_PROMPT, build_prompt(case)).strip()
        if is_valid_narrative(case, text):
            return text
    raise ValueError(f"Nenhuma narrativa válida para {case.case_id} em {MAX_ATTEMPTS} tentativas")


# Execução em lote: lê o arquivo de casos, escreve a narrativa dos que ainda não têm e grava o arquivo
# a cada caso. Como cada geração leva segundos ou minutos em CPU, gravar caso a caso permite
# interromper e retomar o processo sem perder o que já foi gerado.
if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    cases = load_cases(path)
    llm = OllamaLLM(temperature=NARRATIVE_TEMPERATURE)
    for index, case in enumerate(cases):
        # Caso já narrado em execução anterior: pula (é isso que torna o script retomável)
        if case.narrative:
            continue
        # SyntheticCase é imutável: substitui o caso na lista por uma cópia com a narrativa preenchida
        cases[index] = case.with_narrative(write_narrative(case, llm))
        save_cases(cases, path)
        print(f"[{index + 1}/{len(cases)}] {case.case_id}: {cases[index].narrative}")

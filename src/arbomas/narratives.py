"""Escritor de narrativas: o LLM redige a queixa inicial (texto livre) de cada caso sintético.

O QUE ESTE ARQUIVO FAZ
É o segundo passo da preparação dos dados do experimento. `cases.py` sorteia os achados (o
"paciente" verdadeiro, com gabarito); este arquivo transforma parte deles numa fala de paciente,
em primeira pessoa e linguagem leiga. O LLM menciona apenas a idade, os dias de febre e os achados
de `revealed`; o restante do gabarito precisa ser descoberto na anamnese.
Ex.: "Tenho 34 anos e faz 3 dias que tô com febre. Minhas juntas doem tanto que mal consigo fechar
a mão."

COMO FUNCIONA (`write_narrative`)
1. `build_prompt` monta a mensagem com idade, dias de febre e a lista de sintomas a mencionar (com
   os nomes de `FINDING_LABELS`). Os demais achados do gabarito ficam de fora de propósito.
2. O LLM recebe o `SYSTEM_PROMPT`, com as regras de escrita, e devolve o relato.
3. `is_valid_narrative` confere a resposta; se for inválida, o LLM é chamado de novo, até
   `MAX_ATTEMPTS` (3) tentativas. Se nenhuma servir, o caso dá erro em vez de seguir com um relato
   ruim.

AS SALVAGUARDAS
- Regras no `SYSTEM_PROMPT`: citar TODOS os sintomas listados e nenhum outro, não negar sintomas e
  não citar doenças, exames ou remédios. Sintoma extra ou negado daria ao entrevistador informação
  fora do gabarito; citar a doença entregaria a resposta.
- Exemplo de entrada e saída no próprio prompt (few-shot), que mostra o tom coloquial brasileiro
  esperado ("faz 3 dias", "tô").
- Validação automática (`is_valid_narrative`): a idade precisa aparecer em algarismos, porque o
  entrevistador precisa extraí-la (a idade define grupo de risco), e o texto não pode ter caracteres
  de outro alfabeto. A regex `NON_LATIN_SCRIPT` barra isso: modelos multilíngues como o Qwen às vezes
  "escapam" para caracteres chineses no meio do texto. A presença de cada sintoma não é checada
  automaticamente, porque o LLM os descreve com palavras livres.
- Revisão manual: as narrativas geradas foram conferidas contra o gabarito (registrado em
  docs/plano.html; essa etapa é feita por pessoa, fora do código).
- Temperatura 0,5 (`NARRATIVE_TEMPERATURE`), maior que a usada na extração (0), para variar o estilo
  dos relatos entre os casos.

COMO RODAR
    python -m arbomas.narratives [caminho/cases.json]
Sem caminho, usa `data/cases.json`. Requer o Ollama rodando. O script retoma de onde parou: só
escreve os casos ainda sem narrativa e grava o arquivo após cada um. Como cada geração leva segundos
ou minutos em CPU, dá para interromper e continuar sem perder o que já foi gerado.

POR QUE SEPARAR O GABARITO DA NARRATIVA
Separar as duas etapas mantém o gabarito sob controle total do código; o LLM entra só na parte
linguística, que é justamente o que o agente entrevistador terá de interpretar.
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

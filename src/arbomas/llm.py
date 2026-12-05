"""Ponto único de acesso ao modelo de linguagem (LLM) usado pelo sistema.

O QUE ESTE ARQUIVO FAZ
Toda vez que alguma parte do sistema precisa do LLM, ela passa por aqui. O arquivo tem duas peças:

- `LLM`: o "contrato", que diz apenas que um LLM é qualquer coisa com o método
  `complete(system, prompt, schema)`, que recebe texto e devolve texto;
- `OllamaLLM`: a implementação real desse contrato, que conversa com o Ollama, um programa que
  roda o modelo qwen2.5:7b no próprio computador.

QUEM USA O LLM, E PARA QUÊ
- Entrevistador (agents/interviewer.py): transforma o relato livre do paciente em achados
  estruturados e, na anamnese, redige as perguntas e interpreta respostas dadas em texto livre;
- Agente neuro-simbólico (agents/neurosymbolic.py): propõe hipóteses diagnósticas e condutas, que
  depois são conferidas pelo verificador simbólico;
- Coordenador (coordinator.py): escreve a explicação final em prosa a partir do rastro;
- narratives.py: escreve os relatos dos casos sintéticos;
- experiment.py: roda as configurações "só LLM" da ablação e gera as extrações e as propostas
  usadas pelas outras configurações.

COMO UMA CHAMADA FUNCIONA (`OllamaLLM.complete`)
1. O agente envia duas mensagens: a instrução de sistema (`system`), que diz ao modelo qual papel
   cumprir e como responder, e o conteúdo (`prompt`), que é o relato ou o caso.
2. Se o agente passar um `schema` (um modelo Pydantic), o Ollama restringe a geração para que a
   saída seja um JSON nesse formato (saída estruturada). É isso que permite tratar a resposta como
   dado, e não como texto solto: o agente valida o JSON e só aceita valores do vocabulário do
   sistema (por exemplo, nomes de sintomas que existem em knowledge.py).
3. A geração usa configurações que tornam o resultado estável e seguro para rodar em lote:
   temperatura 0 (sempre a resposta mais provável), semente fixa (mesma saída a cada execução),
   limite de tokens e tempo máximo de espera (uma geração travada não bloqueia o sistema).
4. O texto gerado volta para o agente, que o valida e o usa.

POR QUE ESSA SEPARAÇÃO
Os agentes nunca falam com o Ollama diretamente, só com o contrato `LLM`. Isso traz duas
vantagens:
- nos testes automatizados, um LLM falso com respostas fixas substitui o modelo real, deixando os
  testes rápidos, determinísticos e independentes de o Ollama estar rodando;
- trocar o modelo ou o provedor (por exemplo, por uma API paga) exige mudar apenas este arquivo.

O modelo roda localmente por simplicidade e reprodutibilidade: a versão do modelo fica fixa, não há
limite de chamadas nem custo, e qualquer pessoa reproduz o experimento sem criar conta em um
provedor. Os casos são fictícios, então a privacidade dos dados não é o motivo da escolha.
"""

from typing import Protocol

import ollama
from pydantic import BaseModel

# Modelo aberto de 7 bilhões de parâmetros: roda em CPU de um computador comum e entende português
DEFAULT_MODEL = "qwen2.5:7b"
# Sem limites, uma geração travada (ou em loop na saída JSON) bloqueia o lote indefinidamente
REQUEST_TIMEOUT_SECONDS = 300
MAX_OUTPUT_TOKENS = 1500
# Semente fixa: sem ela, o Ollama em CPU varia entre execuções mesmo com temperatura 0
SEED = 42


class LLM(Protocol):
    """Contrato mínimo que qualquer LLM do sistema precisa cumprir.

    `Protocol` define uma interface por "tipagem estrutural" (duck typing verificado pelo type-checker):
    qualquer classe com um método `complete` com essa assinatura é aceita como `LLM`, sem precisar
    herdar desta classe. É assim que os testes injetam um LLM falso no lugar do `OllamaLLM`.
    """

    def complete(self, system: str, prompt: str, schema: type[BaseModel] | None = None) -> str:
        """Resposta do modelo; com `schema`, a saída é restrita a um JSON válido para ele.

        `system` é a instrução de papel (o que o modelo deve fazer e como responder) e `prompt` é o
        conteúdo do caso. O `schema` é um modelo Pydantic: quando informado, a geração fica
        presa ao formato JSON esperado (saída estruturada), e quem chamou pode validar o texto com
        `schema.model_validate_json` sem precisar "adivinhar" o formato da resposta.
        """
        ...


# A OllamaLLM faz a ponte entre o sistema e o modelo. Ela recebe texto do agente, manda para o qwen2.5:7b,
# que roda no seu computador pelo Ollama, e devolve a resposta.
class OllamaLLM:
    """Implementação real do protocolo `LLM`, usando o servidor local do Ollama."""

    # prepara a conexão com o Ollama e define o modelo e a temperatura de geração.
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.0) -> None:
        # Cria o cliente do Ollama com tempo máximo de 300 s.
        self._client = ollama.Client(timeout=REQUEST_TIMEOUT_SECONDS)
        # Modelo padrão: qwen2.5:7b, que roda em CPU e entende português.
        self._model = model
        # Temperatura 0 por padrão: para obter sempre a resposta mais provável;
        self._temperature = temperature

    def complete(self, system: str, prompt: str, schema: type[BaseModel] | None = None) -> str:
        """Envia a conversa (instrução de sistema + mensagem do usuário) e devolve o texto gerado."""
        response = self._client.chat(
            model=self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            # O Ollama aceita um JSON Schema em `format` e restringe a decodificação a ele
            # (decodificação guiada), garantindo JSON sintaticamente válido para o schema Pydantic.
            format=schema.model_json_schema() if schema else None,
            options={"temperature": self._temperature, "num_predict": MAX_OUTPUT_TOKENS, "seed": SEED},
        )
        # `content` pode vir None em respostas vazias; a string vazia mantém o tipo de retorno `str`
        return response.message.content or ""

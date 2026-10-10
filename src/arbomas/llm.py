"""Acesso ao LLM local via Ollama, atrás de uma interface mínima que os testes substituem.

Os agentes nunca falam com o Ollama diretamente: dependem só do protocolo `LLM` (um único método,
`complete`). Isso traz duas vantagens:

- nos testes automatizados, um LLM falso com respostas fixas substitui o modelo real, deixando os
  testes rápidos, determinísticos e independentes de o Ollama estar rodando;
- trocar o modelo ou o provedor exige mudar apenas este arquivo.

O modelo roda localmente (sem enviar dados a serviços externos), o que é adequado a um contexto de
saúde, mesmo com casos fictícios.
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


class OllamaLLM:
    """Implementação real do protocolo `LLM`, usando o servidor local do Ollama."""

    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.0) -> None:
        # Temperatura 0 por padrão: extração e verificação pedem respostas estáveis e reprodutíveis;
        # só a geração de narrativas usa temperatura maior, para variar o estilo dos relatos.
        self._client = ollama.Client(timeout=REQUEST_TIMEOUT_SECONDS)
        self._model = model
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

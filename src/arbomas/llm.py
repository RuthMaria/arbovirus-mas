"""Acesso ao LLM local via Ollama, atrás de uma interface mínima que os testes substituem."""

from typing import Protocol

import ollama
from pydantic import BaseModel

DEFAULT_MODEL = "qwen2.5:7b"
# Sem limites, uma geração travada (ou em loop na saída JSON) bloqueia o lote indefinidamente
REQUEST_TIMEOUT_SECONDS = 300
MAX_OUTPUT_TOKENS = 1500
# Semente fixa: sem ela, o Ollama em CPU varia entre execuções mesmo com temperatura 0
SEED = 42


class LLM(Protocol):
    def complete(self, system: str, prompt: str, schema: type[BaseModel] | None = None) -> str:
        """Resposta do modelo; com `schema`, a saída é restrita a um JSON válido para ele."""
        ...


class OllamaLLM:
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.0) -> None:
        self._client = ollama.Client(timeout=REQUEST_TIMEOUT_SECONDS)
        self._model = model
        self._temperature = temperature

    def complete(self, system: str, prompt: str, schema: type[BaseModel] | None = None) -> str:
        response = self._client.chat(
            model=self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            format=schema.model_json_schema() if schema else None,
            options={"temperature": self._temperature, "num_predict": MAX_OUTPUT_TOKENS, "seed": SEED},
        )
        return response.message.content or ""

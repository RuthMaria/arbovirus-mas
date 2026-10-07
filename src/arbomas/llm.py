"""Acesso ao LLM local via Ollama, atrás de uma interface mínima que os testes substituem."""

from typing import Protocol

import ollama
from pydantic import BaseModel

DEFAULT_MODEL = "qwen2.5:7b"


class LLM(Protocol):
    def complete(self, system: str, prompt: str, schema: type[BaseModel] | None = None) -> str:
        """Resposta do modelo; com `schema`, a saída é restrita a um JSON válido para ele."""
        ...


class OllamaLLM:
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.0) -> None:
        self._client = ollama.Client()
        self._model = model
        self._temperature = temperature

    def complete(self, system: str, prompt: str, schema: type[BaseModel] | None = None) -> str:
        response = self._client.chat(
            model=self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            format=schema.model_json_schema() if schema else None,
            options={"temperature": self._temperature},
        )
        return response.message.content or ""

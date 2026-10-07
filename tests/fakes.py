from pydantic import BaseModel


class FakeLLM:
    """LLM de teste: devolve respostas fixas e registra as chamadas recebidas."""

    def __init__(self, *responses: str) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str, type[BaseModel] | None]] = []

    def complete(self, system: str, prompt: str, schema: type[BaseModel] | None = None) -> str:
        self.calls.append((system, prompt, schema))
        return self._responses.pop(0)

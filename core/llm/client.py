import time

from openai import OpenAI, OpenAIError
from pydantic import BaseModel

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class LLMResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class LLMError(Exception):
    """Raised when the LLM client fails to produce a response."""


class OpenRouterClient:
    def __init__(self, model_id: str, api_key: str):
        self._model_id = model_id
        self._client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)

    def generate(self, prompt: str, **params) -> LLMResponse:
        start = time.monotonic()
        try:
            response = self._client.chat.completions.create(
                model=self._model_id,
                messages=[{"role": "user", "content": prompt}],
                **params,
            )
        except OpenAIError as exc:
            raise LLMError(f"OpenRouter call failed: {exc}") from exc

        latency_ms = (time.monotonic() - start) * 1000
        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            text=choice.message.content,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            latency_ms=latency_ms,
        )

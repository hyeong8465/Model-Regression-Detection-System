import time

from openai import OpenAI, OpenAIError

from core.providers.base import ModelProvider, ProviderError, ProviderResponse


class OpenAIProvider(ModelProvider):
    def __init__(self, model_id: str, api_key: str):
        self._model_id = model_id
        self._client = OpenAI(api_key=api_key)

    def generate(self, prompt: str, **params) -> ProviderResponse:
        start = time.monotonic()
        try:
            response = self._client.chat.completions.create(
                model=self._model_id,
                messages=[{"role": "user", "content": prompt}],
                **params,
            )
        except OpenAIError as exc:
            raise ProviderError(f"OpenAI call failed: {exc}") from exc

        latency_ms = (time.monotonic() - start) * 1000
        choice = response.choices[0]
        usage = response.usage

        return ProviderResponse(
            text=choice.message.content,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            latency_ms=latency_ms,
        )

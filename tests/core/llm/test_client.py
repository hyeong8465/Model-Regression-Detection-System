import pytest
from openai import OpenAIError

from core.llm.client import LLMError, LLMResponse, OpenRouterClient


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeUsage:
    def __init__(self, prompt_tokens, completion_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _FakeCompletion:
    def __init__(self, content, prompt_tokens, completion_tokens):
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage(prompt_tokens, completion_tokens)


def test_generate_returns_llm_response(mocker):
    fake_completion = _FakeCompletion(
        content='{"category": "billing", "summary": "test"}',
        prompt_tokens=42,
        completion_tokens=13,
    )
    mock_client = mocker.Mock()
    mock_client.chat.completions.create.return_value = fake_completion
    mock_openai_ctor = mocker.patch(
        "core.llm.client.OpenAI", return_value=mock_client
    )

    client = OpenRouterClient(model_id="openai/gpt-4o-mini", api_key="fake-key")
    result = client.generate("classify this email")

    assert isinstance(result, LLMResponse)
    assert result.text == '{"category": "billing", "summary": "test"}'
    assert result.input_tokens == 42
    assert result.output_tokens == 13
    assert result.latency_ms >= 0
    mock_client.chat.completions.create.assert_called_once()
    mock_openai_ctor.assert_called_once_with(
        api_key="fake-key", base_url="https://openrouter.ai/api/v1"
    )


def test_generate_wraps_openai_errors(mocker):
    mock_client = mocker.Mock()
    mock_client.chat.completions.create.side_effect = OpenAIError("rate limited")
    mocker.patch("core.llm.client.OpenAI", return_value=mock_client)

    client = OpenRouterClient(model_id="openai/gpt-4o-mini", api_key="fake-key")

    with pytest.raises(LLMError):
        client.generate("classify this email")

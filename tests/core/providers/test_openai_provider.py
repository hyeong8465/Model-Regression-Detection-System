import pytest
from openai import OpenAIError

from core.providers.base import ProviderError, ProviderResponse
from core.providers.openai_provider import OpenAIProvider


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


def test_generate_returns_provider_response(mocker):
    fake_completion = _FakeCompletion(
        content='{"category": "billing", "summary": "test"}',
        prompt_tokens=42,
        completion_tokens=13,
    )
    mock_client = mocker.Mock()
    mock_client.chat.completions.create.return_value = fake_completion
    mocker.patch(
        "core.providers.openai_provider.OpenAI", return_value=mock_client
    )

    provider = OpenAIProvider(model_id="gpt-4o-mini", api_key="fake-key")
    result = provider.generate("classify this email")

    assert isinstance(result, ProviderResponse)
    assert result.text == '{"category": "billing", "summary": "test"}'
    assert result.input_tokens == 42
    assert result.output_tokens == 13
    assert result.latency_ms >= 0
    mock_client.chat.completions.create.assert_called_once()


def test_generate_wraps_openai_errors(mocker):
    mock_client = mocker.Mock()
    mock_client.chat.completions.create.side_effect = OpenAIError("rate limited")
    mocker.patch(
        "core.providers.openai_provider.OpenAI", return_value=mock_client
    )

    provider = OpenAIProvider(model_id="gpt-4o-mini", api_key="fake-key")

    with pytest.raises(ProviderError):
        provider.generate("classify this email")

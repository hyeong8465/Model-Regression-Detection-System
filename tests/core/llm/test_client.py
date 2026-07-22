import pytest
from openai import OpenAIError

from core.llm.client import LLMClient, LLMError, LLMResponse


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
    mocker.patch("core.llm.client.AsyncOpenAI")

    client = LLMClient(model_id="openai/gpt-4o-mini", api_key="fake-key")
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
    mocker.patch("core.llm.client.AsyncOpenAI")

    client = LLMClient(model_id="openai/gpt-4o-mini", api_key="fake-key")

    with pytest.raises(LLMError):
        client.generate("classify this email")


def test_generate_raises_llm_error_on_empty_content(mocker):
    fake_completion = _FakeCompletion(content=None, prompt_tokens=5, completion_tokens=0)
    mock_client = mocker.Mock()
    mock_client.chat.completions.create.return_value = fake_completion
    mocker.patch("core.llm.client.OpenAI", return_value=mock_client)
    mocker.patch("core.llm.client.AsyncOpenAI")

    client = LLMClient(model_id="openai/gpt-4o-mini", api_key="fake-key")

    with pytest.raises(LLMError, match="empty content"):
        client.generate("classify this email")


def test_model_id_property_returns_configured_model():
    client = LLMClient(model_id="anthropic/claude-3.5-haiku", api_key="fake-key")

    assert client.model_id == "anthropic/claude-3.5-haiku"


async def test_agenerate_returns_llm_response(mocker):
    fake_completion = _FakeCompletion(
        content='{"category": "billing", "summary": "test"}',
        prompt_tokens=42,
        completion_tokens=13,
    )
    mock_async_client = mocker.Mock()
    mock_async_client.chat.completions.create = mocker.AsyncMock(return_value=fake_completion)
    mocker.patch("core.llm.client.OpenAI")
    mock_async_ctor = mocker.patch(
        "core.llm.client.AsyncOpenAI", return_value=mock_async_client
    )

    client = LLMClient(model_id="openai/gpt-4o-mini", api_key="fake-key")
    result = await client.agenerate("classify this email")

    assert isinstance(result, LLMResponse)
    assert result.text == '{"category": "billing", "summary": "test"}'
    assert result.input_tokens == 42
    assert result.output_tokens == 13
    mock_async_client.chat.completions.create.assert_awaited_once()
    mock_async_ctor.assert_called_once_with(
        api_key="fake-key", base_url="https://openrouter.ai/api/v1"
    )


async def test_agenerate_wraps_openai_errors(mocker):
    mock_async_client = mocker.Mock()
    mock_async_client.chat.completions.create = mocker.AsyncMock(
        side_effect=OpenAIError("rate limited")
    )
    mocker.patch("core.llm.client.OpenAI")
    mocker.patch("core.llm.client.AsyncOpenAI", return_value=mock_async_client)

    client = LLMClient(model_id="openai/gpt-4o-mini", api_key="fake-key")

    with pytest.raises(LLMError):
        await client.agenerate("classify this email")


async def test_agenerate_raises_llm_error_on_empty_content(mocker):
    fake_completion = _FakeCompletion(content=None, prompt_tokens=5, completion_tokens=0)
    mock_async_client = mocker.Mock()
    mock_async_client.chat.completions.create = mocker.AsyncMock(return_value=fake_completion)
    mocker.patch("core.llm.client.OpenAI")
    mocker.patch("core.llm.client.AsyncOpenAI", return_value=mock_async_client)

    client = LLMClient(model_id="openai/gpt-4o-mini", api_key="fake-key")

    with pytest.raises(LLMError, match="empty content"):
        await client.agenerate("classify this email")

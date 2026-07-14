import pytest

from core.providers.config import load_provider_from_env
from core.providers.openai_provider import OpenAIProvider


def test_load_provider_from_env_returns_openai_provider(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    monkeypatch.setenv("MODEL_ID", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

    provider = load_provider_from_env()

    assert isinstance(provider, OpenAIProvider)
    assert provider._model_id == "gpt-4o-mini"


def test_load_provider_from_env_rejects_unsupported_provider(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "not-a-real-provider")
    monkeypatch.setenv("MODEL_ID", "some-model")

    with pytest.raises(ValueError):
        load_provider_from_env()

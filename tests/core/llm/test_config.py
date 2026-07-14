from core.llm.client import OpenRouterClient
from core.llm.config import load_client_from_env


def test_load_client_from_env_returns_openrouter_client(monkeypatch):
    monkeypatch.setenv("MODEL_ID", "openai/gpt-4o-mini")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key")

    client = load_client_from_env()

    assert isinstance(client, OpenRouterClient)
    assert client._model_id == "openai/gpt-4o-mini"

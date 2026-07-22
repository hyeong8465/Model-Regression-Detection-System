from core.llm.client import LLMClient
from core.llm.config import load_client_from_env


def test_load_client_from_env_returns_llm_client(monkeypatch):
    monkeypatch.setenv("MODEL_ID", "openai/gpt-4o-mini")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key")

    client = load_client_from_env()

    assert isinstance(client, LLMClient)
    assert client.model_id == "openai/gpt-4o-mini"

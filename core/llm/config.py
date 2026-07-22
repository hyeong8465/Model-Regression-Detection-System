import os

from core.llm.client import LLMClient


def load_client_from_env() -> LLMClient:
    model_id = os.environ["MODEL_ID"]
    api_key = os.environ["OPENROUTER_API_KEY"]
    return LLMClient(model_id=model_id, api_key=api_key)

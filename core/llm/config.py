import os

from core.llm.client import OpenRouterClient


def load_client_from_env() -> OpenRouterClient:
    model_id = os.environ["MODEL_ID"]
    api_key = os.environ["OPENROUTER_API_KEY"]
    return OpenRouterClient(model_id=model_id, api_key=api_key)

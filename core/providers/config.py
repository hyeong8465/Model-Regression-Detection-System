import os

from core.providers.base import ModelProvider
from core.providers.openai_provider import OpenAIProvider


def load_provider_from_env() -> ModelProvider:
    provider_name = os.environ["MODEL_PROVIDER"]
    model_id = os.environ["MODEL_ID"]

    if provider_name == "openai":
        api_key = os.environ["OPENAI_API_KEY"]
        return OpenAIProvider(model_id=model_id, api_key=api_key)

    raise ValueError(f"Unsupported MODEL_PROVIDER: {provider_name}")

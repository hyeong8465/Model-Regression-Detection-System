from abc import ABC, abstractmethod

from pydantic import BaseModel


class ProviderResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class ProviderError(Exception):
    """Raised when a model provider fails to produce a response."""


class ModelProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, **params) -> ProviderResponse:
        raise NotImplementedError

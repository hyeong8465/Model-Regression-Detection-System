import json

import pytest
from pydantic import ValidationError

from core.feature.email_classifier import ClassificationResult, classify
from core.feature.prompt_loader import PromptConfig
from core.providers.base import ProviderResponse


class _FakeProvider:
    def __init__(self, response_text: str):
        self._response_text = response_text
        self.last_prompt = None

    def generate(self, prompt: str, **params) -> ProviderResponse:
        self.last_prompt = prompt
        return ProviderResponse(
            text=self._response_text,
            input_tokens=10,
            output_tokens=5,
            latency_ms=1.0,
        )


def _prompt_config():
    return PromptConfig(
        version="v1",
        timestamp="2026-07-14T00:00:00Z",
        system_prompt="Classify the email into billing/technical/account/general.",
        few_shot_examples=[],
    )


def test_classify_returns_classification_result():
    response_text = json.dumps({"category": "billing", "summary": "Invoice issue"})
    provider = _FakeProvider(response_text)

    result = classify("My invoice is wrong", _prompt_config(), provider)

    assert isinstance(result, ClassificationResult)
    assert result.category == "billing"
    assert result.summary == "Invoice issue"
    assert "My invoice is wrong" in provider.last_prompt


def test_classify_rejects_invalid_category():
    response_text = json.dumps({"category": "not-a-real-category", "summary": "x"})
    provider = _FakeProvider(response_text)

    with pytest.raises(ValidationError):
        classify("Some email", _prompt_config(), provider)

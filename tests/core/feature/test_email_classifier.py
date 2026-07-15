import json

import pytest
from pydantic import ValidationError

from core.feature.email_classifier import ClassificationResult, classify
from core.feature.prompt_loader import PromptConfig
from core.llm.client import LLMResponse


class _FakeClient:
    def __init__(self, response_text: str):
        self._response_text = response_text
        self.last_prompt = None

    def generate(self, prompt: str, **params) -> LLMResponse:
        self.last_prompt = prompt
        return LLMResponse(
            text=self._response_text,
            input_tokens=10,
            output_tokens=5,
            latency_ms=1.0,
        )


def _prompt_config():
    return PromptConfig(
        version="v1",
        timestamp="2026-07-14T00:00:00Z",
        system_prompt="Classify the email into one of the 5 NoteFlow support categories.",
        few_shot_examples=[],
    )


def test_classify_returns_classification_result():
    response_text = json.dumps(
        {"category": "billing_inquiry", "summary": "Invoice issue"}
    )
    client = _FakeClient(response_text)

    result = classify("My invoice is wrong", _prompt_config(), client)

    assert isinstance(result, ClassificationResult)
    assert result.category == "billing_inquiry"
    assert result.summary == "Invoice issue"
    assert "My invoice is wrong" in client.last_prompt


def test_classify_rejects_invalid_category():
    response_text = json.dumps({"category": "not-a-real-category", "summary": "x"})
    client = _FakeClient(response_text)

    with pytest.raises(ValidationError):
        classify("Some email", _prompt_config(), client)

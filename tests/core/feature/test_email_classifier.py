import json

import pytest

from core.feature.email_classifier import (
    ClassificationError,
    ClassificationResult,
    aclassify,
    classify,
)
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

    async def agenerate(self, prompt: str, **params) -> LLMResponse:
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
    assert result.raw_output == response_text
    assert result.input_tokens == 10
    assert result.output_tokens == 5
    assert result.latency_ms == 1.0
    assert "My invoice is wrong" in client.last_prompt


def test_classify_rejects_invalid_category():
    response_text = json.dumps({"category": "not-a-real-category", "summary": "x"})
    client = _FakeClient(response_text)

    with pytest.raises(ClassificationError):
        classify("Some email", _prompt_config(), client)


def test_classify_rejects_malformed_json():
    client = _FakeClient("not valid json{{{")

    with pytest.raises(ClassificationError):
        classify("Some email", _prompt_config(), client)


def test_classify_rejects_missing_required_field():
    response_text = json.dumps({"category": "billing_inquiry"})  # summary 누락
    client = _FakeClient(response_text)

    with pytest.raises(ClassificationError):
        classify("Some email", _prompt_config(), client)


async def test_aclassify_returns_classification_result():
    response_text = json.dumps(
        {"category": "technical_issue", "summary": "App crash"}
    )
    client = _FakeClient(response_text)

    result = await aclassify("The app crashed", _prompt_config(), client)

    assert isinstance(result, ClassificationResult)
    assert result.category == "technical_issue"
    assert result.summary == "App crash"
    assert result.raw_output == response_text


async def test_aclassify_rejects_malformed_json():
    client = _FakeClient("not valid json{{{")

    with pytest.raises(ClassificationError):
        await aclassify("Some email", _prompt_config(), client)

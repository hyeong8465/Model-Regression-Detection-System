import json
from pathlib import Path

from core.feature.email_classifier import classify
from core.feature.prompt_loader import load_prompt_config
from core.llm.client import LLMResponse

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"


class _FakeClient:
    def generate(self, prompt: str, **params) -> LLMResponse:
        return LLMResponse(
            text=json.dumps(
                {"category": "technical_issue", "summary": "App crash"}
            ),
            input_tokens=1,
            output_tokens=1,
            latency_ms=1.0,
        )


def test_v1_prompt_loads_and_classifies_end_to_end():
    prompt_config = load_prompt_config(PROMPTS_DIR / "v1.yaml")

    result = classify("The app keeps crashing.", prompt_config, _FakeClient())

    assert result.category == "technical_issue"
    assert result.raw_output == json.dumps(
        {"category": "technical_issue", "summary": "App crash"}
    )

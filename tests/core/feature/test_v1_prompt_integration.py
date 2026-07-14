import json
from pathlib import Path

from core.feature.email_classifier import classify
from core.feature.prompt_loader import load_prompt_config
from core.providers.base import ProviderResponse

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"


class _FakeProvider:
    def generate(self, prompt: str, **params) -> ProviderResponse:
        return ProviderResponse(
            text=json.dumps({"category": "technical", "summary": "App crash"}),
            input_tokens=1,
            output_tokens=1,
            latency_ms=1.0,
        )


def test_v1_prompt_loads_and_classifies_end_to_end():
    prompt_config = load_prompt_config(PROMPTS_DIR / "v1.yaml")

    result = classify("The app keeps crashing.", prompt_config, _FakeProvider())

    assert result.category == "technical"

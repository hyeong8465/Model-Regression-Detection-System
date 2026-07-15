import json
from typing import Literal

from pydantic import BaseModel

from core.feature.prompt_loader import PromptConfig
from core.llm.client import OpenRouterClient


class ClassificationResult(BaseModel):
    category: Literal[
        "refund_request",
        "technical_issue",
        "cancellation_request",
        "product_inquiry",
        "billing_inquiry",
    ]
    summary: str


def classify(
    email_text: str, prompt_config: PromptConfig, client: OpenRouterClient
) -> ClassificationResult:
    prompt = _build_prompt(email_text, prompt_config)
    response = client.generate(prompt)
    raw = json.loads(response.text)
    return ClassificationResult(**raw)


def _build_prompt(email_text: str, prompt_config: PromptConfig) -> str:
    lines = [prompt_config.system_prompt]
    for example in prompt_config.few_shot_examples:
        lines.append(f"Email: {example.input}")
        lines.append(f"Response: {example.output}")
    lines.append(f"Email: {email_text}")
    lines.append("Response:")
    return "\n".join(lines)

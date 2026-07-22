import json
from typing import Literal

from pydantic import BaseModel, ValidationError

from core.feature.prompt_loader import PromptConfig
from core.llm.client import LLMClient, LLMResponse


class ClassificationResult(BaseModel):
    category: Literal[
        "refund_request",
        "technical_issue",
        "cancellation_request",
        "product_inquiry",
        "billing_inquiry",
    ]
    summary: str
    raw_output: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class ClassificationError(Exception):
    """Raised when the LLM output can't be parsed into a ClassificationResult."""


def _parse_result(response: LLMResponse) -> ClassificationResult:
    try:
        raw = json.loads(response.text)
        return ClassificationResult(
            **raw,
            raw_output=response.text,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
        )
    except (json.JSONDecodeError, TypeError, ValidationError) as exc:
        raise ClassificationError(f"Failed to parse classification output: {exc}") from exc


def classify(
    email_text: str, prompt_config: PromptConfig, client: LLMClient
) -> ClassificationResult:
    prompt = _build_prompt(email_text, prompt_config)
    return _parse_result(client.generate(prompt))


async def aclassify(
    email_text: str, prompt_config: PromptConfig, client: LLMClient
) -> ClassificationResult:
    prompt = _build_prompt(email_text, prompt_config)
    return _parse_result(await client.agenerate(prompt))


def _build_prompt(email_text: str, prompt_config: PromptConfig) -> str:
    lines = [prompt_config.system_prompt]
    for example in prompt_config.few_shot_examples:
        lines.append(f"Email: {example.input}")
        lines.append(f"Response: {example.output}")
    lines.append(f"Email: {email_text}")
    lines.append("Response:")
    return "\n".join(lines)

from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams

from core.llm.client import LLMClient, LLMError
from core.llm.retry import with_retry, with_retry_async

SUMMARY_RELEVANCE_CRITERIA = (
    "Evaluate whether the actual_output summary accurately and concisely captures "
    "the key request/issue in the input email, without adding unstated details or "
    "missing the customer's main point."
)


class LLMEvalModel(DeepEvalBaseLLM):
    def __init__(self, client: LLMClient):
        self._client = client

    def load_model(self):
        return self._client

    def generate(self, prompt: str) -> str:
        response = with_retry(lambda: self._client.generate(prompt), exceptions=(LLMError,))
        return response.text

    async def a_generate(self, prompt: str) -> str:
        response = await with_retry_async(
            lambda: self._client.agenerate(prompt), exceptions=(LLMError,)
        )
        return response.text

    def get_model_name(self) -> str:
        return self._client.model_id


def _build_metric(judge_client: LLMClient) -> GEval:
    return GEval(
        name="Summary Relevance",
        criteria=SUMMARY_RELEVANCE_CRITERIA,
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=LLMEvalModel(judge_client),
    )


def _scale_to_five(score: float) -> float:
    return round(score * 4 + 1, 1)


def score_summary(email_text: str, actual_summary: str, judge_client: LLMClient) -> float:
    metric = _build_metric(judge_client)
    test_case = LLMTestCase(input=email_text, actual_output=actual_summary)
    metric.measure(test_case)
    return _scale_to_five(metric.score)


async def ascore_summary(email_text: str, actual_summary: str, judge_client: LLMClient) -> float:
    metric = _build_metric(judge_client)
    test_case = LLMTestCase(input=email_text, actual_output=actual_summary)
    await metric.a_measure(test_case)
    return _scale_to_five(metric.score)


def compute_case_pass(category_match: bool, summary_score: float) -> bool:
    return category_match and summary_score >= 3

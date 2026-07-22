import pytest

from core.eval.scoring import (
    LLMEvalModel,
    ascore_summary,
    compute_case_pass,
    score_summary,
)
from core.llm.client import LLMError, LLMResponse


class _FakeClient:
    def __init__(self, responses=None, error_count=0, model_id="anthropic/claude-3.5-haiku"):
        self._responses = list(responses or [])
        self._error_count = error_count
        self._calls = 0
        self.model_id = model_id

    def generate(self, prompt, **params):
        self._calls += 1
        if self._calls <= self._error_count:
            raise LLMError("boom")
        return LLMResponse(
            text=self._responses.pop(0), input_tokens=1, output_tokens=1, latency_ms=1.0
        )

    async def agenerate(self, prompt, **params):
        self._calls += 1
        if self._calls <= self._error_count:
            raise LLMError("boom")
        return LLMResponse(
            text=self._responses.pop(0), input_tokens=1, output_tokens=1, latency_ms=1.0
        )


def test_llm_eval_model_generate_delegates_to_client():
    client = _FakeClient(responses=["judge response"])
    adapter = LLMEvalModel(client)

    result = adapter.generate("judge this")

    assert result == "judge response"


def test_llm_eval_model_generate_retries_on_llm_error(mocker):
    mocker.patch("core.llm.retry.time.sleep")
    client = _FakeClient(responses=["judge response"], error_count=2)
    adapter = LLMEvalModel(client)

    result = adapter.generate("judge this")

    assert result == "judge response"
    assert client._calls == 3


async def test_llm_eval_model_a_generate_delegates_to_client():
    client = _FakeClient(responses=["judge response"])
    adapter = LLMEvalModel(client)

    result = await adapter.a_generate("judge this")

    assert result == "judge response"


async def test_llm_eval_model_a_generate_retries_on_llm_error(mocker):
    mocker.patch("core.llm.retry.asyncio.sleep", new_callable=mocker.AsyncMock)
    client = _FakeClient(responses=["judge response"], error_count=1)
    adapter = LLMEvalModel(client)

    result = await adapter.a_generate("judge this")

    assert result == "judge response"
    assert client._calls == 2


def test_llm_eval_model_get_model_name_returns_client_model_id():
    client = _FakeClient(model_id="anthropic/claude-3.5-haiku")
    adapter = LLMEvalModel(client)

    assert adapter.get_model_name() == "anthropic/claude-3.5-haiku"


def test_compute_case_pass_requires_both_category_match_and_score():
    assert compute_case_pass(category_match=True, summary_score=4.0) is True
    assert compute_case_pass(category_match=True, summary_score=2.9) is False
    assert compute_case_pass(category_match=False, summary_score=5.0) is False


def test_score_summary_scales_geval_score_to_five_point_scale(mocker):
    mock_metric = mocker.Mock()
    mock_metric.measure.return_value = None
    mock_metric.score = 0.75
    mocker.patch("core.eval.scoring.GEval", return_value=mock_metric)
    client = _FakeClient()

    result = score_summary("email text", "a summary", client)

    assert result == pytest.approx(4.0)
    mock_metric.measure.assert_called_once()


async def test_ascore_summary_scales_geval_score_to_five_point_scale(mocker):
    mock_metric = mocker.Mock()
    mock_metric.a_measure = mocker.AsyncMock(return_value=None)
    mock_metric.score = 0.0
    mocker.patch("core.eval.scoring.GEval", return_value=mock_metric)
    client = _FakeClient()

    result = await ascore_summary("email text", "a summary", client)

    assert result == pytest.approx(1.0)
    mock_metric.a_measure.assert_awaited_once()

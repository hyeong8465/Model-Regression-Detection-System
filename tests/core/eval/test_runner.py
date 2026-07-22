import json

import pytest

from core.dataset.golden_dataset import TestCase
from core.eval.runner import run_evaluation
from core.feature.prompt_loader import PromptConfig
from core.llm.client import LLMError, LLMResponse
from core.storage.db import get_latest_run, init_db


class _FakeLLMClient:
    def __init__(self, model_id, responses=None, error_count=0):
        self.model_id = model_id
        self._responses = list(responses or [])
        self._error_count = error_count
        self.call_count = 0

    async def agenerate(self, prompt, **params):
        self.call_count += 1
        if self.call_count <= self._error_count:
            raise LLMError("boom")
        text = self._responses.pop(0)
        return LLMResponse(text=text, input_tokens=10, output_tokens=5, latency_ms=50.0)


def _prompt_config():
    return PromptConfig(
        version="v1",
        timestamp="2026-07-20T00:00:00Z",
        system_prompt="Classify the email.",
        few_shot_examples=[],
    )


def _test_case(case_id="TC001", category="billing_inquiry"):
    return TestCase(
        id=case_id,
        input="My invoice looks wrong.",
        expected_categories=[category],
        expected_summary="Customer questions an invoice.",
        difficulty="",
        notes="fixture",
    )


def _response_text(category, summary):
    return json.dumps({"category": category, "summary": summary})


async def test_run_evaluation_first_run_has_no_baseline(tmp_path, mocker):
    mocker.patch("core.eval.runner.ascore_summary", mocker.AsyncMock(return_value=4.0))
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    client = _FakeLLMClient(
        "openai/gpt-4o-mini",
        responses=[_response_text("billing_inquiry", "Invoice question")],
    )
    judge_client = _FakeLLMClient("anthropic/claude-3.5-haiku")

    comparison = await run_evaluation(
        _prompt_config(), [_test_case()], client, judge_client, db_path, dataset_version="v1"
    )

    assert comparison.status == "baseline"
    assert comparison.is_baseline is True
    assert comparison.overall_pass_rate == 1.0

    saved = get_latest_run(db_path, dataset_version="v1")
    assert saved is not None
    assert saved.case_results[0].case_pass is True
    assert saved.case_results[0].expected_category == "billing_inquiry"


async def test_run_evaluation_second_run_compares_against_baseline(tmp_path, mocker):
    mocker.patch("core.eval.runner.ascore_summary", mocker.AsyncMock(return_value=4.0))
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    dataset = [_test_case()]

    client_1 = _FakeLLMClient(
        "openai/gpt-4o-mini", responses=[_response_text("billing_inquiry", "Invoice question")]
    )
    await run_evaluation(
        _prompt_config(), dataset, client_1, _FakeLLMClient("anthropic/claude-3.5-haiku"),
        db_path, dataset_version="v1",
    )

    client_2 = _FakeLLMClient(
        "openai/gpt-4o-mini", responses=[_response_text("product_inquiry", "Wrong category")]
    )
    comparison = await run_evaluation(
        _prompt_config(), dataset, client_2, _FakeLLMClient("anthropic/claude-3.5-haiku"),
        db_path, dataset_version="v1",
    )

    assert comparison.is_baseline is False
    assert comparison.regressions == ["TC001"]
    assert comparison.status == "critical"


async def test_run_evaluation_retries_classification_then_succeeds(tmp_path, mocker):
    mocker.patch("core.eval.runner.ascore_summary", mocker.AsyncMock(return_value=4.0))
    mocker.patch("core.llm.retry.asyncio.sleep", new_callable=mocker.AsyncMock)
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    client = _FakeLLMClient(
        "openai/gpt-4o-mini",
        responses=[_response_text("billing_inquiry", "Invoice question")],
        error_count=2,
    )

    comparison = await run_evaluation(
        _prompt_config(), [_test_case()], client, _FakeLLMClient("anthropic/claude-3.5-haiku"),
        db_path, dataset_version="v1",
    )

    assert comparison.overall_pass_rate == 1.0
    assert client.call_count == 3


async def test_run_evaluation_records_error_case_after_exhausting_classification_retries(
    tmp_path, mocker
):
    mocker.patch("core.eval.runner.ascore_summary", mocker.AsyncMock(return_value=4.0))
    mocker.patch("core.llm.retry.asyncio.sleep", new_callable=mocker.AsyncMock)
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    client = _FakeLLMClient("openai/gpt-4o-mini", responses=[], error_count=99)

    comparison = await run_evaluation(
        _prompt_config(), [_test_case()], client, _FakeLLMClient("anthropic/claude-3.5-haiku"),
        db_path, dataset_version="v1",
    )

    assert comparison.error_rate == 1.0
    assert comparison.status == "inconclusive"
    assert client.call_count == 3


async def test_run_evaluation_records_error_case_when_judge_call_fails(tmp_path, mocker):
    mocker.patch(
        "core.eval.runner.ascore_summary", mocker.AsyncMock(side_effect=LLMError("judge down"))
    )
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    client = _FakeLLMClient(
        "openai/gpt-4o-mini", responses=[_response_text("billing_inquiry", "Invoice question")]
    )

    comparison = await run_evaluation(
        _prompt_config(), [_test_case()], client, _FakeLLMClient("anthropic/claude-3.5-haiku"),
        db_path, dataset_version="v1",
    )

    assert comparison.error_rate == 1.0
    saved = get_latest_run(db_path, dataset_version="v1")
    assert saved.case_results[0].actual_category == "billing_inquiry"
    assert saved.case_results[0].status == "error"


async def test_run_evaluation_computes_drift_once_seven_runs_exist(tmp_path, mocker):
    mocker.patch("core.eval.runner.ascore_summary", mocker.AsyncMock(return_value=4.0))
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    dataset = [_test_case()]

    for _ in range(6):
        client = _FakeLLMClient(
            "openai/gpt-4o-mini",
            responses=[_response_text("billing_inquiry", "Invoice question")],
        )
        comparison = await run_evaluation(
            _prompt_config(), dataset, client, _FakeLLMClient("anthropic/claude-3.5-haiku"),
            db_path, dataset_version="v1",
        )
        assert comparison.drift is None

    client_7 = _FakeLLMClient(
        "openai/gpt-4o-mini", responses=[_response_text("billing_inquiry", "Invoice question")]
    )
    comparison = await run_evaluation(
        _prompt_config(), dataset, client_7, _FakeLLMClient("anthropic/claude-3.5-haiku"),
        db_path, dataset_version="v1",
    )

    assert comparison.drift is not None
    assert comparison.drift.window_size == 7
    assert comparison.drift.rolling_avg == pytest.approx(1.0)


async def test_run_evaluation_isolates_non_llm_error_judge_failure_to_one_case(tmp_path, mocker):
    mocker.patch(
        "core.eval.runner.ascore_summary",
        mocker.AsyncMock(side_effect=[ValueError("deepeval parse error"), 4.0]),
    )
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    dataset = [
        _test_case("TC001", "billing_inquiry"),
        _test_case("TC002", "technical_issue"),
    ]
    client = _FakeLLMClient(
        "openai/gpt-4o-mini",
        responses=[
            _response_text("billing_inquiry", "Invoice question"),
            _response_text("technical_issue", "Bug report"),
        ],
    )

    comparison = await run_evaluation(
        _prompt_config(), dataset, client, _FakeLLMClient("anthropic/claude-3.5-haiku"),
        db_path, dataset_version="v1",
    )

    assert comparison is not None
    saved = get_latest_run(db_path, dataset_version="v1")
    results_by_id = {c.case_id: c for c in saved.case_results}
    assert set(results_by_id) == {"TC001", "TC002"}

    errored = [c for c in results_by_id.values() if c.status == "error"]
    scored = [c for c in results_by_id.values() if c.status == "scored"]
    assert len(errored) == 1
    assert len(scored) == 1
    assert scored[0].case_pass is True


async def test_run_evaluation_runs_multiple_cases_concurrently(tmp_path, mocker):
    mocker.patch("core.eval.runner.ascore_summary", mocker.AsyncMock(return_value=4.0))
    db_path = tmp_path / "eval.db"
    init_db(db_path)
    dataset = [
        _test_case("TC001", "billing_inquiry"),
        _test_case("TC002", "technical_issue"),
    ]
    client = _FakeLLMClient(
        "openai/gpt-4o-mini",
        responses=[
            _response_text("billing_inquiry", "Invoice question"),
            _response_text("technical_issue", "Bug report"),
        ],
    )

    comparison = await run_evaluation(
        _prompt_config(), dataset, client, _FakeLLMClient("anthropic/claude-3.5-haiku"),
        db_path, dataset_version="v1",
    )

    assert comparison.overall_pass_rate == 1.0
    saved = get_latest_run(db_path, dataset_version="v1")
    assert {c.case_id for c in saved.case_results} == {"TC001", "TC002"}

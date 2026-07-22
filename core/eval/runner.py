import asyncio
import uuid
from datetime import datetime, timezone
from pathlib import Path

from core.dataset.golden_dataset import TestCase
from core.eval.config import (
    DEFAULT_CRITICAL_THRESHOLD,
    DEFAULT_DRIFT_FLOOR,
    DEFAULT_ERROR_RATE_THRESHOLD,
    DEFAULT_WARNING_THRESHOLD,
)
from core.eval.diff import compare_runs, compute_drift
from core.eval.models import CaseResult, ComparisonResult, RunResult
from core.eval.scoring import ascore_summary, compute_case_pass
from core.feature.email_classifier import ClassificationError, aclassify
from core.feature.prompt_loader import PromptConfig
from core.llm.client import LLMClient, LLMError
from core.llm.retry import with_retry_async
from core.storage.db import get_last_n_runs, get_latest_run, save_run

DRIFT_WINDOW_SIZE = 7


async def run_evaluation(
    prompt_config: PromptConfig,
    dataset: list[TestCase],
    client: LLMClient,
    judge_client: LLMClient,
    db_path: str | Path,
    dataset_version: str,
    warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
    critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
    drift_floor: float = DEFAULT_DRIFT_FLOOR,
    error_rate_threshold: float = DEFAULT_ERROR_RATE_THRESHOLD,
    max_retries: int = 3,
) -> ComparisonResult:
    case_results = list(
        await asyncio.gather(
            *[
                _run_case(case, prompt_config, client, judge_client, max_retries)
                for case in dataset
            ]
        )
    )

    run_result = _build_run_result(case_results, prompt_config, client, judge_client, dataset_version)

    baseline = get_latest_run(db_path, dataset_version)

    prior_runs = get_last_n_runs(db_path, dataset_version, n=DRIFT_WINDOW_SIZE - 1)
    window = [*prior_runs, run_result]
    drift = compute_drift(window, drift_floor) if len(window) == DRIFT_WINDOW_SIZE else None

    comparison = compare_runs(
        run_result,
        baseline,
        warning_threshold=warning_threshold,
        critical_threshold=critical_threshold,
        error_rate_threshold=error_rate_threshold,
        drift=drift,
    )

    save_run(db_path, run_result, status=comparison.status, drift=drift)

    return comparison


async def _run_case(
    case: TestCase,
    prompt_config: PromptConfig,
    client: LLMClient,
    judge_client: LLMClient,
    max_retries: int,
) -> CaseResult:
    expected_category = case.expected_categories[0]

    try:
        result = await with_retry_async(
            lambda: aclassify(case.input, prompt_config, client),
            exceptions=(LLMError, ClassificationError),
            max_retries=max_retries,
        )
    except (LLMError, ClassificationError) as exc:
        return CaseResult(
            case_id=case.id,
            status="error",
            category_match=None,
            summary_score=None,
            case_pass=None,
            expected_category=expected_category,
            actual_category=None,
            actual_summary=None,
            raw_output=None,
            latency_ms=None,
            input_tokens=None,
            output_tokens=None,
            error_message=str(exc),
        )

    # Note: ascore_summary() already retries internally inside LLMEvalModel
    # (Task 7) — it must NOT be wrapped in another with_retry_async layer here,
    # or a judge failure could trigger up to 3x3=9 calls instead of a bounded 3.
    #
    # Broad `except Exception` (deliberately, unlike elsewhere in this codebase):
    # ascore_summary() calls into the third-party deepeval library's
    # GEval.a_measure(), which can raise exception types we don't control
    # (parse errors, validation errors, etc.) beyond just LLMError. Since
    # run_evaluation() runs cases concurrently via asyncio.gather without
    # return_exceptions=True, any exception that escapes _run_case aborts the
    # entire batch — discarding every other case's results. _run_case must
    # guarantee no single case's judge failure can take down the whole run.
    try:
        summary_score = await ascore_summary(case.input, result.summary, judge_client)
    except Exception as exc:
        return CaseResult(
            case_id=case.id,
            status="error",
            category_match=None,
            summary_score=None,
            case_pass=None,
            expected_category=expected_category,
            actual_category=result.category,
            actual_summary=result.summary,
            raw_output=result.raw_output,
            latency_ms=result.latency_ms,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            error_message=str(exc),
        )

    category_match = result.category in case.expected_categories
    case_pass = compute_case_pass(category_match, summary_score)

    return CaseResult(
        case_id=case.id,
        status="scored",
        category_match=category_match,
        summary_score=summary_score,
        case_pass=case_pass,
        expected_category=expected_category,
        actual_category=result.category,
        actual_summary=result.summary,
        raw_output=result.raw_output,
        latency_ms=result.latency_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        error_message=None,
    )


def _build_run_result(
    case_results: list[CaseResult],
    prompt_config: PromptConfig,
    client: LLMClient,
    judge_client: LLMClient,
    dataset_version: str,
) -> RunResult:
    total = len(case_results)
    error_count = sum(1 for c in case_results if c.status == "error")
    pass_count = sum(1 for c in case_results if c.case_pass is True)

    return RunResult(
        run_id=str(uuid.uuid4()),
        prompt_version=prompt_config.version,
        dataset_version=dataset_version,
        model_id=client.model_id,
        judge_model_id=judge_client.model_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        case_results=case_results,
        overall_pass_rate=pass_count / total,
        error_rate=error_count / total,
    )

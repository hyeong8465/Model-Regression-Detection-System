from typing import Literal

from pydantic import BaseModel


class CaseResult(BaseModel):
    case_id: str
    status: Literal["scored", "error"]
    category_match: bool | None
    summary_score: float | None
    case_pass: bool | None
    expected_category: str
    actual_category: str | None
    actual_summary: str | None
    raw_output: str | None
    latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    error_message: str | None


class RunResult(BaseModel):
    run_id: str
    prompt_version: str
    dataset_version: str
    model_id: str
    judge_model_id: str
    timestamp: str
    case_results: list[CaseResult]
    overall_pass_rate: float
    error_rate: float


class DriftResult(BaseModel):
    rolling_avg: float
    window_size: int
    is_drifting: bool


class ComparisonResult(BaseModel):
    current_run_id: str
    baseline_run_id: str | None
    is_baseline: bool
    overall_pass_rate: float
    pass_rate_delta: float | None
    per_category_delta: dict[str, float] | None
    regressions: list[str]
    improvements: list[str]
    status: Literal["baseline", "pass", "warning", "critical", "inconclusive"]
    error_rate: float
    drift: DriftResult | None

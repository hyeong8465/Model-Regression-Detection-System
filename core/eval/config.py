import os

from pydantic import BaseModel

from core.llm.client import LLMClient

DEFAULT_WARNING_THRESHOLD = 0.03
DEFAULT_CRITICAL_THRESHOLD = 0.08
DEFAULT_DRIFT_FLOOR = 0.90
DEFAULT_ERROR_RATE_THRESHOLD = 0.10


class EvalThresholds(BaseModel):
    warning_threshold: float = DEFAULT_WARNING_THRESHOLD
    critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD
    drift_floor: float = DEFAULT_DRIFT_FLOOR
    error_rate_threshold: float = DEFAULT_ERROR_RATE_THRESHOLD


def load_thresholds_from_env() -> EvalThresholds:
    return EvalThresholds(
        warning_threshold=float(os.environ.get("WARNING_THRESHOLD", DEFAULT_WARNING_THRESHOLD)),
        critical_threshold=float(
            os.environ.get("CRITICAL_THRESHOLD", DEFAULT_CRITICAL_THRESHOLD)
        ),
        drift_floor=float(os.environ.get("DRIFT_FLOOR", DEFAULT_DRIFT_FLOOR)),
        error_rate_threshold=float(
            os.environ.get("ERROR_RATE_THRESHOLD", DEFAULT_ERROR_RATE_THRESHOLD)
        ),
    )


def load_judge_client_from_env() -> LLMClient:
    judge_model_id = os.environ["JUDGE_MODEL_ID"]
    api_key = os.environ["OPENROUTER_API_KEY"]
    return LLMClient(model_id=judge_model_id, api_key=api_key)

from core.eval.config import EvalThresholds, load_judge_client_from_env, load_thresholds_from_env
from core.llm.client import LLMClient


def test_load_judge_client_from_env_returns_llm_client(monkeypatch):
    monkeypatch.setenv("JUDGE_MODEL_ID", "anthropic/claude-3.5-haiku")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key")

    client = load_judge_client_from_env()

    assert isinstance(client, LLMClient)
    assert client.model_id == "anthropic/claude-3.5-haiku"


def test_load_thresholds_from_env_uses_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("WARNING_THRESHOLD", raising=False)
    monkeypatch.delenv("CRITICAL_THRESHOLD", raising=False)
    monkeypatch.delenv("DRIFT_FLOOR", raising=False)
    monkeypatch.delenv("ERROR_RATE_THRESHOLD", raising=False)

    thresholds = load_thresholds_from_env()

    assert thresholds == EvalThresholds(
        warning_threshold=0.03,
        critical_threshold=0.08,
        drift_floor=0.90,
        error_rate_threshold=0.10,
    )


def test_load_thresholds_from_env_reads_overrides(monkeypatch):
    monkeypatch.setenv("WARNING_THRESHOLD", "0.05")
    monkeypatch.setenv("CRITICAL_THRESHOLD", "0.12")
    monkeypatch.setenv("DRIFT_FLOOR", "0.85")
    monkeypatch.setenv("ERROR_RATE_THRESHOLD", "0.20")

    thresholds = load_thresholds_from_env()

    assert thresholds.warning_threshold == 0.05
    assert thresholds.critical_threshold == 0.12
    assert thresholds.drift_floor == 0.85
    assert thresholds.error_rate_threshold == 0.20

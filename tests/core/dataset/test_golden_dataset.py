import json

import pytest
from pydantic import ValidationError

from core.dataset.golden_dataset import TestCase, load_golden_dataset


def _write_dataset(tmp_path, cases):
    path = tmp_path / "v1.json"
    path.write_text(
        json.dumps(
            {"version": "v1", "timestamp": "2026-07-14T00:00:00Z", "cases": cases}
        ),
        encoding="utf-8",
    )
    return path


def test_load_golden_dataset_parses_valid_json(tmp_path):
    cases = [
        {
            "id": "TC001",
            "input": "I was charged twice this month.",
            "expected_categories": ["billing_inquiry"],
            "expected_summary": "Customer reports a duplicate charge.",
            "difficulty": "",
            "notes": "",
        },
        {
            "id": "TC002",
            "input": "Cancel my subscription and refund me.",
            "expected_categories": ["cancellation_request", "refund_request"],
            "expected_summary": "Customer wants to cancel and get a refund.",
            "difficulty": "ambiguous",
            "notes": "Both categories acceptable.",
        },
    ]
    path = _write_dataset(tmp_path, cases)

    result = load_golden_dataset(path)

    assert len(result) == 2
    assert all(isinstance(c, TestCase) for c in result)
    assert result[0].id == "TC001"
    assert result[0].expected_categories == ["billing_inquiry"]
    assert result[1].expected_categories == ["cancellation_request", "refund_request"]
    assert result[1].difficulty == "ambiguous"


def test_load_golden_dataset_rejects_invalid_category(tmp_path):
    cases = [
        {
            "id": "TC001",
            "input": "Some email",
            "expected_categories": ["not_a_real_category"],
            "expected_summary": "x",
            "difficulty": "",
            "notes": "",
        },
    ]
    path = _write_dataset(tmp_path, cases)

    with pytest.raises(ValidationError):
        load_golden_dataset(path)


def test_load_golden_dataset_rejects_empty_expected_categories(tmp_path):
    cases = [
        {
            "id": "TC001",
            "input": "Some email",
            "expected_categories": [],
            "expected_summary": "x",
            "difficulty": "",
            "notes": "",
        },
    ]
    path = _write_dataset(tmp_path, cases)

    with pytest.raises(ValidationError):
        load_golden_dataset(path)

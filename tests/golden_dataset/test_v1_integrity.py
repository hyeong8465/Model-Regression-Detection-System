from collections import Counter
from pathlib import Path

from core.dataset.golden_dataset import load_golden_dataset

DATASET_PATH = Path(__file__).resolve().parents[2] / "golden_dataset" / "v1.json"

ALLOWED_DIFFICULTIES = {"", "ambiguous", "short", "noisy", "mixed_language", "sarcastic"}
EXPECTED_CATEGORIES = {
    "refund_request",
    "technical_issue",
    "cancellation_request",
    "product_inquiry",
    "billing_inquiry",
}


def test_v1_has_exactly_fifty_cases():
    cases = load_golden_dataset(DATASET_PATH)
    assert len(cases) == 50


def test_v1_has_unique_ids():
    cases = load_golden_dataset(DATASET_PATH)
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))


def test_v1_has_ten_cases_per_primary_category():
    cases = load_golden_dataset(DATASET_PATH)
    primary_counts = Counter(c.expected_categories[0] for c in cases)
    assert primary_counts == {category: 10 for category in EXPECTED_CATEGORIES}


def test_v1_difficulty_tags_are_allowed_values():
    cases = load_golden_dataset(DATASET_PATH)
    for case in cases:
        assert case.difficulty in ALLOWED_DIFFICULTIES

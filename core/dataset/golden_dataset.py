import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class TestCase(BaseModel):
    id: str
    input: str
    expected_categories: list[
        Literal[
            "refund_request",
            "technical_issue",
            "cancellation_request",
            "product_inquiry",
            "billing_inquiry",
        ]
    ] = Field(min_length=1)
    expected_summary: str
    difficulty: str
    notes: str


def load_golden_dataset(path: str | Path) -> list[TestCase]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [TestCase(**case) for case in raw["cases"]]

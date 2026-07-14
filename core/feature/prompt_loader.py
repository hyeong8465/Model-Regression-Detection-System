from pathlib import Path

import yaml
from pydantic import BaseModel


class FewShotExample(BaseModel):
    input: str
    output: str


class PromptConfig(BaseModel):
    version: str
    timestamp: str
    system_prompt: str
    few_shot_examples: list[FewShotExample] = []


def load_prompt_config(path: str | Path) -> PromptConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return PromptConfig(**raw)

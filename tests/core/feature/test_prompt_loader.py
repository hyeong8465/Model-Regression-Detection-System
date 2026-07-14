import pytest
from pydantic import ValidationError

from core.feature.prompt_loader import load_prompt_config


def test_load_prompt_config_parses_valid_yaml(tmp_path):
    yaml_content = """
version: "v1"
timestamp: "2026-07-14T00:00:00Z"
system_prompt: "Classify the email."
few_shot_examples:
  - input: "My invoice is wrong"
    output: '{"category": "billing", "summary": "Invoice dispute"}'
"""
    prompt_file = tmp_path / "v1.yaml"
    prompt_file.write_text(yaml_content, encoding="utf-8")

    config = load_prompt_config(prompt_file)

    assert config.version == "v1"
    assert config.system_prompt == "Classify the email."
    assert len(config.few_shot_examples) == 1
    assert config.few_shot_examples[0].input == "My invoice is wrong"


def test_load_prompt_config_rejects_missing_required_field(tmp_path):
    yaml_content = """
version: "v1"
timestamp: "2026-07-14T00:00:00Z"
"""
    prompt_file = tmp_path / "invalid.yaml"
    prompt_file.write_text(yaml_content, encoding="utf-8")

    with pytest.raises(ValidationError):
        load_prompt_config(prompt_file)

from pathlib import Path

import yaml

WORKFLOW_PATH = Path(".github/workflows/eval.yml")


def _load_workflow():
    with open(WORKFLOW_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_workflow_file_exists():
    assert WORKFLOW_PATH.exists()


def test_workflow_triggers_on_relevant_paths():
    workflow = _load_workflow()

    # PyYAML follows the YAML 1.1 core schema, where an unquoted `on:` key is
    # parsed as the boolean True rather than the string "on". This is real
    # PyYAML behavior (not a typo) -- see https://github.com/yaml/pyyaml/issues/376.
    trigger = workflow[True]
    assert "prompts/**" in trigger["pull_request"]["paths"]
    assert "golden_dataset/**" in trigger["pull_request"]["paths"]


def test_workflow_has_evaluate_job_with_required_permissions():
    workflow = _load_workflow()

    job = workflow["jobs"]["evaluate"]
    assert job["permissions"]["contents"] == "write"
    assert job["permissions"]["pull-requests"] == "write"


def test_workflow_evaluate_job_has_expected_steps():
    workflow = _load_workflow()

    steps = workflow["jobs"]["evaluate"]["steps"]
    step_texts = [str(step.get("uses", "")) + str(step.get("run", "")) for step in steps]

    assert any("actions/checkout" in text for text in step_texts)
    assert any("actions/setup-python" in text for text in step_texts)
    assert any("pip install -e" in text for text in step_texts)
    assert any("python cli.py run" in text for text in step_texts)
    assert any("git push" in text for text in step_texts)

"""Regression tests for files intended to be safe and useful in a public repository."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_LINK = re.compile(r"\[[^]]+\]\(([^)]+)\)")


def test_oof_artifact_does_not_republish_training_targets() -> None:
    header = (ROOT / "outputs" / "oof_predictions.csv").open(encoding="utf-8").readline()
    assert "ActualLogSalePrice" not in header


def test_recorded_command_contains_no_local_absolute_path() -> None:
    metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    command = metrics["command"]
    assert command.startswith("house-prices-train ")
    assert "/Users/" not in command
    assert "\\Users\\" not in command


def test_readme_local_links_resolve() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    local_targets = [
        target.split("#", maxsplit=1)[0]
        for target in MARKDOWN_LINK.findall(readme)
        if "://" not in target and not target.startswith("#")
    ]
    missing = [target for target in local_targets if not (ROOT / target).exists()]
    assert not missing, f"README contains missing local links: {missing}"

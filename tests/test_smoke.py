"""Smoke tests for ECHO-SAR repository skeleton and CLI."""

from __future__ import annotations

from typer.testing import CliRunner

from echo_sar_analysis import __version__ as analysis_version
from echo_sar_api import __version__ as api_version
from echo_sar_core import __version__ as core_version
from echo_sar_core.cli import app

runner = CliRunner()


def test_package_versions() -> None:
    """All workspace packages expose matching initial versions."""
    assert core_version == "1.0.0"
    assert analysis_version == "1.0.0"
    assert api_version == "1.0.0"


def test_cli_version() -> None:
    """CLI version command exits cleanly and prints version."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "echo-sar 1.0.0" in result.stdout


def test_cli_status() -> None:
    """CLI status command exits cleanly and reports readiness."""
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0
    assert "echo-sar-core ready" in result.stdout

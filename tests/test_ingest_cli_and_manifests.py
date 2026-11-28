"""Tests for manifests and `echo-sar ingest` CLI subcommands."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from echo_sar_core.cli import app
from echo_sar_core.ingest.manifest import load_manifest, verify_manifest_files

runner = CliRunner()
FIXTURES = Path(__file__).parent / "fixtures"


def test_cli_ingest_search_offline(tmp_path: Path) -> None:
    out_json = tmp_path / "search.json"
    res = runner.invoke(
        app,
        [
            "ingest",
            "search",
            "--bbox",
            "90.5,25.8,92.5,26.9",
            "--start",
            "2020-05-01T00:00:00Z",
            "--end",
            "2020-08-01T00:00:00Z",
            "--offline-fixture",
            str(FIXTURES / "cdse_stac_sample.json"),
            "--out",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert "Found 1 scenes." in res.stdout
    assert out_json.exists()


def test_cli_ingest_download_dry_run(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "ingest",
            "download",
            "--url",
            "https://example.test/file.tif",
            "--dest",
            str(tmp_path / "file.tif"),
            "--dry-run",
            "--size-bytes",
            "2097152",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert '"known_mb": 2.0' in res.stdout


def test_cli_ingest_manifest_and_validate_synthetic(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifests" / "India_demo.json"
    data_dir = tmp_path / "data"

    res = runner.invoke(
        app,
        [
            "ingest",
            "manifest",
            "--event-name",
            "India_demo",
            "--out-path",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "--sen1floods11-chip",
            "India_000001",
            "--synthetic-fallback",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert manifest_path.exists()

    manifest = load_manifest(manifest_path)
    assert manifest.synthetic_fallback is True
    assert len(manifest.assets) == 2
    assert verify_manifest_files(manifest, base_dir=data_dir) == 2

    val_res = runner.invoke(
        app,
        [
            "ingest",
            "validate",
            str(manifest_path),
            "--base-dir",
            str(data_dir),
        ],
    )
    assert val_res.exit_code == 0, val_res.stdout
    assert "Manifest OK: 2 assets verified" in val_res.stdout

"""Reproducible event manifest creation, loading, and verification."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from echo_sar_core.errors import EchoSarError
from echo_sar_core.ingest.downloader import compute_sha256, verify_checksum
from echo_sar_core.schemas import ManifestAsset, SceneManifest, SceneMetadata, SceneQuery


def create_manifest(
    event_name: str,
    out_path: Path,
    *,
    query: SceneQuery | None = None,
    scenes: list[SceneMetadata] | None = None,
    asset_specs: list[tuple[str, str, str, Path]] | None = None,
    base_dir: Path | None = None,
    synthetic_fallback: bool = False,
) -> SceneManifest:
    """Create and persist a reproducible JSON manifest for an ingested event.

    Each item in ``asset_specs`` is ``(scene_id, role, url, local_file_path)``.
    """
    assets: list[ManifestAsset] = []
    for scene_id, role, url, fpath in asset_specs or []:
        if not fpath.exists():
            raise EchoSarError(
                f"Cannot record missing asset in manifest: {fpath}",
                remediation="Download or generate the asset before creating the manifest.",
            )
        rel = str(fpath.relative_to(base_dir)) if base_dir is not None else str(fpath)
        assets.append(
            ManifestAsset(
                scene_id=scene_id,
                role=role,
                url=url,
                local_path=rel,
                sha256=compute_sha256(fpath),
                size_bytes=fpath.stat().st_size,
            )
        )

    manifest = SceneManifest(
        event_name=event_name,
        retrieval_date=datetime.now(tz=UTC),
        query=query,
        scenes=scenes or [],
        assets=assets,
        synthetic_fallback=synthetic_fallback,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest


def load_manifest(path: Path) -> SceneManifest:
    """Load and validate a SceneManifest JSON file."""
    return SceneManifest.model_validate_json(path.read_text(encoding="utf-8"))


def verify_manifest_files(manifest: SceneManifest, base_dir: Path | None = None) -> int:
    """Verify SHA-256 hashes of all assets listed in a manifest. Returns verified count."""
    for asset in manifest.assets:
        fpath = (base_dir / asset.local_path) if base_dir is not None else Path(asset.local_path)
        if not fpath.exists():
            raise EchoSarError(
                f"Manifest asset missing on disk: {fpath}",
                remediation=(
                    "Re-run `echo-sar ingest manifest` or `dvc pull` to restore cached data."
                ),
            )
        verify_checksum(fpath, expected_sha256=asset.sha256)
    return len(manifest.assets)

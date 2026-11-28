"""Resumable HTTP downloader with checksum verification, backoff, and dry-run sizing."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import httpx

from echo_sar_core.errors import ChecksumMismatchError, EchoSarError
from echo_sar_core.schemas import SceneMetadata

CHUNK_SIZE = 65536


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def compute_md5(path: Path) -> str:
    """Compute MD5 hex digest of a local file."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def estimate_download_size(scenes: list[SceneMetadata]) -> dict[str, float | int]:
    """Return total byte and megabyte estimate for a list of scenes (dry run)."""
    known_bytes = sum(s.size_bytes for s in scenes if s.size_bytes is not None)
    unknown_count = sum(1 for s in scenes if s.size_bytes is None)
    return {
        "scene_count": len(scenes),
        "known_bytes": known_bytes,
        "known_mb": round(known_bytes / (1024 * 1024), 3),
        "unknown_size_count": unknown_count,
    }


def verify_checksum(
    path: Path,
    expected_sha256: str | None = None,
    expected_md5: str | None = None,
) -> None:
    """Verify SHA-256 and/or MD5 checksums, raising ChecksumMismatchError on mismatch."""
    if expected_sha256 is not None:
        actual = compute_sha256(path)
        if actual.lower() != expected_sha256.lower():
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}",
                remediation=f"Delete {path} and re-download or verify source manifest hash.",
            )
    if expected_md5 is not None:
        actual_md5 = compute_md5(path)
        if actual_md5.lower() != expected_md5.lower():
            raise ChecksumMismatchError(
                f"MD5 mismatch for {path.name}: expected {expected_md5}, got {actual_md5}",
                remediation=f"Delete {path} and re-download or verify source manifest hash.",
            )


def download_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    expected_md5: str | None = None,
    resume: bool = True,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> Path:
    """Download a file with HTTP Range resume, rate-limit backoff, and hash verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=True)

    try:
        for attempt in range(max_retries):
            existing_size = dest.stat().st_size if (resume and dest.exists()) else 0
            headers = {"Range": f"bytes={existing_size}-"} if existing_size > 0 else {}
            try:
                with http.stream("GET", url, headers=headers) as resp:
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"Transient status {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    if resp.status_code == 416 and existing_size > 0:
                        break
                    resp.raise_for_status()
                    mode = "ab" if (resp.status_code == 206 and existing_size > 0) else "wb"
                    with dest.open(mode) as fh:
                        for chunk in resp.iter_bytes(chunk_size=CHUNK_SIZE):
                            fh.write(chunk)
                break
            except (httpx.HTTPError, OSError) as exc:
                if attempt == max_retries - 1:
                    raise EchoSarError(
                        f"Download failed after {max_retries} attempts for {url}: {exc}",
                        remediation="Check network/auth credentials or use cached/synthetic data.",
                    ) from exc
                time.sleep(backoff_base * (2**attempt))
    finally:
        if own_client:
            http.close()

    verify_checksum(dest, expected_sha256=expected_sha256, expected_md5=expected_md5)
    return dest

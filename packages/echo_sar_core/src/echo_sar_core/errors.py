"""Typed error hierarchy for ECHO-SAR with actionable remediation text."""

from __future__ import annotations


class EchoSarError(Exception):
    """Base exception for all ECHO-SAR core errors."""

    def __init__(self, message: str, remediation: str) -> None:
        self.message = message
        self.remediation = remediation
        super().__init__(f"{message} | Remediation: {remediation}")


class ChecksumMismatchError(EchoSarError):
    """Raised when a downloaded or cached file fails hash verification."""


class CorruptTileError(EchoSarError):
    """Raised when a raster tile cannot be opened, is truncated, or has zero area."""


class ExcessiveNodataError(EchoSarError):
    """Raised when a raster tile exceeds the allowed nodata/NaN pixel fraction."""


class InvalidCRSError(EchoSarError):
    """Raised when a raster tile has missing, invalid, or mismatched CRS/transform."""


class MissingPolarizationError(EchoSarError):
    """Raised when required SAR polarizations (e.g., VH) are absent."""


class IncompatiblePairError(EchoSarError):
    """Raised when pre/post SAR scenes violate orbit, temporal, or overlap constraints."""


class CatalogOfflineError(EchoSarError):
    """Raised when a catalog query fails and no offline fixture is available."""


class MissingTerrainLayerError(EchoSarError):
    """Raised when a terrain-masked evaluation runs without required DEM/HAND/JRC layers."""

"""Tests for linear-domain SAR speckle filters, ENL, and edge preservation."""

from __future__ import annotations

import numpy as np
import pytest

from echo_sar_core.speckle import (
    apply_speckle_filter,
    db_to_linear,
    edge_preservation_index,
    estimate_enl,
    generate_synthetic_speckle,
    linear_to_db,
    multitemporal_filter,
)


def test_db_linear_roundtrip() -> None:
    db = np.array([-25.0, -10.0, 0.0, 3.0], dtype=np.float32)
    recovered = linear_to_db(db_to_linear(db))
    np.testing.assert_allclose(recovered, db, atol=1e-4)


@pytest.mark.parametrize(
    "method",
    ["boxcar", "median", "lee", "refined_lee", "gamma_map", "frost", "nlm"],
)
def test_speckle_filters_reduce_variance_and_raise_enl(method: str) -> None:
    truth = np.full((64, 64), 0.1, dtype=np.float32)
    noisy = generate_synthetic_speckle(truth, looks=4.4, seed=42)

    enl_noisy = estimate_enl(noisy)
    var_noisy = float(np.var(noisy))

    filtered = apply_speckle_filter(noisy, method=method, window_size=5, enl=4.4)  # type: ignore[arg-type]
    enl_filt = estimate_enl(filtered)
    var_filt = float(np.var(filtered))

    assert var_filt < var_noisy
    assert enl_filt > enl_noisy * 1.3


def test_refined_lee_preserves_edges_better_than_boxcar() -> None:
    truth = np.full((80, 80), 0.02, dtype=np.float32)
    truth[:, 40:] = 0.25  # sharp vertical water/land step edge
    noisy = generate_synthetic_speckle(truth, looks=4.4, seed=7)

    box = apply_speckle_filter(noisy, method="boxcar", window_size=7)
    rlee = apply_speckle_filter(noisy, method="refined_lee", window_size=7, enl=4.4)

    epi_box = edge_preservation_index(box, truth)
    epi_rlee = edge_preservation_index(rlee, truth)
    assert epi_rlee > epi_box


def test_multitemporal_filter() -> None:
    truth = np.full((48, 48), 0.1, dtype=np.float32)
    stack = np.stack([generate_synthetic_speckle(truth, looks=4.4, seed=i) for i in range(4)])
    filtered = multitemporal_filter(stack, window_size=5)
    assert filtered.shape == stack.shape
    assert estimate_enl(filtered[0]) > estimate_enl(stack[0]) * 2.0

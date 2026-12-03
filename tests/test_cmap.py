import numpy as np
import pytest

import lib.cmap as cmap


def reference(rgb: np.ndarray, name: str) -> np.ndarray:
    """What the original float implementation computes: normalize the channel mean, look up, scale back."""
    lut = cmap._cmap_luts[name]
    gray = rgb.astype(np.float64).mean(axis=2) / 255.0
    lo, hi = gray.min(), gray.max()
    normalized = (gray - lo) / (hi - lo + 1e-8)
    xp = np.linspace(0.0, 1.0, len(lut))
    out = np.stack([np.interp(normalized, xp, lut[:, c]) for c in range(3)], axis=-1)
    return np.clip(out * (hi - lo) + lo, 0.0, 1.0) * 255.0


def test_color_maps_are_available():
    assert len(cmap.available_color_maps()) >= 10 and 'viridis' in cmap.available_color_maps()


@pytest.mark.parametrize('name', sorted(cmap.available_color_maps()))
def test_u8_matches_the_float_reference(name):
    rng = np.random.default_rng(0)
    images = [
        rng.integers(0, 256, (40, 50, 3), dtype=np.uint8),
        rng.integers(60, 200, (16, 16, 3), dtype=np.uint8),  # reduced range exercises the normalization
        np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2),
    ]
    for rgb in images:
        out = cmap.apply_color_map_u8(rgb, name)
        assert out.shape == rgb.shape and out.dtype == np.uint8
        assert np.abs(out.astype(np.float64) - reference(rgb, name)).max() <= 0.5 + 1e-6


def test_edge_cases():
    flat = np.full((4, 4, 3), 77, np.uint8)
    assert cmap.apply_color_map_u8(flat, 'viridis').shape == (4, 4, 3)  # no division by zero
    assert cmap.apply_color_map_u8(np.zeros((0, 5, 3), np.uint8), 'viridis').shape == (0, 5, 3)
    with pytest.raises(AssertionError):
        cmap.apply_color_map_u8(flat, 'no such map')
    with pytest.raises(AssertionError):
        cmap.apply_color_map_u8(flat.astype(np.float32), 'viridis')


def test_input_is_not_modified():
    rgb = np.random.default_rng(1).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    rgb.flags.writeable = False  # tiles in the cache are read-only
    before = rgb.copy()
    cmap.apply_color_map_u8(rgb, 'viridis')
    assert np.array_equal(rgb, before)

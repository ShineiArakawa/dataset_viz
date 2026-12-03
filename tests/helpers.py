"""Helpers shared by the tests."""

import io

import numpy as np
import PIL.Image


def encode_image(width: int, height: int, fmt: str = 'PNG', mode: str = 'RGB', seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    # Smooth content, so that JPEG round trips stay close and downscaling is well defined
    base = rng.integers(0, 255, (max(1, height // 8) + 1, max(1, width // 8) + 1, 3), dtype=np.uint8)
    image = PIL.Image.fromarray(base).resize((width, height), PIL.Image.Resampling.BILINEAR).convert(mode)
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return buffer.getvalue()

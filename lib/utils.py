import base64
import io

import numpy as np

# ------------------------------------------------------------------------------------------------------------
# Array encoding/decoding


def decode_ndarray(base64_str: str | None) -> np.ndarray | None:
    if base64_str is None:
        return None

    try:
        decoded = base64.b64decode(base64_str)

        buffer = io.BytesIO(decoded)
        array = np.load(buffer)
    except Exception as e:
        raise ValueError(f"Failed to decode ndarray: {e}")

    return array


def encode_ndarray(array: np.ndarray | None) -> str | None:
    if array is None:
        return None

    try:
        buffer = io.BytesIO()
        np.save(buffer, array)
        buffer.seek(0)
        encoded = base64.b64encode(buffer.read()).decode('utf-8')
    except Exception as e:
        raise ValueError(f"Failed to encode ndarray: {e}")

    return encoded

# ------------------------------------------------------------------------------------------------------------

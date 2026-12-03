"""Image helpers shared by the server and the viewer: header probing, downscaling, decoding."""

from __future__ import annotations

import io
import struct

import numpy as np
import PIL.Image

PROBE_BYTES = 2048  # enough for the header of virtually every PNG / GIF / BMP / WebP and most JPEGs
PROBE_BYTES_MAX = 64 << 10  # second attempt: JPEGs with a large EXIF / ICC block, TIFF

# The decoders that may ever run. Pillow picks the decoder by content, not by file name: without this list a
# member called `x.png` could be handed to any of its ~40 plugins (EPS, for one, starts Ghostscript).
FORMATS = ('PNG', 'JPEG', 'BMP', 'GIF', 'WEBP', 'TIFF')  # multi-picture JPEGs (MPO) come with the JPEG decoder


def open_image(data: bytes) -> PIL.Image.Image:
    """`PIL.Image.open` restricted to the supported formats."""
    return PIL.Image.open(io.BytesIO(data), formats=FORMATS)

_PNG_SIG = b'\x89PNG\r\n\x1a\n'
_JPEG_SOF = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def probe_image_size(data: bytes) -> tuple[int, int] | None:
    """`(width, height)` parsed from the first bytes of an image file, or None if they do not tell.

    Covers PNG, JPEG, GIF and BMP without decoding anything; other formats need `image_size`.
    """
    if data[:8] == _PNG_SIG:
        if len(data) >= 24 and data[12:16] == b'IHDR':
            return struct.unpack_from('>2I', data, 16)
        return None

    if data[:2] == b'\xff\xd8':
        pos, end = 2, len(data)
        while pos + 4 <= end:
            if data[pos] != 0xFF:
                return None
            marker = data[pos + 1]
            if marker == 0xFF:  # fill byte
                pos += 1
            elif marker == 0x01 or 0xD0 <= marker <= 0xD9:  # markers without a payload
                pos += 2
            elif marker in _JPEG_SOF:
                if pos + 9 > end:
                    return None
                h, w = struct.unpack_from('>2H', data, pos + 5)
                return w, h
            else:
                pos += 2 + struct.unpack_from('>H', data, pos + 2)[0]
        return None

    if data[:6] in (b'GIF87a', b'GIF89a') and len(data) >= 10:
        return struct.unpack_from('<2H', data, 6)

    if data[:2] == b'BM' and len(data) >= 26:
        if struct.unpack_from('<L', data, 14)[0] == 12:  # OS/2 header: 16-bit sizes
            return struct.unpack_from('<2H', data, 18)
        w, h = struct.unpack_from('<2i', data, 18)
        return abs(w), abs(h)

    if data[:4] == b'RIFF' and data[8:12] == b'WEBP' and len(data) >= 30:
        kind = data[12:16]
        if kind == b'VP8 ' and data[23:26] == b'\x9d\x01\x2a':  # lossy: 14-bit sizes after the start code
            w, h = struct.unpack_from('<2H', data, 26)
            return w & 0x3FFF, h & 0x3FFF
        if kind == b'VP8L' and data[20] == 0x2F:  # lossless: 14 bits each, minus one
            bits = struct.unpack_from('<L', data, 21)[0]
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if kind == b'VP8X':  # extended (alpha, animation, metadata): 24-bit canvas size, minus one
            return int.from_bytes(data[24:27], 'little') + 1, int.from_bytes(data[27:30], 'little') + 1

    return None


def header_size(data: bytes) -> tuple[int, int] | None:
    """`(width, height)` as far as the decoder can tell from `data`, which may be just the start of a file."""
    try:
        with open_image(data) as im:
            return im.size
    except Exception:
        return None


def image_size(data: bytes) -> tuple[int, int]:
    """`(width, height)` of a complete image file (any format PIL understands)."""
    size = probe_image_size(data)
    if size is None:
        with open_image(data) as im:
            size = im.size
    return size


def scaled_size(w: int, h: int, max_side: int) -> tuple[int, int]:
    """Size of a `w` x `h` image after fitting its longer side into `max_side` (never upscales)."""
    longest = max(w, h)
    if max_side <= 0 or longest <= max_side:
        return w, h
    return max(1, round(w * max_side / longest)), max(1, round(h * max_side / longest))


def _eight_bit(im: PIL.Image.Image) -> PIL.Image.Image:
    """16-bit, 32-bit and float images as 8-bit gray; everything else unchanged.

    Pillow's own conversion clips instead of scaling, which turns a 16-bit image into a white rectangle.
    16-bit data keeps its high byte. Float data is taken as 0 .. 1 if it is in that range, otherwise its own
    minimum and maximum become black and white.
    """
    if not (im.mode.startswith('I') or im.mode == 'F'):
        return im
    values = np.asarray(im)
    if im.mode == 'F':
        values = np.nan_to_num(values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = (float(values.min()), float(values.max())) if values.size else (0.0, 1.0)
        if lo < 0.0 or hi > 1.0:
            values = (values - lo) / max(hi - lo, 1e-12)
        out = np.rint(values * 255.0)
    else:
        out = np.clip(values, 0, 65535) >> 8
    return PIL.Image.fromarray(out.astype(np.uint8))


def _resize_mode(im: PIL.Image.Image) -> str:
    """'L' for images that are gray anyway (a third of the bytes to send), 'RGB' for everything else."""
    if im.mode == '1':
        return 'L'
    if im.mode == 'P' and 'transparency' not in im.info:
        palette = im.getpalette() or []
        if palette[0::3] == palette[1::3] == palette[2::3]:
            return 'L'
    return 'RGB'


def downscale(data: bytes, max_side: int) -> bytes:
    """Re-encode an image file so that its longer side is at most `max_side` pixels.

    The result has exactly the size `scaled_size` predicts. JPEG sources stay JPEG, everything else becomes
    a (losslessly compressed) PNG.
    """
    with open_image(data) as im:
        target = scaled_size(*im.size, max_side)
        is_jpeg = im.format == 'JPEG'
        if is_jpeg:
            im.draft('RGB', target)  # decode at a reduced DCT scale: several times faster for big photos
        im = _eight_bit(im)
        if im.mode not in ('L', 'RGB'):
            im = im.convert(_resize_mode(im))
        im = im.resize(target, PIL.Image.Resampling.BILINEAR, reducing_gap=2.0)

        out = io.BytesIO()
        if is_jpeg:
            # No chroma subsampling: at thumbnail size it visibly smears colours, and the files are small anyway
            im.save(out, 'JPEG', quality=90, subsampling=0)
        else:
            im.save(out, 'PNG', compress_level=1)
        return out.getvalue()


def decode_rgb(data: bytes) -> np.ndarray:
    """Decode an image file into a C-contiguous, read-only `uint8[h, w, 3]` array.

    PIL's own decompression-bomb limit applies, so one absurdly large file cannot exhaust memory.
    """
    with open_image(data) as im:
        im = _eight_bit(im)
        if im.mode != 'RGB':
            im = im.convert('RGB')
        return np.asarray(im)  # one copy, backed by an immutable bytes object

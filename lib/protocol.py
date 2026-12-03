"""Wire format of a page stream, shared by the server and the client.

A page is answered with one binary HTTP body:

    head   : MAGIC | u32 manifest length | manifest (JSON, UTF-8)
    frames : u32 index | u32 payload length | u8 status | payload      (repeated)
    end    : a frame with status `END`

`index` is the position inside the page. Image payloads are the *encoded* image files exactly as stored in the
dataset (or re-encoded thumbnails), so nothing is decoded on the server and the transfer stays as small as the
files themselves. Frames arrive in the order the client asked for, which allows progressive display.
"""

from __future__ import annotations

import json
import struct
import typing

PROTOCOL_VERSION = 2

MAGIC = b'DVZ2'

STATUS_IMAGE = 0  # payload is an encoded image file
STATUS_ERROR = 1  # payload is a UTF-8 error message for this image
STATUS_END = 255  # end of stream; `index` holds the number of frames sent before it

_HEAD = struct.Struct('<4sI')
_FRAME = struct.Struct('<IIB')

MAX_MANIFEST_BYTES = 64 << 20
MAX_FRAME_BYTES = 1 << 30


class ProtocolError(Exception):
    """The stream does not follow the page-stream format (wrong server version, truncated body, ...)."""


def encode_head(manifest: dict) -> bytes:
    body = json.dumps(manifest, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    return _HEAD.pack(MAGIC, len(body)) + body


def encode_frame_header(index: int, status: int, length: int) -> bytes:
    return _FRAME.pack(index, length, status)


class Frame(typing.NamedTuple):
    index: int
    status: int
    payload: bytes


class StreamDecoder:
    """Incremental parser of a page stream: feed it body chunks, get the manifest and complete frames."""

    def __init__(self):
        self._buf = bytearray()
        self._pos = 0
        self.manifest: dict | None = None
        self.finished = False

    def feed(self, chunk: bytes) -> list[Frame]:
        """Add a chunk of the body and return the frames it completed (`END` is not returned)."""
        buf = self._buf
        buf += chunk
        frames: list[Frame] = []

        if self.manifest is None:
            if len(buf) < _HEAD.size:
                return frames
            magic, length = _HEAD.unpack_from(buf)
            if magic != MAGIC:
                raise ProtocolError('unexpected response (is the server running a different version?)')
            if length > MAX_MANIFEST_BYTES:
                raise ProtocolError('manifest too large')
            if len(buf) < _HEAD.size + length:
                return frames
            self.manifest = json.loads(bytes(buf[_HEAD.size:_HEAD.size + length]))
            self._pos = _HEAD.size + length

        pos = self._pos
        with memoryview(buf) as view:  # payloads are copied out once, straight from the buffer
            while not self.finished and len(buf) - pos >= _FRAME.size:
                index, length, status = _FRAME.unpack_from(buf, pos)
                if status == STATUS_END:
                    self.finished = True
                    pos += _FRAME.size
                    break
                if length > MAX_FRAME_BYTES:
                    raise ProtocolError('frame too large')
                end = pos + _FRAME.size + length
                if len(buf) < end:
                    break
                frames.append(Frame(index, status, bytes(view[pos + _FRAME.size:end])))
                pos = end

        # Drop what has been consumed (one memmove per chunk instead of one per frame)
        del buf[:pos]
        self._pos = 0
        return frames

    def close(self) -> None:
        """Call at the end of the body; raises if the stream stopped early."""
        if not self.finished:
            raise ProtocolError('stream ended unexpectedly')

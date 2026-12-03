import random

import pytest

import lib.protocol as protocol

MANIFEST = {'uid': 'a.b', 'total': 3, 'start': 0, 'ids': [5, 6, 7], 'names': ['x.png', '日本語.png', 'z.png'], 'sizes': [[1, 2], [3, 4], [0, 0]]}
FRAMES = [
    protocol.Frame(2, protocol.STATUS_IMAGE, b'\x89PNG' + bytes(range(256)) * 40),
    protocol.Frame(0, protocol.STATUS_ERROR, 'cannot read: ünï'.encode()),
    protocol.Frame(1, protocol.STATUS_IMAGE, b''),
]


def encode(manifest=MANIFEST, frames=FRAMES, end=True) -> bytes:
    out = [protocol.encode_head(manifest)]
    for f in frames:
        out += [protocol.encode_frame_header(f.index, f.status, len(f.payload)), f.payload]
    if end:
        out.append(protocol.encode_frame_header(len(frames), protocol.STATUS_END, 0))
    return b''.join(out)


def decode(chunks):
    decoder = protocol.StreamDecoder()
    frames = []
    for chunk in chunks:
        frames += decoder.feed(chunk)
    return decoder, frames


@pytest.mark.parametrize('seed', range(8))
def test_roundtrip_with_any_chunking(seed):
    data = encode()
    rng = random.Random(seed)
    if seed == 0:
        chunks = [data]
    elif seed == 1:
        chunks = [data[i:i + 1] for i in range(len(data))]  # one byte at a time
    else:
        cuts = sorted(rng.sample(range(1, len(data)), rng.randint(1, 60)))
        chunks = [data[a:b] for a, b in zip([0, *cuts], [*cuts, len(data)])]
    decoder, frames = decode(chunks)
    assert decoder.manifest == MANIFEST
    assert frames == FRAMES
    assert decoder.finished
    decoder.close()


def test_manifest_is_available_before_the_frames():
    data = encode()
    head = len(protocol.encode_head(MANIFEST))
    decoder = protocol.StreamDecoder()
    assert decoder.feed(data[:head - 1]) == [] and decoder.manifest is None
    assert decoder.feed(data[head - 1:head]) == [] and decoder.manifest == MANIFEST


def test_empty_page():
    decoder, frames = decode([encode({'ids': []}, [])])
    assert frames == [] and decoder.finished and decoder.manifest == {'ids': []}


def test_truncated_stream_is_detected():
    data = encode()
    for cut in (0, 3, 20, len(data) // 2, len(data) - 1):
        decoder, _ = decode([data[:cut]])
        assert not decoder.finished
        with pytest.raises(protocol.ProtocolError):
            decoder.close()
    decoder, frames = decode([encode(end=False)])
    assert frames == FRAMES
    with pytest.raises(protocol.ProtocolError):
        decoder.close()


def test_foreign_response_is_rejected():
    with pytest.raises(protocol.ProtocolError):
        decode([b'{"detail": "Not Found"}'])
    with pytest.raises(protocol.ProtocolError):
        decode([b'<html>proxy error</html>'])


def test_absurd_lengths_are_rejected_before_buffering(monkeypatch):
    monkeypatch.setattr(protocol, 'MAX_FRAME_BYTES', 1000)
    data = protocol.encode_head({}) + protocol.encode_frame_header(0, protocol.STATUS_IMAGE, 1001)
    with pytest.raises(protocol.ProtocolError):
        decode([data])
    monkeypatch.setattr(protocol, 'MAX_MANIFEST_BYTES', 10)
    with pytest.raises(protocol.ProtocolError):
        decode([encode()])


def test_decoder_does_not_hold_on_to_consumed_data():
    decoder = protocol.StreamDecoder()
    decoder.feed(protocol.encode_head({}))
    payload = bytes(100_000)
    for i in range(50):
        frames = decoder.feed(protocol.encode_frame_header(i, protocol.STATUS_IMAGE, len(payload)) + payload)
        assert len(frames) == 1
        assert len(decoder._buf) == 0

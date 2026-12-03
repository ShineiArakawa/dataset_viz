"""Shared fixtures: small synthetic zip datasets covering the layouts and formats the tool has to handle."""

import json
import socket
import threading
import time
import zipfile

import pytest
import uvicorn

from helpers import encode_image


@pytest.fixture(scope='session')
def mixed_zip(tmp_path_factory) -> str:
    """Classes of different sizes, formats and image dimensions; unsorted names; junk; one broken image.

    Layout:
        cats/img1.png, img2.png, img10.png  (written out of natural order, 40x30)
        dogs/a.jpg (64x48), dogs/b.JPEG (48x64, upper-case extension), dogs/c.webp (20x20)
        nested/deep/x.png (16x16)           -> class 'nested/deep'
        broken/bad.png (not an image), broken/ok.png (8x8)
        root.png (12x10)                    -> class ''
        dataset.json, notes.txt, __MACOSX/cats/._img1.png  (ignored)
    """
    path = tmp_path_factory.mktemp('data') / 'mixed.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('cats/img10.png', encode_image(40, 30, seed=10))
        z.writestr('dogs/a.jpg', encode_image(64, 48, 'JPEG', seed=1), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr('cats/img2.png', encode_image(40, 30, seed=2))
        z.writestr('cats/', b'')
        z.writestr('cats/img1.png', encode_image(40, 30, mode='P', seed=3), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr('dogs/b.JPEG', encode_image(48, 64, 'JPEG', mode='L', seed=4))
        z.writestr('dogs/c.webp', encode_image(20, 20, 'WEBP', seed=5))
        z.writestr('nested/deep/x.png', encode_image(16, 16, seed=6))
        z.writestr('broken/bad.png', b'this is not a png file')
        z.writestr('broken/ok.png', encode_image(8, 8, seed=7))
        z.writestr('root.png', encode_image(12, 10, seed=8))
        z.writestr('notes.txt', b'hello')
        z.writestr('__MACOSX/cats/._img1.png', b'\x00\x05\x16\x07')
        z.writestr('dataset.json', json.dumps({'num_classes': 5, 'labels': [[f'x/{i}.png', i] for i in range(500)], 'render': {'seed': 0}}))
    return str(path)


@pytest.fixture(scope='session')
def big_zip(tmp_path_factory) -> str:
    """One class with images far too large for a 3x3 grid on a small canvas (forces downscaling)."""
    path = tmp_path_factory.mktemp('data') / 'big.zip'
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(5):
            z.writestr(f'photos/p{i}.jpg', encode_image(1200, 800 + 40 * i, 'JPEG', seed=i))
        z.writestr('photos/small.png', encode_image(100, 50, seed=9))
    return str(path)


@pytest.fixture(scope='session')
def live_server() -> str:
    """The real server on a free local port (in a thread of this process); yields `host:port`."""
    import server

    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    instance = uvicorn.Server(uvicorn.Config(server.app, host='127.0.0.1', port=port, log_level='warning'))
    thread = threading.Thread(target=instance.run, name='test-server', daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not instance.started:
        assert thread.is_alive() and time.monotonic() < deadline, 'the test server did not start'
        time.sleep(0.01)
    yield f'127.0.0.1:{port}'
    instance.should_exit = True
    thread.join(10)

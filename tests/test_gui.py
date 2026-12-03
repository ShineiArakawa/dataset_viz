"""Opens the real viewer window and checks what it draws. Opt-in, because it needs a display:

    DATASET_VIZ_GUI_TEST=1 uv run pytest tests/test_gui.py
"""

import io
import os
import pathlib
import signal
import subprocess
import sys
import time
import zipfile

import numpy as np
import PIL.Image
import pytest

from helpers import encode_image

pytestmark = pytest.mark.skipif(os.environ.get('DATASET_VIZ_GUI_TEST') != '1', reason='opens a window; set DATASET_VIZ_GUI_TEST=1 to run')

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_viewer_draws_the_pages(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    with zipfile.ZipFile(data / 'a.zip', 'w') as z:
        for c in range(12):
            for i in range(40):
                z.writestr(f'c{c}/{i:03d}.png', encode_image(96, 80, seed=c * 100 + i))
    with zipfile.ZipFile(data / 'b.zip', 'w') as z:
        for c in 'xyz':
            for i in range(10):
                z.writestr(f'{c}/{i}.jpg', encode_image(48, 40, 'JPEG', seed=ord(c) + i))
    with zipfile.ZipFile(data / 'big.zip', 'w') as z:  # tiles of 13 MB each
        y, x = np.mgrid[0:1800, 0:2400]
        for i in range(2):
            out = io.BytesIO()
            PIL.Image.fromarray(np.stack([x % 256, y % 256, (x + y + 100 * i) % 256], axis=2).astype(np.uint8)).save(out, 'PNG', compress_level=1)
            z.writestr(f'large/{i}.png', out.getvalue())

    driver = pathlib.Path(__file__).with_name('gui_driver.py')
    result = subprocess.run([sys.executable, str(driver), str(data), str(tmp_path / 'out')], capture_output=True, text=True, timeout=600)
    report = result.stdout[-3000:] + result.stderr[-3000:]
    assert result.returncode == 0 and 'RESULT: OK' in result.stdout, report


def test_terminating_the_viewer_stops_its_server(tmp_path):
    """`kill` (or a closed terminal) ends the viewer like closing the window does: the local server goes too."""
    with zipfile.ZipFile(tmp_path / 'a.zip', 'w') as z:
        for i in range(4):
            z.writestr(f'c/{i}.png', encode_image(32, 32, seed=i))
    viewer = subprocess.Popen([sys.executable, str(ROOT / 'viz.py'), str(tmp_path)], cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 60
        children: list[int] = []
        while not children:  # the server process appears first, the window a moment later
            assert viewer.poll() is None and time.monotonic() < deadline, 'the viewer did not start'
            time.sleep(0.2)
            children = [int(pid) for pid in subprocess.run(['pgrep', '-P', str(viewer.pid)], capture_output=True, text=True).stdout.split()]
        time.sleep(5.0)  # let the window open and the first page load
        assert viewer.poll() is None, viewer.stdout.read()

        viewer.send_signal(signal.SIGTERM)
        assert viewer.wait(timeout=20) == 128 + signal.SIGTERM
        for pid in children:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        if viewer.poll() is None:
            viewer.kill()

"""The server process the viewer starts for itself (standalone mode)."""

import os
import pathlib
import signal
import subprocess
import sys
import time

import lib.client as client
import lib.local_server as local_server
import lib.protocol as protocol
import server

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_launch_and_stop():
    assert local_server.ENV_PARENT_PID == server.ENV_PARENT_PID
    proc, host = local_server.launch()
    try:
        probe = client.DatasetClient(host)
        assert probe.health()['protocol'] == protocol.PROTOCOL_VERSION
        probe.close()
    finally:
        local_server.stop(proc)
    assert proc.poll() is not None
    local_server.stop(proc)  # stopping twice is harmless


def test_server_does_not_outlive_a_killed_viewer():
    """SIGKILL, a crash or a closed terminal give the viewer no chance to stop its server."""
    script = 'import lib.local_server as ls, time\nproc, host = ls.launch()\nprint(proc.pid, host, flush=True)\ntime.sleep(120)\n'
    viewer = subprocess.Popen([sys.executable, '-c', script], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    server_pid = None
    try:
        server_pid, host = viewer.stdout.readline().split()
        probe = client.DatasetClient(host)
        probe.health()

        viewer.kill()
        viewer.wait()
        deadline = time.monotonic() + 15
        while True:
            try:
                probe.health(timeout=1.0)
            except client.ServerError:
                break  # gone
            assert time.monotonic() < deadline, 'the server is still running'
            time.sleep(0.2)
        probe.close()
    finally:
        viewer.kill()
        if server_pid is not None:
            try:
                os.kill(int(server_pid), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_a_server_started_by_hand_ignores_the_variable(monkeypatch):
    """The watch only starts for the process whose parent really is the named one (workers of a
    multi-process server inherit the variable, but their parent is the supervisor)."""
    import threading

    monkeypatch.setenv(server.ENV_PARENT_PID, '1' if os.getppid() != 1 else '2')
    before = {t.name for t in threading.enumerate()}
    server._exit_with_parent()
    assert 'parent-watch' not in {t.name for t in threading.enumerate()} - before


def test_shutdown_stops_a_server_with_several_workers(tmp_path):
    """A worker that only stopped itself would be restarted by the supervisor, and the server would live on."""
    import socket

    import httpx

    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, str(ROOT / 'server.py'), '--host', '127.0.0.1', '--port', str(port), '--workers', '2'], cwd=tmp_path,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        probe = client.DatasetClient(f'127.0.0.1:{port}')
        deadline = time.monotonic() + 30
        while True:
            try:
                probe.health(timeout=1.0)
                break
            except client.ServerError:
                assert proc.poll() is None and time.monotonic() < deadline, 'the server did not start'
                time.sleep(0.1)
        probe.close()

        assert httpx.post(f'http://127.0.0.1:{port}/shutdown', trust_env=False).status_code == 200
        proc.wait(timeout=20)  # the supervisor ends, and with it every worker
        with socket.socket() as s:
            assert s.connect_ex(('127.0.0.1', port)) != 0  # nothing listens any more
    finally:
        if proc.poll() is None:
            proc.kill()

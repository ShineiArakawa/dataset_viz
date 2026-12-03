"""The dataset server as a child process of the viewer (standalone mode)."""

from __future__ import annotations

import atexit
import os
import pathlib
import socket
import subprocess
import sys
import time

import lib.client as client

ENV_PARENT_PID = 'DATASET_VIZ_PARENT_PID'  # read by server.py: the server stops when this process is gone


def launch(timeout: float = 30.0) -> tuple[subprocess.Popen, str]:
    """Start a dataset server on a free local port and wait until it answers; returns it and its `host:port`.

    The server is stopped when this process exits normally (`atexit`), and stops by itself if this process
    dies without getting the chance (killed, crashed, terminal closed).
    """
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]

    server_cmd = [
        sys.executable,
        '-m',
        'uvicorn',
        'server:app',
        '--app-dir',
        str(pathlib.Path(__file__).resolve().parent.parent),
        '--host',
        '127.0.0.1',  # only this machine needs to reach it
        '--port',
        str(port),
        '--log-level',
        'warning',
    ]

    # The server inherits stdout / stderr, so its messages show up in this terminal and no pipe can fill up
    proc = subprocess.Popen(server_cmd, stdin=subprocess.DEVNULL, env={**os.environ, ENV_PARENT_PID: str(os.getpid())})
    atexit.register(stop, proc)

    host = f'127.0.0.1:{port}'
    probe = client.DatasetClient(host)
    start = time.monotonic()
    try:
        while True:
            try:
                probe.health(timeout=1.0)
                return proc, host
            except client.ServerError:
                if proc.poll() is not None:
                    raise RuntimeError(f'The local server exited with code {proc.returncode}')
                if time.monotonic() - start >= timeout:
                    raise TimeoutError(f'Server at {host} not ready after {timeout} seconds')
                time.sleep(0.1)
    except BaseException:
        stop(proc)
        raise
    finally:
        probe.close()


def stop(proc: subprocess.Popen) -> None:
    """Stop a server started by `launch` (does nothing if it already ended)."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

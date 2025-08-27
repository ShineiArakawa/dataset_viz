"""Http client for interacting with the API server.
"""

import concurrent.futures as futures
import queue
import threading
import time

import httpx
import numpy as np
import torch

import lib.schema as schema
import lib.utils as utils

TIMEOUT = 60.0

# ------------------------------------------------------------------------------------------------------------
# Worker


class ClientWorker:
    def __init__(self, host: str, verbose: bool = False):
        host, port = host.split(':')
        self.host = host
        self.port = int(port)
        self.base_url = f"http://{host}:{port}"
        self.client = httpx.Client(trust_env=False)  # You need to exclude local variables in order to work properly under the proxy environment
        self._pid: str | int = 'unchecked'  # ['unchecked', 'offline', 'error', <pid>], lazily initialized
        self.verbose = verbose

    @property
    def pid(self):
        if not isinstance(self._pid, int):
            self._pid = self.get_pid(timeout=TIMEOUT)
        return self._pid

    def __repr__(self):
        return f'ClientWorker({self.host}:{self.port}, pid={self.pid})'

    def alive(self):
        return isinstance(self.pid, int)

    def abort(self):
        """Abort rendering halfway through"""
        response = self.client.post(f"{self.base_url}/abort", timeout=TIMEOUT)
        if response.status_code != 200:
            raise RuntimeError(f"Failed to abort: {response.content}")

    def shutdown(self):
        try:
            response = self.client.post(f"{self.base_url}/shutdown", timeout=TIMEOUT)
            if response.status_code != 200:
                raise RuntimeError(f"Failed to shutdown: {response.content}")
            print(response.content)
        except ConnectionAbortedError:
            print(f'Server with pid={self.pid} shutdown')
        except ConnectionError:
            print(f'Server with pid={self.pid} shutdown')
        except Exception as e:
            print(f'Error while shutting down: {e}')

    def get_pid(self, timeout):
        """Get the PID of the server, used to check if server is online."""

        try:
            response = self.client.get(f"{self.base_url}/get_pid", timeout=timeout)
        except httpx._exceptions.TimeoutException:
            return 'offline'

        if response.status_code != 200:
            return 'error'

        return response.json()['pid']

    def get_available_dsets(self, dir_paths: str) -> tuple[list[str], list[str]]:
        request_body = schema.AvailableDatasetsRequest(dir_paths=dir_paths)

        try:
            response = self.client.post(f"{self.base_url}/avail_dsets", json=request_body.model_dump(), timeout=TIMEOUT)
        except httpx.ConnectError as e:
            self.pid = 'offline' if 'Connection aborted.' in str(e) else 'error'
            return None

        if response.status_code != 200:
            raise RuntimeError(f"Failed to get available datasets: {response.content}")

        response_json = response.json()

        return response_json['dset_files'], response_json['rel_dset_files']

    def get_file_tree(self, dset_file: str, ext_filter: list[str]) -> dict[str, list[str]]:
        request_body = schema.FileTreeRequest(dset_file=dset_file, exts=ext_filter)

        try:
            response = self.client.post(f"{self.base_url}/file_tree", json=request_body.model_dump(), timeout=TIMEOUT)
        except httpx.ConnectError as e:
            self.pid = 'offline' if 'Connection aborted.' in str(e) else 'error'
            return None

        if response.status_code != 200:
            raise RuntimeError(f"Failed to get file tree: {response.content}")

        response_json = response.json()
        return response_json['rel_path']

    def render(self, dset_file: str, rel_path: str) -> torch.Tensor:
        request_body = schema.RenderRequest(dset_file=dset_file, rel_path=rel_path)

        try:
            response = self.client.post(f"{self.base_url}/render", json=request_body.model_dump(), timeout=TIMEOUT)
        except httpx.ConnectError as e:
            self.pid = 'offline' if 'Connection aborted.' in str(e) else 'error'
            return None

        if response.status_code == 204:
            return None  # Rendering aborted

        if response.status_code != 200:
            raise RuntimeError(f"Failed to render: {response.content}")

        img_base64 = response.json()['img']
        img = utils.decode_ndarray(img_base64)
        img = img.astype(np.float32).transpose(2, 0, 1)
        img = img / 255.0

        if self.verbose:
            print()

        return torch.from_numpy(img)

    def get_max_img_size(self, dset_file: str, rel_path: list[str]) -> tuple[int, int]:
        request_body = schema.GetMaxImageSizeRequest(dset_file=dset_file, rel_path=rel_path)

        try:
            response = self.client.post(f"{self.base_url}/max_img_size", json=request_body.model_dump(), timeout=TIMEOUT)
        except httpx.ConnectError as e:
            self.pid = 'offline' if 'Connection aborted.' in str(e) else 'error'
            return None

        if response.status_code == 204:
            return None

        if response.status_code != 200:
            raise RuntimeError(f"Failed to render: {response.content}")

        return response.json()['max_size']


# ------------------------------------------------------------------------------------------------------------
# Worker pool for managing client workers

class ClientWorkerPool:
    def __init__(self, hosts: list[str]):
        self.workers = [ClientWorker(h) for h in hosts]
        self.task_queue = queue.PriorityQueue()  # priority queue using running task index, so that re-added tasks execute immediately
        self._running_task_idx = 0
        self._task_idx_lock = threading.Lock()
        self.threads = [threading.Thread(target=self.worker_func, args=(w,), daemon=True) for w in self.workers]
        for t in self.threads:
            t.start()

    def num_active(self):
        return sum([isinstance(w.pid, int) for w in self.workers])  # not 'unchecked', 'offline', 'error'

    def submit(self, func: callable, *args, **kwargs) -> futures.Future:
        """
        Add callable, along with args and kwargs, to worker pool.
        Callable will be called with allocated worker as the first parameter.
        Callable might be re-added if worker goes offline, should have no side effects.
        """
        with self._task_idx_lock:
            task_idx = self._running_task_idx
            self._running_task_idx += 1
        f = futures.Future()
        self.task_queue.put((task_idx, f, func, args, kwargs))
        return f

    def _clear_queue(self, q: queue.Queue):
        try:
            while True:
                _ = q.get(block=False)
                q.task_done()
        except queue.Empty:
            pass

    def abort_running(self):
        """Abort running tasks (early out on remote)"""
        # for w in self.workers:
        #     if w.alive():
        #         w.abort()

    def clear_tasks(self, block=True):
        """Abort running and clear pending tasks."""
        self.abort_running()  # start early-out process for in-flight tasks
        self._clear_queue(self.task_queue)  # pop pending (not in flight)
        if block:
            self.task_queue.join()  # wait for early-out tasks to finish

    def worker_func(self, worker: ClientWorker):
        # Wait for pid check to finish
        while worker.pid == 'unchecked':
            time.sleep(0.1)

        tid = threading.current_thread().ident
        while worker.alive():
            task_idx, future, func, args, kwargs = self.task_queue.get()  # blocks indefinitely

            # Don't re-start already running future
            if future.running():
                print('Detected running future (previous server went offline?)')
            else:
                if not future.set_running_or_notify_cancel():
                    self.task_queue.task_done()
                    continue

            try:
                ret = func(worker, *args, **kwargs)
                if not worker.alive():
                    print(f'[{tid}] Worker offline, shutting down')
                    print(f'Putting task with {args} back')
                    self.task_queue.put((task_idx, future, func, args, kwargs))  # original priority (should get executed immediately)
                    assert self.num_active() > 0, 'All workers offline'
                else:
                    future.set_result(ret)
            except BaseException as exc:
                print(exc)
                future.set_exception(exc)

            self.task_queue.task_done()

# ------------------------------------------------------------------------------------------------------------

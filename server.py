"""Dataset server: lists zip datasets and streams their images to the viewer.

The server never decodes images (unless a thumbnail is requested): the encoded files are read straight from
the archive and streamed in one response per page. One process serves many concurrent viewers from a thread
pool, and all of them share a single compact index per dataset.

Environment variables
---------------------
DATASET_VIZ_ROOTS : directories (separated by `:`) the server may serve from; unset = anywhere
DATASET_VIZ_INDEX_CACHE_MB : memory budget for the indexes of open datasets (default 2048)
DATASET_VIZ_MAX_DATASETS : maximum number of datasets kept open (default 16)
DATASET_VIZ_WORKERS : default of `--workers` when started with `python server.py` (default 1)
DATASET_VIZ_PARENT_PID : stop when this process (the viewer that started the server) is gone
"""

import argparse
import collections
import concurrent.futures as futures
import contextlib
import multiprocessing
import os
import signal
import threading
import time
import typing

import fastapi
import fastapi.responses
import natsort
import numpy as np

import lib.dataset as dataset
import lib.imaging as imaging
import lib.protocol as protocol
import lib.schema as schema
import lib.zipindex as zipindex

# --------------------------------------------------------------------------------------------------------------------------------
# Configuration

ENV_ROOTS = 'DATASET_VIZ_ROOTS'
ENV_INDEX_CACHE_MB = 'DATASET_VIZ_INDEX_CACHE_MB'
ENV_MAX_DATASETS = 'DATASET_VIZ_MAX_DATASETS'
ENV_WORKERS = 'DATASET_VIZ_WORKERS'
ENV_PARENT_PID = 'DATASET_VIZ_PARENT_PID'

DEFAULT_PORT = 54482

FLUSH_BYTES = 64 * 1024  # frames are batched into chunks of about this size before they are written
IO_WORKERS = min(8, os.cpu_count() or 4)
READ_AHEAD = 2 * IO_WORKERS  # images read ahead of the one being sent ...
READ_AHEAD_BYTES = 64 << 20  # ... as long as they are small: no further one is started once this much is waiting
THUMBNAIL_PIXELS = 64_000_000  # pixels being decoded for thumbnails at any time, over all requests (~0.25 GB)

_roots: list[str] = [os.path.realpath(p) for p in os.environ.get(ENV_ROOTS, '').split(os.pathsep) if p]

dset_cache = dataset.DatasetCache(
    max_items=int(os.environ.get(ENV_MAX_DATASETS, 16)),
    max_bytes=int(os.environ.get(ENV_INDEX_CACHE_MB, 2048)) << 20,
)

# Reads and thumbnail generation for all requests share this pool; zlib, PIL and pread release the GIL
io_pool = futures.ThreadPoolExecutor(max_workers=IO_WORKERS, thread_name_prefix='dataset-io')


class Budget:
    """Weighted semaphore: the holders together never exceed `limit`, except that one holder alone always may."""

    def __init__(self, limit: int):
        self.limit = limit
        self._used = 0
        self._cond = threading.Condition()

    @contextlib.contextmanager
    def hold(self, amount: int):
        with self._cond:
            while self._used > 0 and self._used + amount > self.limit:
                self._cond.wait()
            self._used += amount
        try:
            yield
        finally:
            with self._cond:
                self._used -= amount
                self._cond.notify_all()


# Decoding is what costs memory when thumbnails are made: a 100-megapixel image needs 0.3 GB, on every worker
thumbnail_budget = Budget(THUMBNAIL_PIXELS)


# --------------------------------------------------------------------------------------------------------------------------------
# Helpers


def _is_allowed(path: str) -> bool:
    """Whether `path` (with symlinks resolved) lies inside the served directories, if the server is restricted."""
    if not _roots:
        return True
    real = os.path.realpath(path)
    return any(real == root or real.startswith(root.rstrip(os.sep) + os.sep) for root in _roots)


def _check_allowed(path: str) -> str:
    """Absolute version of `path`; raises 403 if the server is restricted to roots that do not contain it."""
    try:
        path.encode('utf-8')  # lone surrogates cannot name a file (and could not even be reported back)
        valid = '\0' not in path
    except UnicodeEncodeError:
        valid = False
    if not valid:
        raise fastapi.HTTPException(status_code=400, detail='Invalid path')
    path = os.path.abspath(path)
    if not _is_allowed(path):
        raise fastapi.HTTPException(status_code=403, detail=f'Path is outside of the served directories: {path}')
    return path


def _get_dataset(dset_file: str) -> dataset.ZipImageDataset:
    path = _check_allowed(dset_file)
    if not path.lower().endswith('.zip'):
        raise fastapi.HTTPException(status_code=400, detail=f'Not a zip file: {path}')
    # With a root restriction, the file that was checked is the file that is opened (not a link to swap later)
    target = os.path.realpath(path) if _roots else path
    if not os.path.isfile(target):
        dset_cache.discard(target)
        raise fastapi.HTTPException(status_code=404, detail=f'Dataset not found: {path}')
    try:
        return dset_cache.get(target)
    except (zipindex.ZipIndexError, OSError) as e:
        raise fastapi.HTTPException(status_code=500, detail=f'Failed to open {path}: {e}')


def _find_zips(root: str) -> list[tuple[str, int]]:
    """All `*.zip` files below `root` as `(path, size)`. Follows symlinks, skips hidden entries."""
    found: list[tuple[str, int]] = []
    try:
        st = os.stat(root)
    except OSError:
        return found
    seen: set[tuple[int, int]] = {(st.st_dev, st.st_ino)}  # directories already visited (symlinks can form loops)
    stack = [root]
    while stack:
        try:
            entries = os.scandir(stack.pop())
        except OSError:
            continue
        with entries:
            for entry in entries:
                if entry.name.startswith('.'):
                    continue
                try:
                    if entry.is_dir():
                        st = entry.stat()
                        if (st.st_dev, st.st_ino) not in seen and _is_allowed(entry.path):  # links may lead out of the roots
                            seen.add((st.st_dev, st.st_ino))
                            stack.append(entry.path)
                    elif entry.name.lower().endswith('.zip') and entry.is_file():
                        found.append((entry.path, entry.stat().st_size))
                except OSError:
                    continue
    return found


def _load_image(dset: dataset.ZipImageDataset, img: int, max_side: int, pixels: int) -> tuple[int, bytes]:
    """Read one image and, if `pixels` (its size) is given, downscale it; failures become an error frame
    instead of failing the page."""
    try:
        data = dset.read(img)
        if pixels:
            with thumbnail_budget.hold(pixels):
                data = imaging.downscale(data, max_side)
        return protocol.STATUS_IMAGE, data
    except Exception as e:
        return protocol.STATUS_ERROR, f'{type(e).__name__}: {e}'.encode('utf-8', errors='replace')


def _page_stream(dset: dataset.ZipImageDataset, request: schema.PageRequest, items: np.ndarray, total: int) -> typing.Iterator[bytes]:
    dset.advise_willneed(items)
    sizes = dset.sizes(items, io_pool).tolist()
    sent_sizes = [list(imaging.scaled_size(w, h, request.max_side)) for w, h in sizes]
    pixels = [w * h if sent != [w, h] else 0 for sent, (w, h) in zip(sent_sizes, sizes)]  # 0: sent as stored
    file_bytes = dset.file_sizes(items).tolist()

    if request.view == 'overview':
        names = [f'{c}/{f}' if c else f for c, f in zip(dset.class_names[request.start:request.start + len(items)], dset.file_names(items))]
    else:
        names = dset.file_names(items)

    want = range(len(items)) if request.want is None else [k for k in request.want if 0 <= k < len(items)]

    yield protocol.encode_head({
        'uid': dset.uid,
        'total': total,
        'start': request.start,
        'ids': items.tolist(),
        'names': names,
        'sizes': sent_sizes,  # as sent
        'orig_sizes': sizes,  # as stored in the archive
    })

    # Images are loaded by the pool a few ahead of the one being sent and are emitted in the requested order.
    # The window is limited by count and by bytes, so a slow client never makes the server hold much.
    pending: collections.deque[tuple[int, futures.Future, int]] = collections.deque()
    pending_bytes = 0
    batch: list[bytes] = []
    batch_bytes = 0
    todo = iter(want)
    n_sent = 0
    try:
        while True:
            while len(pending) < READ_AHEAD and (not pending or pending_bytes < READ_AHEAD_BYTES):
                k = next(todo, None)
                if k is None:
                    break
                pending.append((k, io_pool.submit(_load_image, dset, int(items[k]), request.max_side, pixels[k]), file_bytes[k]))
                pending_bytes += file_bytes[k]
            if not pending:
                break

            k, fut, weight = pending.popleft()
            pending_bytes -= weight
            status, data = fut.result()
            batch.append(protocol.encode_frame_header(k, status, len(data)))
            batch.append(data)
            batch_bytes += len(data)
            n_sent += 1
            if batch_bytes >= FLUSH_BYTES:
                yield b''.join(batch)
                batch, batch_bytes = [], 0

        batch.append(protocol.encode_frame_header(n_sent, protocol.STATUS_END, 0))
        yield b''.join(batch)
    finally:
        for _, fut, _ in pending:  # the client went away: do not load what nobody will receive
            fut.cancel()


# --------------------------------------------------------------------------------------------------------------------------------
# Application
#
# Endpoints are plain functions (not coroutines) on purpose: they do blocking file IO, so FastAPI runs them in
# its thread pool and the event loop stays free to serve other connections.


app = fastapi.FastAPI(title='Dataset visualizer server')


@app.get('/health', response_model=schema.HealthResponse)
def health():
    """Liveness and version check"""
    return schema.HealthResponse(status='ok', protocol=protocol.PROTOCOL_VERSION, pid=os.getpid())


@app.get('/get_pid', response_class=fastapi.responses.JSONResponse)
def get_pid():
    """Get PID of the server process, can be used to check if the server is running"""
    return fastapi.responses.JSONResponse(content=dict(pid=os.getpid()))


@app.post('/avail_dsets', response_model=schema.AvailableDatasetsResponse)
def get_available_dsets(request: schema.AvailableDatasetsRequest):
    files: list[str] = []
    rel_files: list[str] = []
    sizes: list[int] = []
    for dir_path in request.dir_paths:
        dir_path = _check_allowed(dir_path)
        if not os.path.isdir(dir_path):
            raise fastapi.HTTPException(status_code=404, detail=f'Directory not found: {dir_path}')

        found = [(path, size) for path, size in _find_zips(dir_path) if _is_allowed(path)]  # only what can be opened
        rel = [os.path.relpath(path, dir_path) for path, _ in found]
        for i in natsort.index_natsorted(rel):
            files.append(found[i][0])
            rel_files.append(rel[i])
            sizes.append(found[i][1])

    return schema.AvailableDatasetsResponse(dset_files=files, rel_dset_files=rel_files, sizes=sizes)


@app.post('/open', response_model=schema.OpenResponse)
def open_dataset(request: schema.OpenRequest):
    """Index a dataset (cached afterwards) and describe it: classes, image counts, metadata"""
    dset = _get_dataset(request.dset_file)
    return schema.OpenResponse(
        uid=dset.uid,
        file_size=dset.index.file_size,
        n_images=dset.n_images,
        class_names=dset.class_names,
        class_counts=dset.class_counts.tolist(),
        meta=dset.meta(),
    )


@app.post('/page')
def get_page(request: schema.PageRequest):
    """Stream one page of images (see `lib/protocol.py` for the format)"""
    dset = _get_dataset(request.dset_file)
    if request.uid is not None and request.uid != dset.uid:
        raise fastapi.HTTPException(status_code=409, detail='The dataset has changed on disk; open it again')

    try:
        if request.view == 'overview':
            total = len(dset.class_names)
            items = dset.overview_images(request.start, request.count, request.instance)
        else:
            images = dset.class_images(request.class_idx)
            total = len(images)
            items = images[request.start:request.start + request.count]
    except dataset.DatasetError as e:
        raise fastapi.HTTPException(status_code=400, detail=str(e))

    return fastapi.responses.StreamingResponse(_page_stream(dset, request, items, total), media_type='application/octet-stream')


@app.get('/stats', response_class=fastapi.responses.JSONResponse)
def stats():
    """Memory held by the open datasets"""
    return fastapi.responses.JSONResponse(content=dict(pid=os.getpid(), **dset_cache.stats()))


@app.post('/shutdown')
def shutdown(request: fastapi.Request):
    """Gracefully stop the server (with several worker processes: all of them)."""
    # A request without a body can be sent by any web page that is open in a browser on a machine that
    # reaches this port. Browsers mark such requests with an Origin header; command line tools do not.
    if request.headers.get('origin') is not None:
        raise fastapi.HTTPException(status_code=403, detail='Not allowed from a web page')

    def _terminate():
        time.sleep(0.2)
        try:
            # A worker that stops alone is simply restarted by its supervisor, so that is the one to stop
            supervisor = multiprocessing.parent_process()
            os.kill(supervisor.pid if supervisor is not None else os.getpid(), signal.SIGTERM)
        except Exception:
            pass

    threading.Thread(target=_terminate, daemon=True).start()
    return {"ok": True}


def _exit_with_parent() -> None:
    """Standalone mode: the viewer starts this server and stops it when its window closes. If the viewer dies
    without getting the chance (killed, crashed, terminal closed), the server must not stay behind."""
    parent = os.environ.get(ENV_PARENT_PID, '')
    if not parent.isdigit() or os.getppid() != int(parent):
        return  # not started by a viewer (or this is a worker process, whose parent is the supervisor)

    def watch():
        while os.getppid() == int(parent):
            time.sleep(1.0)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, name='parent-watch', daemon=True).start()


_exit_with_parent()

# --------------------------------------------------------------------------------------------------------------------------------
# Entry point

if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser('Dataset visualizer server', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Address to bind to.')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='Port to listen on.')
    parser.add_argument('--workers', type=int, default=int(os.environ.get(ENV_WORKERS, 1)), help=f'Number of server processes. One is enough for most uses; every process keeps its own dataset indexes. Same as ${ENV_WORKERS}.')
    parser.add_argument('--root', type=str, action='append', default=[], help=f'Restrict the server to this directory (repeatable). Same as ${ENV_ROOTS}.')
    args = parser.parse_args()

    if args.root:
        os.environ[ENV_ROOTS] = os.pathsep.join(os.path.abspath(p) for p in args.root)  # inherited by the workers

    uvicorn.run('server:app', host=args.host, port=args.port, workers=args.workers)

# --------------------------------------------------------------------------------------------------------------------------------

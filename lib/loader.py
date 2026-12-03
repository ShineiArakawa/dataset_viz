"""Background loading of image pages for the viewer. Contains no GUI code.

Each viewer pane owns a `PageLoader`. The UI thread describes what it wants to see as an immutable `PageSpec`;
the loader thread turns the latest spec into a `Page` whose tiles fill in progressively:

    spec -> items (names, sizes) -> resolution that fits the canvas -> tiles from the cache
         -> the rest streamed from the server -> decoded on a thread pool -> `Page.tiles`

All panes share one `Shared` object: the server connection, a byte-bounded cache of decoded images and the
dataset catalog. Requests are "latest wins": a superseded load stops at the next image, and what it already
decoded stays in the cache.
"""

from __future__ import annotations

import collections
import concurrent.futures as futures
import dataclasses
import functools
import os
import threading
import time
import typing

import numpy as np

import lib.cache as cache
import lib.client as client
import lib.cmap as cmap
import lib.imaging as imaging
import lib.protocol as protocol
import lib.schema as schema

DECODE_WORKERS = min(8, os.cpu_count() or 4)
MAX_ITEM_TABLES = 64  # remembered views (a view = one class of one dataset, or its overview)
MAX_TABLE_ITEMS = 200_000  # a table that grows beyond this is reset
MAX_CANVAS_PIXELS = 16384 * 16384  # 1 GiB as an RGBA texture; larger grids are downscaled to fit


# ------------------------------------------------------------------------------------------------------------
# Data classes


@dataclasses.dataclass(frozen=True)
class PageSpec:
    """Everything that determines the content of a pane. Two equal specs show the same picture."""

    dset: str
    uid: str  # identity of the archive when it was opened; changes if the file is replaced
    view: str = 'class'  # 'class' or 'overview'
    class_idx: int = 0
    instance: int = 0  # overview only: which image of each class
    cursor: int = 0  # page number
    rows: int = 8
    cols: int = 8
    max_side: int = 0  # 0: original resolution
    cmap: str | None = None

    @property
    def count(self) -> int:
        return self.rows * self.cols

    @property
    def start(self) -> int:
        return self.cursor * self.count


class Item(typing.NamedTuple):
    """An image as it is stored in the archive; `(0, 0)` is the size of a file the server could not read."""

    img_id: int
    name: str
    width: int
    height: int


class Page:
    """One page of tiles, written by a loader thread and read by the UI thread.

    `tiles[k]` is the `uint8[h, w, 3]` image of cell `k` (row-major) once it has arrived. `fresh` receives the
    index of every tile as it becomes available; the UI drains it to know what to upload.
    """

    def __init__(self, spec: PageSpec, items: list[Item], total: int, max_side: int):
        self.spec = spec
        self.items = items
        self.total = total  # number of items in the whole view
        self.max_side = max_side  # resolution limit actually used (may be lower than requested to fit the grid)
        self.sizes = [imaging.scaled_size(it.width, it.height, max_side) for it in items]  # of the tiles, as delivered
        self.cell_w = max((w for w, _ in self.sizes), default=1) or 1
        self.cell_h = max((h for _, h in self.sizes), default=1) or 1

        self.tiles: list[np.ndarray | None] = [None] * len(items)
        self.errors: dict[int, str] = {}
        self.fresh: collections.deque[int] = collections.deque()
        self.done = False

        self.n_fetched = 0  # tiles that had to come from the server
        self.bytes_fetched = 0
        self.seconds: float | None = None  # time until the page was complete
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self._n_settled = 0

    @property
    def canvas_size(self) -> tuple[int, int]:
        """`(width, height)` of the whole grid in pixels."""
        return self.spec.cols * self.cell_w, self.spec.rows * self.cell_h

    @property
    def n_pages(self) -> int:
        return max(1, -(-self.total // max(1, self.spec.count)))

    @property
    def progress(self) -> float:
        return 1.0 if not self.items else self._n_settled / len(self.items)

    def cell_origin(self, k: int) -> tuple[int, int]:
        """Top-left pixel of the tile of cell `k` inside the canvas (tiles are centered in their cell)."""
        tile = self.tiles[k]
        h, w = tile.shape[:2] if tile is not None else (self.cell_h, self.cell_w)
        return (k % self.spec.cols) * self.cell_w + (self.cell_w - w) // 2, (k // self.spec.cols) * self.cell_h + (self.cell_h - h) // 2

    def _settle(self, k: int, tile: np.ndarray | None, error: str | None = None) -> None:
        if tile is not None and (tile.shape[0] > self.cell_h or tile.shape[1] > self.cell_w):
            tile = np.ascontiguousarray(tile[:self.cell_h, :self.cell_w])  # header and data disagreed
        with self._lock:
            if self.tiles[k] is not None or k in self.errors:
                return
            if tile is None:
                self.errors[k] = error or 'unknown error'
            else:
                self.tiles[k] = tile
            self._n_settled += 1
        if tile is not None:
            self.fresh.append(k)

    def _finish(self) -> None:
        self.seconds = time.perf_counter() - self._t0
        self.done = True


def compose_canvas(page: Page) -> np.ndarray:
    """The whole grid of a page as one `uint8[H, W, 3]` image (cells without a tile stay black)."""
    width, height = page.canvas_size
    canvas = np.zeros((height, width, 3), np.uint8)
    for k, tile in enumerate(list(page.tiles)):
        if tile is not None:
            x, y = page.cell_origin(k)
            canvas[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
    return canvas


# ------------------------------------------------------------------------------------------------------------
# Helpers


@functools.lru_cache(maxsize=64)
def lds_order(cols: int, rows: int) -> tuple[int, ...]:
    """Cell indices (row-major) in a low-discrepancy order, so that a loading grid fills in evenly."""
    def phi(d, iterations=20):
        x = 2.0
        for _ in range(iterations):
            x = pow(1 + x, 1 / (d + 1))
        return x
    g = phi(2)  # plastic number; its inverse powers drive the R2 sequence
    a0, a1 = 1 / g, 1 / g**2

    order: list[int] = []
    seen = bytearray(cols * rows)
    i = 0
    while len(order) < cols * rows:
        k = int(rows * ((a1 * i) % 1)) * cols + int(cols * ((a0 * i) % 1))
        i += 1
        if not seen[k]:
            seen[k] = 1
            order.append(k)
    return tuple(order)


def fit_max_side(sizes: typing.Iterable[tuple[int, int]], cols: int, rows: int, max_canvas_side: int,
                 max_canvas_pixels: int = MAX_CANVAS_PIXELS, limit: int = 0) -> int:
    """Resolution limit with which a grid of images of the given original sizes fits the canvas limits.

    `limit` (0 = original resolution) is returned if the grid fits with it; otherwise the largest smaller
    limit that fits. The server downscales by the same rule (`imaging.scaled_size`), so the answer is exact
    and needs no trial requests.
    """
    unique = set(sizes)  # usually a single size

    def fits(max_side: int) -> bool:
        scaled = [imaging.scaled_size(w, h, max_side) for w, h in unique]
        width = (max((w for w, _ in scaled), default=1) or 1) * cols
        height = (max((h for _, h in scaled), default=1) or 1) * rows
        return width <= max_canvas_side and height <= max_canvas_side and width * height <= max_canvas_pixels

    if fits(limit):
        return limit
    lo, hi = 1, max(1, (limit or max(max(size) for size in unique)) - 1)
    while lo < hi:  # the grid only grows with the limit, so the largest fitting one can be bisected
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


# ------------------------------------------------------------------------------------------------------------
# State shared by all panes


class Catalog:
    """Datasets known to the viewer. `peek` never blocks; opening happens on a background thread."""

    def __init__(self, dset_client: client.DatasetClient, notify: typing.Callable[[], None]):
        self._client = dset_client
        self._notify = notify
        self._infos: dict[str, client.DatasetInfo] = {}
        self._errors: dict[str, str] = {}
        self._pending: set[str] = set()
        self._lock = threading.Lock()

    def peek(self, path: str) -> client.DatasetInfo | None:
        return self._infos.get(path)

    def error(self, path: str) -> str | None:
        return self._errors.get(path)

    def fetch(self, path: str) -> None:
        """Start opening `path` unless it is known, failed, or already on its way."""
        with self._lock:
            if path in self._infos or path in self._errors or path in self._pending:
                return
            self._pending.add(path)
        # A daemon thread: opening a huge archive on a slow server must not keep the program from exiting
        threading.Thread(target=self._open, args=(path,), name='catalog', daemon=True).start()

    def _open(self, path: str) -> None:
        try:
            info = self._client.open_dataset(path)
            with self._lock:
                self._infos[path] = info
        except Exception as e:
            with self._lock:
                self._errors[path] = str(e)
        finally:
            with self._lock:
                self._pending.discard(path)
            self._notify()

    def invalidate(self, path: str | None = None) -> None:
        """Forget one dataset (or all), so that it is opened again on next use."""
        with self._lock:
            if path is None:
                self._infos.clear()
                self._errors.clear()
            else:
                self._infos.pop(path, None)
                self._errors.pop(path, None)


class Shared:
    """Resources shared by all panes: connection, decoded-image cache, catalog, decode pool."""

    def __init__(self, dset_client: client.DatasetClient, cache_bytes: int = 1 << 30, prefetch: bool = True, notify: typing.Callable[[], None] | None = None):
        self.client = dset_client
        self.notify = notify or (lambda: None)  # called (from any thread) whenever the UI has something new to show
        self.tiles: cache.ByteLRU[tuple, np.ndarray] = cache.ByteLRU(cache_bytes)
        self.catalog = Catalog(dset_client, self._notify)
        self.pool = futures.ThreadPoolExecutor(max_workers=DECODE_WORKERS, thread_name_prefix='decode')
        self.prefetch = prefetch
        self.max_canvas_side = 16384  # lowered to GL_MAX_TEXTURE_SIZE by the viewer if necessary
        self._tables: collections.OrderedDict[tuple, dict[int, Item]] = collections.OrderedDict()
        self._fits: dict[tuple, int] = {}
        self._lock = threading.Lock()

    def _notify(self) -> None:
        self.notify()

    def table(self, spec: PageSpec) -> dict[int, Item]:
        """Known items (by position in the view) of the view `spec` shows."""
        key = (spec.dset, spec.uid, spec.view, spec.class_idx, spec.instance)
        with self._lock:
            table = self._tables.get(key)
            if table is None or len(table) > MAX_TABLE_ITEMS:
                table = self._tables[key] = {}
            self._tables.move_to_end(key)
            while len(self._tables) > MAX_ITEM_TABLES:
                self._tables.popitem(last=False)
            return table

    @staticmethod
    def _fit_key(spec: PageSpec) -> tuple:
        return (spec.dset, spec.uid, spec.rows, spec.cols, spec.max_side)

    def known_fit(self, spec: PageSpec) -> int | None:
        """Resolution limit the last page of this dataset needed with this grid, if there was one."""
        return self._fits.get(self._fit_key(spec))

    def remember_fit(self, spec: PageSpec, max_side: int) -> None:
        if len(self._fits) > 1024:
            self._fits.clear()
        self._fits[self._fit_key(spec)] = max_side

    @staticmethod
    def tile_key(spec: PageSpec, item: Item, size: tuple[int, int]) -> tuple:
        # The delivered size is part of the key: the same image at another resolution is another tile
        return (spec.dset, spec.uid, item.img_id, size[0], size[1])


# ------------------------------------------------------------------------------------------------------------
# Loader


class _Cancelled(Exception):
    pass


class PageLoader:
    """Loads the pages of one pane on its own thread.

    Attributes read by the UI thread
    --------------------------------
    page : the most recent page whose layout is known (its tiles may still be arriving), or None
    error : why the page that was asked for could not be loaded; None while it is loading or shown
    busy : whether the loader is working (also true while it only prefetches)
    loading : whether the page that was asked for is still on its way
    """

    def __init__(self, shared: Shared, name: str = 'loader'):
        self.shared = shared
        self.page: Page | None = None
        self.error: str | None = None
        self.busy = False

        self._wanted: PageSpec | None = None
        self._gen = 0
        self._cond = threading.Condition()
        self._slots = threading.BoundedSemaphore(4 * DECODE_WORKERS)  # undecoded images waiting for the pool
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def request(self, spec: PageSpec | None) -> None:
        """Ask for `spec` to be shown. Cheap and non-blocking; repeating the current spec does nothing."""
        with self._cond:
            if spec == self._wanted:
                return
            self._wanted = spec
            self._gen += 1
            self.busy = spec is not None
            self._cond.notify()

    def retry(self) -> None:
        """Load the current spec again (after an error)."""
        with self._cond:
            if self._wanted is not None:
                self._gen += 1
                self.busy = True
                self._cond.notify()

    @property
    def wanted(self) -> PageSpec | None:
        """The page that was asked for last."""
        return self._wanted

    @property
    def loading(self) -> bool:
        spec, page = self._wanted, self.page
        return self.busy and spec is not None and (page is None or page.spec != spec or not page.done)

    # --------------------------------------------------------------------------------------------------------

    def _check(self, gen: int) -> None:
        if gen != self._gen:
            raise _Cancelled

    def _fail(self, gen: int, message: str) -> None:
        with self._cond:
            if gen == self._gen:  # a failure of a superseded load is nobody's business
                self.error = message

    def _run(self) -> None:
        seen = 0
        while True:
            with self._cond:
                while self._gen == seen:
                    self._cond.wait()
                seen, spec = self._gen, self._wanted
                self.error = None  # every attempt starts with a clean slate

            if spec is not None:
                page = None
                try:
                    page = self._load(spec, seen, show=True)
                    if page is None:
                        # The dataset is not open (any more): accept the very same spec again once it is
                        with self._cond:
                            if self._gen == seen:
                                self._wanted = None
                except _Cancelled:
                    pass
                except client.ServerError as e:
                    if e.status == 409:  # the archive changed on disk: have it opened again
                        self.shared.catalog.invalidate(spec.dset)
                    self._fail(seen, str(e))
                except Exception as e:  # keep the thread alive whatever happens
                    self._fail(seen, f'{type(e).__name__}: {e}')

                if page is not None and self.shared.prefetch:
                    try:
                        self._prefetch(page, seen)
                    except _Cancelled:
                        pass
                    except client.ServerError as e:
                        if e.status == 409:
                            self.shared.catalog.invalidate(spec.dset)
                    except Exception:
                        pass  # what is on screen is complete; a neighbour that failed will say so when visited

            with self._cond:
                if self._gen == seen:
                    self.busy = False
            self.shared.notify()

    def _load(self, spec: PageSpec, gen: int, show: bool) -> Page | None:
        """Bring the tiles of `spec` into the cache; with `show`, also publish them as `self.page`."""
        shared = self.shared
        info = shared.catalog.peek(spec.dset)
        if info is None or info.uid != spec.uid:
            return None  # the UI will come back with a spec once the dataset is (re)opened

        total = info.view_total(spec.view, spec.class_idx)
        n = max(0, min(spec.count, total - spec.start))
        order = [k for k in lds_order(spec.cols, spec.rows) if k < n]

        def open_stream(max_side: int, want: list[int]) -> tuple[typing.Iterator, dict]:
            request = schema.PageRequest(dset_file=spec.dset, uid=spec.uid, view=spec.view, class_idx=spec.class_idx, instance=spec.instance,
                                         start=spec.start, count=n, want=want, max_side=max_side)
            stream = shared.client.iter_page(request)
            try:
                return stream, next(stream)
            except BaseException:
                stream.close()
                raise

        table = shared.table(spec)
        stream = None
        stream_side = -1  # resolution limit of the image data the open stream carries (-1: it carries none)
        try:
            if any(spec.start + k not in table for k in range(n)):
                # The items of this page are not known yet. Normally one request brings their description
                # together with their data. Only if this grid is known not to fit the canvas at the requested
                # resolution, the description is asked for alone: the data would be thrown away.
                known_fit = shared.known_fit(spec)
                together = known_fit is None or known_fit == spec.max_side
                stream, manifest = open_stream(spec.max_side, order if together else [])
                stream_side = spec.max_side if together else -1
                for k, (img_id, name, (w, h)) in enumerate(zip(manifest['ids'], manifest['names'], manifest['orig_sizes'])):
                    table[spec.start + k] = Item(img_id, name, w, h)
                if any(spec.start + k not in table for k in range(n)):
                    raise client.ServerError('the server described fewer images than the page has')
            self._check(gen)
            items = [table[spec.start + k] for k in range(n)]

            # Grids that exceed what one texture can hold are shown at the highest resolution that fits
            max_side = fit_max_side([(it.width, it.height) for it in items], spec.cols, spec.rows, shared.max_canvas_side, limit=spec.max_side)
            shared.remember_fit(spec, max_side)

            page = Page(spec, items, total, max_side)
            tasks: list[futures.Future] = []

            # Tiles that are already decoded
            missing: list[int] = []
            for k in order:
                rgb = shared.tiles.get(shared.tile_key(spec, items[k], page.sizes[k]))
                if rgb is None:
                    missing.append(k)
                elif show:
                    if spec.cmap is None:
                        page._settle(k, rgb)
                    else:
                        tasks.append(shared.pool.submit(self._deliver, page, k, rgb, gen))

            if show:
                self.page = page
                shared.notify()

            # The rest comes from the server, in display-priority order. A stream that is already open is
            # used only if it carries exactly that; otherwise nothing but the missing tiles is asked for.
            if stream is not None and (stream_side != max_side or len(missing) < len(order)):
                stream.close()
                stream = None
            if missing and stream is None:
                stream, _ = open_stream(max_side, missing)
            if stream is not None:
                wanted = set(missing)
                for frame in stream:
                    self._check(gen)
                    k = frame.index
                    if k not in wanted:
                        continue
                    page.n_fetched += 1
                    page.bytes_fetched += len(frame.payload)
                    if frame.status != protocol.STATUS_IMAGE:
                        page._settle(k, None, frame.payload.decode('utf-8', errors='replace'))
                        shared.notify()
                        continue
                    self._slots.acquire()
                    tasks.append(shared.pool.submit(self._decode, page, k, frame.payload, gen, show))

            for task in tasks:
                while not task.done():
                    self._check(gen)
                    futures.wait([task], timeout=0.05)
            page._finish()
            shared.notify()
            return page
        finally:
            if stream is not None:
                stream.close()

    def _decode(self, page: Page, k: int, payload: bytes, gen: int, show: bool) -> None:
        try:
            if gen != self._gen:
                return  # superseded while waiting in the queue
            try:
                rgb = imaging.decode_rgb(payload)
            except Exception as e:
                page._settle(k, None, f'cannot decode image: {e}')
                return
            self.shared.tiles.put(Shared.tile_key(page.spec, page.items[k], page.sizes[k]), rgb, rgb.nbytes)
            if show:
                self._deliver(page, k, rgb, gen)
        finally:
            self._slots.release()

    def _deliver(self, page: Page, k: int, rgb: np.ndarray, gen: int) -> None:
        if gen != self._gen:
            return
        try:
            tile = rgb if page.spec.cmap is None else cmap.apply_color_map_u8(rgb, page.spec.cmap)
            page._settle(k, tile)
        except Exception as e:
            page._settle(k, None, f'{type(e).__name__}: {e}')
        self.shared.notify()

    def _prefetch(self, page: Page, gen: int) -> None:
        """Warm the cache with the neighbouring pages while the user looks at the current one."""
        decoded = sum(w * h * 3 for w, h in page.sizes)
        if decoded * 4 > self.shared.tiles.max_bytes:
            return  # pages are too big for the cache to hold neighbours without evicting what is on screen
        for step in (1, -1):
            cursor = page.spec.cursor + step
            if 0 <= cursor < page.n_pages:
                self._check(gen)
                self._load(dataclasses.replace(page.spec, cursor=cursor), gen, show=False)

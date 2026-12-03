"""Image-dataset view of a zip archive.

An archive is treated as an image folder: every image member belongs to the class named after its parent
directory. No `dataset.json` is required (it is only summarized for display if present), so any zip of images
can be browsed.

Everything is kept in flat numpy arrays; per-image Python objects are only created for the handful of images
of the page that is being served.
"""

from __future__ import annotations

import collections
import itertools
import json
import os
import threading
import typing

import natsort
import numpy as np

import lib.imaging as imaging
import lib.zipindex as zipindex

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp', '.tif', '.tiff')

MAX_IMAGE_FILE_BYTES = 256 << 20  # a single image file larger than this is reported as an error, never read
MAX_META_BYTES = 256 << 20  # a larger dataset.json is ignored
META_VALUE_BYTES = 2048  # top-level dataset.json values longer than this are only described, not returned
META_MAX_MEMBERS = 64  # top-level dataset.json members beyond this number are only counted
META_MAX_DEPTH = 32  # deeper values are only described (they would also be unreadable in the viewer)

_BAD_SIZE = 0xFFFFFFFF  # marks an image whose header could not be read
_SLASH = 0x2F


class DatasetError(Exception):
    """The dataset cannot be opened or the request does not match it."""


# ------------------------------------------------------------------------------------------------------------
# Vectorized helpers on the name blob


def _image_mask(arr: np.ndarray, name_off: np.ndarray) -> np.ndarray:
    """Boolean mask of the members whose name ends with one of `IMAGE_EXTS` (case-insensitive)."""
    n = len(name_off) - 1
    if n == 0 or len(arr) < 5:
        return np.zeros(n, bool)

    start, end = name_off[:-1], name_off[1:]
    length = end - start

    # Last five bytes of every name, lower-cased ('.' and digits are unaffected by `| 0x20`)
    tail = np.lib.stride_tricks.sliding_window_view(arr, 5)[np.maximum(end - 5, 0)] | 0x20
    last4 = np.ascontiguousarray(tail[:, 1:]).view('<u4')[:, 0]

    def codes(exts):
        return np.array([int.from_bytes(e.encode(), 'little') for e in exts], np.uint32)

    ext4 = codes([e for e in IMAGE_EXTS if len(e) == 4])  # '.png' ...: the dot is part of the last 4 bytes
    ext5 = codes([e[1:] for e in IMAGE_EXTS if len(e) == 5])  # '.jpeg' ...: the dot is the byte before
    mask = (length > 4) & np.isin(last4, ext4) & (tail[:, 0] != (_SLASH | 0x20))
    mask |= (length > 5) & np.isin(last4, ext5) & (tail[:, 0] == ord('.'))

    # Resource forks that macOS adds next to every file are not images
    junk = b'__MACOSX/'
    if len(arr) >= len(junk):
        head = np.lib.stride_tricks.sliding_window_view(arr, len(junk))[np.minimum(start, len(arr) - len(junk))]
        mask &= ~((length > len(junk)) & (head == np.frombuffer(junk, np.uint8)).all(axis=1))
    return mask


def _dir_lengths(arr: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Byte length of the directory part of each name (-1 for members at the archive root)."""
    slashes = np.flatnonzero(arr == _SLASH)
    if len(slashes) == 0:
        return np.full(len(start), -1, np.int64)
    j = np.searchsorted(slashes, end, side='left') - 1  # last slash inside or before the name
    last = np.where(j >= 0, slashes[np.maximum(j, 0)], -1)
    return np.where(last >= start, last - start, -1)


def _rows_equal(arr: np.ndarray, a: np.ndarray, b: np.ndarray, width: int) -> np.ndarray:
    """Whether the `width` bytes at positions `a` equal those at positions `b` (chunked to bound memory)."""
    win = np.lib.stride_tricks.sliding_window_view(arr, width)
    out = np.empty(len(a), bool)
    step = max(1, (8 << 20) // width)
    for i in range(0, len(a), step):
        out[i:i + step] = (win[a[i:i + step]] == win[b[i:i + step]]).all(axis=1)
    return out


def _group_by_directory(arr: np.ndarray, start: np.ndarray, dir_len: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the images (in archive order) into runs that share a directory.

    Returns `(run_start, run_dir_len)`. Python-level work is proportional to the number of runs, which is the
    number of classes for any archive written class by class.
    """
    n = len(start)
    same = dir_len[1:] == dir_len[:-1]
    for width in np.unique(dir_len[1:][same]):
        if width <= 0:
            continue
        k = np.flatnonzero(same & (dir_len[1:] == width)) + 1
        same[k[~_rows_equal(arr, start[k], start[k - 1], int(width))] - 1] = False
    run_start = np.flatnonzero(np.concatenate(([True], ~same))) if n else np.zeros(0, np.int64)
    return run_start, dir_len[run_start]


def _numeric_middle_order(names: list[str]) -> list[int] | None:
    """Natural order of names that differ in a single number only ('img7.png', 'img10.png'); None otherwise.

    This is the usual shape of unpadded counters, and sorting integers is an order of magnitude faster than
    the general natural-sort algorithm.
    """
    def common_prefix_length(strings: list[str]) -> int:
        lo, hi = min(strings), max(strings)  # the common prefix of these two is the common prefix of all
        n = 0
        for x, y in zip(lo, hi):
            if x != y:
                break
            n += 1
        return n

    first = names[0]
    head = common_prefix_length(names)
    tail = common_prefix_length([name[::-1] for name in names])
    while head > 0 and first[head - 1].isdigit():  # the number must not be cut in two
        head -= 1
    while tail > 0 and first[len(first) - tail].isdigit():
        tail -= 1

    keys = []
    for name in names:
        middle = name[head:len(name) - tail]
        if len(name) < head + tail or not (middle.isascii() and middle.isdigit()):
            return None
        keys.append(int(middle))
    return sorted(range(len(names)), key=keys.__getitem__)  # stable, like the general algorithm


def _natural_order(arr: np.ndarray, start: np.ndarray, end: np.ndarray, decode: typing.Callable[[int, int], str]) -> np.ndarray | None:
    """Permutation that sorts the names `arr[start:end]` naturally, or None if they already are sorted."""
    n = len(start)
    if n < 2:
        return None

    length = end - start
    width = int(length[0])
    if width > 0 and bool((length == width).all()):
        # Fixed-width ASCII names whose digits sit in the same columns (zero-padded counters, the usual case):
        # natural order equals plain byte order, which numpy sorts without creating a single Python string.
        mat = np.lib.stride_tricks.sliding_window_view(arr, width)[start]
        digit = (mat >= 0x30) & (mat <= 0x39)
        if bool((mat < 0x80).all()) and bool((digit.all(axis=0) | ~digit.any(axis=0)).all()):
            keys = np.ascontiguousarray(mat).view(f'S{width}')[:, 0]
            if bool((keys[:-1] <= keys[1:]).all()):
                return None
            return np.argsort(keys, kind='stable')

    names = [decode(x, y) for x, y in zip(start.tolist(), end.tolist())]
    order = _numeric_middle_order(names)
    if order is None:
        order = natsort.index_natsorted(names)
    order = np.asarray(order, np.int64)
    return None if bool((order[:-1] < order[1:]).all()) else order


# ------------------------------------------------------------------------------------------------------------
# dataset.json summary


def _string_quotes(arr: np.ndarray, carry: int) -> tuple[np.ndarray, int]:
    """Mask of the quotes that open or close a string (escaped ones are not), and the length of the run of
    backslashes the chunk ends with (`carry` is that length for the previous chunk)."""
    quotes = arr == 0x22
    backslash = arr == 0x5C
    if not backslash.any():
        if carry % 2 == 1 and quotes[0]:
            quotes[0] = False  # escaped by the backslash the previous chunk ended with
        return quotes, 0

    idx = np.arange(len(arr), dtype=np.int32)
    last_other = np.maximum.accumulate(np.where(backslash, np.int32(-1), idx))  # last non-backslash at or before i
    run = idx - last_other  # length of the run of backslashes that ends at i
    run[last_other < 0] += carry  # the run started in the previous chunk

    q = np.flatnonzero(quotes)
    before = np.where(q > 0, run[np.maximum(q - 1, 0)], carry)  # backslashes right in front of each quote
    quotes[q[before % 2 == 1]] = False  # an odd number escapes the quote
    return quotes, int(run[-1])


def _depth(value, limit: int) -> int:
    """Nesting depth of a parsed JSON value, counted up to `limit + 1`."""
    depth, level = 0, [value]
    while level and depth <= limit:
        depth += 1
        level = [child for v in level if isinstance(v, (list, dict)) for child in (v.values() if isinstance(v, dict) else v)]
    return depth


def summarize_json(data: bytes, max_value_bytes: int = META_VALUE_BYTES, chunk: int = 4 << 20, max_members: int = META_MAX_MEMBERS) -> dict:
    """Small top-level values of a JSON object; large ones are replaced by a short description.

    Dataset descriptions tend to hold a few scalars next to lists with one item per image. Parsing those lists
    into Python objects only to throw them away costs hundreds of megabytes, so the top-level structure is
    located with numpy, chunk by chunk, and only the small members are handed to the JSON parser. The result
    is small whatever the document looks like: at most `max_members` members of at most `max_value_bytes`.
    """
    # One pass: positions of the commas that separate top-level members, and for each member the number of
    # commas one level deeper (= its item count - 1).
    in_str, depth, backslashes = False, 0, 0  # state carried across chunks
    lo = hi = -1  # the outermost braces
    cuts: list[int] = []
    items: list[int] = []
    n_cuts = 0
    pending = 0  # nested commas seen since the last cut
    for base in range(0, len(data), chunk):
        arr = np.frombuffer(data, np.uint8, min(chunk, len(data) - base), base)
        quotes, backslashes = _string_quotes(arr, backslashes)
        quoted = np.logical_xor.accumulate(quotes)  # True from an opening quote up to its closing quote
        if in_str:
            quoted = ~quoted
        opens = ((arr == 0x5B) | (arr == 0x7B)) & ~quoted
        closes = ((arr == 0x5D) | (arr == 0x7D)) & ~quoted
        level = depth + np.cumsum(opens.view(np.int8) - closes.view(np.int8), dtype=np.int32)  # depth after each byte
        commas = (arr == 0x2C) & ~quoted

        if lo < 0:
            first = np.flatnonzero(opens & (level == 1))
            if len(first):
                lo = base + int(first[0])
        last = np.flatnonzero(closes & (level == 0))
        if len(last):
            hi = base + int(last[-1])

        cut = np.flatnonzero(commas & (level == 1))
        nested = np.flatnonzero(commas & (level == 2))
        if len(cut):
            n_cuts += len(cut)
            if len(cuts) <= max_members:  # members beyond the limit are only counted
                before = np.searchsorted(nested, cut)
                items.append(pending + int(before[0]))
                items.extend(np.diff(before).tolist())
                cuts.extend((cut + base).tolist())
                pending = len(nested) - int(before[-1])
        else:
            pending += len(nested)
        in_str, depth = bool(quoted[-1]), int(level[-1])
    items.append(pending)

    if lo < 0 or hi <= lo or data[lo:lo + 1] != b'{':
        return {}

    out: dict = {}
    bounds = [lo, *[c for c in cuts if lo < c < hi], hi]
    counts = [n for c, n in zip([*cuts, hi], items) if lo < c <= hi]
    decoder = json.JSONDecoder()
    for a, b, n_commas in itertools.islice(zip(bounds[:-1], bounds[1:], counts), max_members):
        if b - a - 1 <= max_value_bytes:
            member = data[a + 1:b]
            if member.strip():
                for key, value in json.loads(b'{' + member + b'}').items():
                    out[key] = value if _depth(value, META_MAX_DEPTH) <= META_MAX_DEPTH else '<deeply nested value>'
            continue
        head = data[a + 1:a + 1 + 4096].decode('utf-8', errors='replace').lstrip()  # the key is all that is read
        key, pos = decoder.raw_decode(head)
        value = head[pos:].lstrip().removeprefix(':').lstrip()
        kind = {'[': f'list of {n_commas + 1} items', '{': f'object with {n_commas + 1} members'}.get(value[:1], f'{b - a - 1} bytes')
        out[key] = f'<{kind}>'
    if n_cuts + 1 > max_members:
        out['...'] = f'<{n_cuts + 1 - max_members} more members>'
    return out


# ------------------------------------------------------------------------------------------------------------
# Dataset


class ZipImageDataset:
    """Images of a zip archive grouped into classes.

    Images are addressed by their *image id*: the position among the image members in archive order.

    Attributes
    ----------
    class_names : list[str]
        Naturally sorted class (directory) names; images at the archive root form the class ``''``.
    class_counts : np.ndarray
        Number of images per class.
    """

    def __init__(self, path: str):
        self.path = path
        self.index = zipindex.ZipIndex(path)
        self.uid = '{:x}.{:x}'.format(*self.index.signature[:2])
        self._lock = threading.Lock()
        self._sort_lock = threading.Lock()  # one natural sort at a time: it is pure Python, more would only compete
        self._order: dict[int, np.ndarray | None] = {}  # class id -> natural order (None: archive order)
        self._order_bytes = 0
        self._meta: dict | None = None
        self._meta_bytes = 0
        self._build()

    def _build(self) -> None:
        index = self.index
        arr = np.frombuffer(index.names, np.uint8)

        eid = np.flatnonzero(_image_mask(arr, index.name_off))
        start, end = index.name_off[eid], index.name_off[eid + 1]
        dir_len = _dir_lengths(arr, start, end)
        run_start, run_dir_len = _group_by_directory(arr, start, dir_len)

        # Class id per run (Python work proportional to the number of runs, not images)
        ids: dict[bytes, int] = {}
        run_cls = np.empty(len(run_start), np.int64)
        for r, (s, d) in enumerate(zip(start[run_start].tolist(), run_dir_len.tolist())):
            run_cls[r] = ids.setdefault(index.names[s:s + d] if d > 0 else b'', len(ids))

        names = [zipindex.decode_name(raw) for raw in ids]
        rank = np.empty(len(names), np.int64)
        rank[natsort.index_natsorted(names)] = np.arange(len(names))
        self.class_names: list[str] = [names[i] for i in np.argsort(rank)]

        run_len = np.diff(np.append(run_start, len(eid)))
        cls = np.repeat(rank[run_cls], run_len)
        self.class_counts = np.bincount(cls, minlength=len(names)).astype(np.int64)
        self._class_off = np.concatenate(([0], np.cumsum(self.class_counts)))

        small = len(index) < 2**31
        self._eid = eid.astype(np.int32 if small else np.int64)  # image id -> zip entry id
        self._by_class = np.argsort(cls, kind='stable').astype(np.int32 if small else np.int64)
        self._base_off = np.where(dir_len >= 0, dir_len + 1, 0).astype(np.uint16 if int(dir_len.max(initial=0)) < 65535 else np.int64)
        self._wh = np.zeros((len(eid), 2), np.uint32)  # lazily probed sizes; pages stay untouched until used

    # --------------------------------------------------------------------------------------------------------

    @property
    def n_images(self) -> int:
        return len(self._eid)

    @property
    def nbytes(self) -> int:
        """Memory held for this dataset (the size table counts in full although it is filled lazily)."""
        arrays = (self._eid, self._by_class, self._base_off, self._wh, self.class_counts, self._class_off)
        return self.index.nbytes + sum(a.nbytes for a in arrays) + self._order_bytes + self._meta_bytes

    def is_stale(self) -> bool:
        """Whether the archive on disk is no longer the file that was indexed."""
        try:
            st = os.stat(self.path)
        except OSError:
            return True
        return (st.st_size, st.st_mtime_ns, st.st_ino) != self.index.signature

    def _name_span(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eid = self._eid[img]
        return self.index.name_off[eid] + self._base_off[img], self.index.name_off[eid + 1]

    def file_names(self, img: np.ndarray) -> list[str]:
        """File names (without the class directory) of the given image ids."""
        blob = self.index.names
        return [zipindex.decode_name(blob[a:b]) for a, b in zip(*(x.tolist() for x in self._name_span(img)))]

    def class_images(self, c: int) -> np.ndarray:
        """Image ids of class `c` in natural file-name order."""
        if not 0 <= c < len(self.class_names):
            raise DatasetError(f'class index {c} out of range')
        img = self._by_class[self._class_off[c]:self._class_off[c + 1]]

        with self._lock:
            known = c in self._order
            order = self._order.get(c)
        if not known:
            with self._sort_lock:  # requests that arrive together for the same class sort it once
                with self._lock:
                    known = c in self._order
                    order = self._order.get(c)
                if not known:
                    blob = self.index.names
                    start, end = self._name_span(img)
                    order = _natural_order(np.frombuffer(blob, np.uint8), start, end, lambda a, b: zipindex.decode_name(blob[a:b]))
                    if order is not None:
                        order = order.astype(img.dtype)
                    with self._lock:
                        self._order[c] = order
                        self._order_bytes += 0 if order is None else order.nbytes
        return img if order is None else img[order]

    def overview_images(self, start: int, count: int, instance: int) -> np.ndarray:
        """One image per class for the classes `start .. start + count`: the `instance`-th of each (clamped)."""
        out = []
        for c in range(max(start, 0), min(start + count, len(self.class_names))):
            img = self.class_images(c)
            out.append(img[min(max(instance, 0), len(img) - 1)])
        return np.asarray(out, self._eid.dtype)

    # --------------------------------------------------------------------------------------------------------
    # Image data

    def read(self, img: int) -> bytes:
        """The encoded image file."""
        return self.index.read(int(self._eid[img]), MAX_IMAGE_FILE_BYTES)

    def file_sizes(self, img: np.ndarray) -> np.ndarray:
        """Bytes needed to hold each image file in memory (the larger of its stored and its unpacked size)."""
        eid = self._eid[img]
        return np.maximum(self.index.usize[eid], self.index.csize[eid])

    def sizes(self, img: np.ndarray, pool=None) -> np.ndarray:
        """`(width, height)` per image id; `(0, 0)` for unreadable images. Probed on first use, then cached.

        `pool` (an executor) probes the unknown ones concurrently, which matters on slow disks.
        """
        wh = self._wh[img]
        todo = np.flatnonzero(wh[:, 0] == 0)
        if len(todo):
            ids = [int(i) for i in img[todo]]
            found = list(pool.map(self._probe, ids)) if pool is not None and len(ids) > 1 else [self._probe(i) for i in ids]
            for j, i, size in zip(todo.tolist(), ids, found):
                if size is not None:
                    wh[j] = self._wh[i] = size
        wh[wh[:, 0] == _BAD_SIZE] = 0
        return wh

    def _probe(self, img: int) -> tuple[int, int] | None:
        """Size of an image from as few bytes as possible; None if the file could not be read right now."""
        eid = int(self._eid[img])
        try:
            size = None
            for n in (imaging.PROBE_BYTES, imaging.PROBE_BYTES_MAX):
                head = self.index.read_prefix(eid, n, MAX_IMAGE_FILE_BYTES)
                size = imaging.probe_image_size(head)
                if size is None and (n == imaging.PROBE_BYTES_MAX or len(head) < n):
                    size = imaging.header_size(head)  # formats without a parser of their own
                if size is not None or len(head) < n:
                    break
            if size is None and int(self.index.usize[eid]) > imaging.PROBE_BYTES_MAX:
                size = imaging.header_size(self.index.read(eid, MAX_IMAGE_FILE_BYTES))  # header at the end of the file
            if size is not None and min(size) > 0 and max(size) < _BAD_SIZE:
                return size
        except OSError:
            return None  # a failing disk or network is not a property of the image: try again next time
        except Exception:
            pass
        return _BAD_SIZE, _BAD_SIZE

    def advise_willneed(self, img: np.ndarray) -> None:
        self.index.advise_willneed(self._eid[img])

    # --------------------------------------------------------------------------------------------------------
    # Metadata

    def meta(self) -> dict:
        """Summary of `dataset.json` at the archive root (empty if there is none)."""
        if self._meta is None:
            meta = {}
            eid = self.index.find('dataset.json')
            if eid is not None:
                try:
                    meta = summarize_json(self.index.read(eid, MAX_META_BYTES))
                except Exception as e:
                    meta = {'error': f'could not read dataset.json: {e}'}
            self._meta_bytes = len(json.dumps(meta))
            self._meta = meta
        return self._meta


# ------------------------------------------------------------------------------------------------------------
# Cache of open datasets


class DatasetCache:
    """Thread-safe LRU cache of open datasets, bounded by count and by the memory their indexes hold.

    Evicted datasets are not closed explicitly: requests that still use one keep it alive, and its file
    descriptor is released as soon as the last reference is gone.
    """

    def __init__(self, max_items: int = 16, max_bytes: int = 2 << 30):
        self.max_items = max_items
        self.max_bytes = max_bytes
        self._items: collections.OrderedDict[str, ZipImageDataset] = collections.OrderedDict()
        self._lock = threading.Lock()
        self._opening: dict[str, threading.Lock] = {}

    def get(self, path: str) -> ZipImageDataset:
        path = os.path.abspath(path)
        with self._lock:
            dset = self._items.get(path)
            if dset is not None:
                self._items.move_to_end(path)
            open_lock = self._opening.setdefault(path, threading.Lock())
        if dset is not None and not dset.is_stale():
            return dset

        with open_lock:  # concurrent requests for the same archive index it once
            with self._lock:
                dset = self._items.get(path)
            if dset is None or dset.is_stale():
                try:
                    dset = ZipImageDataset(path)
                except BaseException:
                    self.discard(path)  # a deleted or broken archive must not stay open in the cache
                    raise
                with self._lock:
                    self._items[path] = dset
                    self._items.move_to_end(path)
                    self._evict()
        return dset

    def discard(self, path: str) -> None:
        """Forget `path` (its file descriptor is released once no request uses the dataset any more)."""
        path = os.path.abspath(path)
        with self._lock:
            self._items.pop(path, None)
            self._opening.pop(path, None)

    def _evict(self) -> None:
        while len(self._items) > 1 and (len(self._items) > self.max_items or sum(d.nbytes for d in self._items.values()) > self.max_bytes):
            path, _ = self._items.popitem(last=False)
            self._opening.pop(path, None)

    def stats(self) -> dict:
        with self._lock:
            return {'datasets': len(self._items), 'index_bytes': sum(d.nbytes for d in self._items.values())}

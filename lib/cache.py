"""Thread-safe LRU cache bounded by the number of bytes it holds."""

from __future__ import annotations

import collections
import threading
import typing

K = typing.TypeVar('K', bound=typing.Hashable)
V = typing.TypeVar('V')


class ByteLRU(typing.Generic[K, V]):
    """Least-recently-used cache with a byte budget instead of an item count.

    A count-based cache is only safe as long as every item is small; with a byte budget the memory use is the
    same whether the items are thumbnails or 8K photographs. Items larger than the whole budget are not stored.
    """

    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self._items: collections.OrderedDict[K, tuple[V, int]] = collections.OrderedDict()
        self._lock = threading.Lock()
        self.nbytes = 0
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: K) -> bool:
        """Membership test that does not count as a use."""
        return key in self._items

    def get(self, key: K) -> V | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return item[0]

    def put(self, key: K, value: V, nbytes: int) -> None:
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self.nbytes -= old[1]
            if nbytes > self.max_bytes:
                return
            self._items[key] = (value, nbytes)
            self.nbytes += nbytes
            while self.nbytes > self.max_bytes:
                _, (_, size) = self._items.popitem(last=False)
                self.nbytes -= size

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self.nbytes = 0

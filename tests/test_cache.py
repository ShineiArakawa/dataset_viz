import threading

import lib.cache as cache


def test_evicts_least_recently_used_by_bytes():
    c = cache.ByteLRU(100)
    c.put('a', 'A', 40)
    c.put('b', 'B', 40)
    assert c.get('a') == 'A'  # 'b' is now the oldest
    c.put('c', 'C', 40)
    assert c.get('b') is None and c.get('a') == 'A' and c.get('c') == 'C'
    assert c.nbytes == 80 and len(c) == 2
    c.put('d', 'D', 100)  # exactly the budget: everything else has to go
    assert len(c) == 1 and c.nbytes == 100 and c.get('d') == 'D'


def test_replacing_a_key_updates_the_accounting():
    c = cache.ByteLRU(100)
    c.put('a', 1, 60)
    c.put('a', 2, 10)
    assert c.get('a') == 2 and c.nbytes == 10 and len(c) == 1


def test_oversized_items_are_not_stored():
    c = cache.ByteLRU(100)
    c.put('a', 1, 50)
    c.put('big', 2, 101)
    assert 'big' not in c and c.get('a') == 1 and c.nbytes == 50
    c.put('a', 3, 500)  # the stale smaller version must not survive either
    assert 'a' not in c and c.nbytes == 0


def test_zero_budget_disables_the_cache():
    c = cache.ByteLRU(0)
    c.put('a', 1, 1)
    assert len(c) == 0 and c.get('a') is None
    assert cache.ByteLRU(-5).max_bytes == 0


def test_statistics_and_clear():
    c = cache.ByteLRU(100)
    c.put('a', 1, 10)
    c.get('a'), c.get('a'), c.get('x')
    assert (c.hits, c.misses) == (2, 1)
    assert 'a' in c  # membership is not a use
    assert (c.hits, c.misses) == (2, 1)
    c.clear()
    assert len(c) == 0 and c.nbytes == 0


def test_concurrent_use_keeps_the_budget():
    c = cache.ByteLRU(10_000)

    def work(seed):
        for i in range(3000):
            key = (seed * 7 + i * 13) % 500
            if c.get(key) is None:
                c.put(key, key, 50 + key % 100)

    threads = [threading.Thread(target=work, args=(s,)) for s in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert c.nbytes <= c.max_bytes
    assert c.nbytes == sum(size for _, size in c._items.values())

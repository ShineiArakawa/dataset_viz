import concurrent.futures
import io
import json
import os
import random
import threading
import zipfile

import natsort
import numpy as np
import PIL.Image
import pytest

import lib.dataset as dataset
from helpers import encode_image


def names_of(dset: dataset.ZipImageDataset, class_name: str) -> list[str]:
    return dset.file_names(dset.class_images(dset.class_names.index(class_name)))


def test_classes_are_directories(mixed_zip):
    dset = dataset.ZipImageDataset(mixed_zip)
    assert dset.class_names == ['', 'broken', 'cats', 'dogs', 'nested/deep']
    assert dset.class_counts.tolist() == [1, 2, 3, 3, 1]
    assert dset.n_images == 10  # notes.txt, dataset.json, the directory entry and __MACOSX are not images


def test_images_are_naturally_sorted_within_a_class(mixed_zip):
    dset = dataset.ZipImageDataset(mixed_zip)
    assert names_of(dset, 'cats') == ['img1.png', 'img2.png', 'img10.png']  # archive order was 10, 2, 1
    assert names_of(dset, 'dogs') == ['a.jpg', 'b.JPEG', 'c.webp']
    assert names_of(dset, 'nested/deep') == ['x.png']
    assert names_of(dset, '') == ['root.png']


def test_read_returns_the_stored_file(mixed_zip):
    dset = dataset.ZipImageDataset(mixed_zip)
    with zipfile.ZipFile(mixed_zip) as z:
        for c, class_name in enumerate(dset.class_names):
            images = dset.class_images(c)
            for img, name in zip(images.tolist(), dset.file_names(images)):
                assert dset.read(img) == z.read(f'{class_name}/{name}' if class_name else name)


def test_sizes_come_from_headers(mixed_zip):
    dset = dataset.ZipImageDataset(mixed_zip)

    def sizes(class_name):
        return dset.sizes(dset.class_images(dset.class_names.index(class_name))).tolist()

    assert sizes('cats') == [[40, 30]] * 3
    assert sizes('dogs') == [[64, 48], [48, 64], [20, 20]]  # webp needs the PIL fallback
    assert sizes('broken') == [[0, 0], [8, 8]]  # an unreadable image has no size and does not fail the others
    assert sizes('broken') == [[0, 0], [8, 8]]  # cached result, including the failure


def test_overview_takes_one_image_per_class(mixed_zip):
    dset = dataset.ZipImageDataset(mixed_zip)
    first = dset.overview_images(0, 100, 0)
    assert len(first) == len(dset.class_names)
    assert [dset.file_names(first[i:i + 1])[0] for i in range(5)] == ['root.png', 'bad.png', 'img1.png', 'a.jpg', 'x.png']
    # the instance is clamped to the size of each class
    last = dset.overview_images(0, 100, 99)
    assert dset.file_names(last) == ['root.png', 'ok.png', 'img10.png', 'c.webp', 'x.png']
    assert dset.file_names(dset.overview_images(2, 2, 1)) == ['img2.png', 'b.JPEG']
    assert len(dset.overview_images(5, 10, 0)) == 0


def test_bad_class_index(mixed_zip):
    dset = dataset.ZipImageDataset(mixed_zip)
    for c in (-1, 5):
        with pytest.raises(dataset.DatasetError):
            dset.class_images(c)


def test_meta_summarizes_dataset_json(mixed_zip):
    meta = dataset.ZipImageDataset(mixed_zip).meta()
    assert meta == {'num_classes': 5, 'labels': '<list of 500 items>', 'render': {'seed': 0}}


def test_archive_without_images_or_metadata(tmp_path):
    path = tmp_path / 'docs.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('readme.txt', b'hi')
    dset = dataset.ZipImageDataset(str(path))
    assert dset.n_images == 0 and dset.class_names == [] and dset.meta() == {}
    assert len(dset.overview_images(0, 10, 0)) == 0


def test_interleaved_and_repeated_directories(tmp_path):
    """Members of a class need not be contiguous in the archive."""
    path = tmp_path / 'a.zip'
    rng = random.Random(0)
    members = [f'{c}/{i:03d}.png' for c in ('b', 'a', 'ab', 'a/b') for i in range(20)]
    rng.shuffle(members)
    with zipfile.ZipFile(path, 'w') as z:
        for m in members:
            z.writestr(m, b'')
    dset = dataset.ZipImageDataset(str(path))
    assert dset.class_names == ['a', 'a/b', 'ab', 'b']
    assert dset.class_counts.tolist() == [20] * 4
    for name in dset.class_names:
        assert names_of(dset, name) == [f'{i:03d}.png' for i in range(20)]


@pytest.mark.parametrize('style', ['padded', 'unpadded', 'mixed', 'unicode', 'zeros', 'digits_around', 'two_numbers', 'no_number'])
def test_natural_order_matches_natsort(tmp_path, style):
    rng = random.Random(1)
    numbers = rng.sample(range(100_000), 300)
    names = {
        'padded': [f'img_{i:06d}_{i % 7}.png' for i in numbers],  # fixed width: sorted without creating strings
        'unpadded': [f'img{i}.png' for i in numbers],
        'mixed': [f'{rng.choice("abcXYZ")}{i}_{rng.choice(["x", "10", "9a"])}.png' for i in numbers],
        'unicode': [f'画像{i}é.png' for i in numbers],
        'zeros': [f'n{"0" * rng.randrange(3)}{i % 50}.JPEG' for i in numbers],  # equal numbers written differently
        'digits_around': [f'run1_{i}_10.png' for i in numbers] + ['run1_1_10.png', 'run1_11_10.png', 'run1_110_10.png'],
        'two_numbers': [f'{i % 13}_{i}.png' for i in numbers],
        'no_number': [f'{"abcdefgh"[i % 8]}{"xyz"[i % 3]}{"pq"[i % 2]}.png' for i in numbers],
    }[style]
    names = list(dict.fromkeys(names))
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        for name in names:
            z.writestr(f'cls/{name}', b'')
    dset = dataset.ZipImageDataset(str(path))
    assert names_of(dset, 'cls') == natsort.natsorted(names)


# ------------------------------------------------------------------------------------------------------------
# dataset.json summary


DOCUMENTS = [
    {'a': 1, 'b': 'text', 'c': None, 'd': True, 'e': 1.5e3},
    {'labels': [[f'{i:05d}/img{i:08d}.png', i % 10] for i in range(1000)], 'n': 3},
    {'nested': {str(i): {'x': [1, 2, {'y': i}]} for i in range(400)}, 'tail': [1, 2, 3]},
    {'tricky': 'braces } ] { [ and , commas: "no escapes here', 'k,ey': '{', 'big': ['a,b', '}', ']'] * 900},
    {'empty_list': [], 'empty_obj': {}, 'big_empty_items': [[], {}] * 2000},
    {},
    # Escapes: quotes and backslashes inside strings, runs of backslashes right before a closing quote
    {'path': 'C:\\data\\', 'q': 'say "hi", {ok}', 'bs': '\\\\', 'mix': 'a\\"b\\\\"c', 'big': ['x\\', '"', '\\"', '],}'] * 700, 'tab': 'a\tb\n'},
    {'label': '猫', 'names': ['犬', 'é"', '\\'] * 800, 'n': 1},  # non-ASCII text is written as \uXXXX escapes
]


def expected_summary(doc: dict, limit: int) -> dict:
    out = {}
    for key, value in doc.items():
        text = json.dumps(value)
        if len(json.dumps(key)) + len(text) + 8 <= limit:
            out[key] = value
        elif isinstance(value, list):
            out[key] = f'<list of {len(value)} items>'
        elif isinstance(value, dict):
            out[key] = f'<object with {len(value)} members>'
    return out


@pytest.mark.parametrize('doc', DOCUMENTS)
@pytest.mark.parametrize('indent', [None, 2])
@pytest.mark.parametrize('chunk', [4 << 20, 4096, 7, 1])
def test_summarize_json(doc, indent, chunk):
    """Small members are returned, large ones described; the result does not depend on the chunking."""
    data = json.dumps(doc, indent=indent).encode()
    limit = 600
    got = dataset.summarize_json(data, max_value_bytes=limit, chunk=chunk)
    assert list(got) == list(doc)
    want = expected_summary(doc, limit)
    for key, value in got.items():
        if key in want:  # members close to the limit may fall on either side, depending on whitespace
            assert value == want[key] or (isinstance(value, str) and value.startswith('<')), key
        if isinstance(value, str) and value.startswith('<list'):
            assert value == f'<list of {len(doc[key])} items>'
        if isinstance(value, str) and value.startswith('<object'):
            assert value == f'<object with {len(doc[key])} members>'


def test_summarize_json_junk():
    assert dataset.summarize_json(b'[1, 2, 3]') == {}
    assert dataset.summarize_json(b'') == {}
    assert dataset.summarize_json(b'   {"a": 1}\n') == {'a': 1}
    assert dataset.summarize_json(b'\xef\xbb\xbf{"a": 1}') == {'a': 1}  # byte order mark


def test_summarize_json_large_document_with_escapes():
    """`json.dump` escapes every non-ASCII character by default, so real documents are full of backslashes."""
    doc = {'num_classes': 1000, 'class_names': ['猫'], 'labels': [[f'{i:05d}/画像{i}.png', i % 1000] for i in range(150_000)]}
    data = json.dumps(doc).encode()
    assert len(data) > (4 << 20) and b'\\u' in data
    assert dataset.summarize_json(data) == {'num_classes': 1000, 'class_names': ['猫'], 'labels': '<list of 150000 items>'}


def test_summarize_json_result_is_small_whatever_the_document():
    flat = {f'img/{i:07d}.png': i % 10 for i in range(200_000)}  # one member per image
    summary = dataset.summarize_json(json.dumps(flat).encode())
    assert len(summary) == dataset.META_MAX_MEMBERS + 1
    assert summary['...'] == f'<{200_000 - dataset.META_MAX_MEMBERS} more members>'
    assert summary['img/0000000.png'] == 0 and len(json.dumps(summary)) < 4000

    deep = json.dumps({'ok': [[1]], 'deep': json.loads('[' * 300 + ']' * 300)}).encode()
    assert dataset.summarize_json(deep) == {'ok': [[1]], 'deep': '<deeply nested value>'}


def test_broken_dataset_json_does_not_break_the_dataset(tmp_path):
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('c/1.png', encode_image(4, 4))
        z.writestr('dataset.json', b'{"a": 1, "b": oops}')
    dset = dataset.ZipImageDataset(str(path))
    assert dset.n_images == 1
    assert 'error' in dset.meta()


# ------------------------------------------------------------------------------------------------------------
# Cache of open datasets


def make_zip(path, n=3, tag=0):
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(n):
            z.writestr(f'c/{i}.png', encode_image(8, 8, seed=tag * 100 + i))
    return str(path)


def test_cache_reuses_and_evicts(tmp_path):
    paths = [make_zip(tmp_path / f'{i}.zip') for i in range(4)]
    cache = dataset.DatasetCache(max_items=2)
    first = cache.get(paths[0])
    assert cache.get(paths[0]) is first
    cache.get(paths[1])
    cache.get(paths[0])  # 0 is now the most recently used
    cache.get(paths[2])  # evicts 1
    assert cache.stats()['datasets'] == 2
    assert cache.get(paths[0]) is first
    assert first.read(0)  # an evicted or kept dataset stays usable for whoever holds it


def test_cache_respects_memory_budget(tmp_path):
    paths = [make_zip(tmp_path / f'{i}.zip') for i in range(3)]
    cache = dataset.DatasetCache(max_items=10, max_bytes=1)  # nothing fits, but the newest is always kept
    for p in paths:
        cache.get(p)
        assert cache.stats()['datasets'] == 1


def test_cache_notices_replaced_archive(tmp_path):
    path = make_zip(tmp_path / 'a.zip', n=3)
    cache = dataset.DatasetCache()
    old = cache.get(path)
    assert not old.is_stale() and old.n_images == 3

    make_zip(tmp_path / 'new.zip', n=5, tag=1)
    os.replace(tmp_path / 'new.zip', path)
    assert old.is_stale()
    new = cache.get(path)
    assert new is not old and new.n_images == 5 and new.uid != old.uid
    assert old.read(0)  # the old file stays readable through its open descriptor


def test_cache_indexes_once_under_concurrency(tmp_path, monkeypatch):
    path = make_zip(tmp_path / 'a.zip')
    built = []
    original = dataset.ZipImageDataset.__init__

    def counting(self, p):
        built.append(p)
        original(self, p)

    monkeypatch.setattr(dataset.ZipImageDataset, '__init__', counting)
    cache = dataset.DatasetCache()
    results = []
    threads = [threading.Thread(target=lambda: results.append(cache.get(path))) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1 and len({id(r) for r in results}) == 1


def test_many_classes_scale(tmp_path):
    """Class detection must not depend on archive order and must handle many small classes."""
    path = tmp_path / 'a.zip'
    rng = np.random.default_rng(0)
    counts = rng.integers(1, 6, 3000)
    with zipfile.ZipFile(path, 'w') as z:
        for c, n in enumerate(counts):
            for i in range(n):
                z.writestr(f'{c:05d}/{i}.png', b'')
    dset = dataset.ZipImageDataset(str(path))
    assert dset.class_names == [f'{c:05d}' for c in range(3000)]
    assert dset.class_counts.tolist() == counts.tolist()


# ------------------------------------------------------------------------------------------------------------
# Robustness


def test_concurrent_first_requests_sort_a_class_once(tmp_path, monkeypatch):
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        for i in random.Random(0).sample(range(100_000), 3000):
            z.writestr(f'c/img{i}.png', b'')
    dset = dataset.ZipImageDataset(str(path))
    calls = []
    original = dataset._natural_order
    monkeypatch.setattr(dataset, '_natural_order', lambda *args: calls.append(1) or original(*args))

    stop = threading.Event()
    errors = []

    def watch_memory():  # what /stats does while classes are being sorted
        while not stop.is_set():
            try:
                dset.nbytes
            except Exception as e:
                errors.append(e)

    watcher = threading.Thread(target=watch_memory)
    watcher.start()
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: dset.file_names(dset.class_images(0)[:3]), range(8)))
    stop.set()
    watcher.join()
    assert len(calls) == 1 and len({tuple(r) for r in results}) == 1 and errors == []
    assert dset.nbytes > dset.index.nbytes


def test_sizes_need_only_the_start_of_a_file(tmp_path):
    """Headers behind a big metadata block, and formats without a parser of their own, must not make the
    server read whole files just to learn their size."""
    photo = PIL.Image.fromarray(np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8))
    files = {}
    for name, fmt, kwargs in (('exif.jpg', 'JPEG', {'exif': b'Exif\0\0' + bytes(6000), 'quality': 95}), ('icc.jpg', 'JPEG', {'icc_profile': bytes(30_000), 'quality': 95}),
                              ('a.webp', 'WEBP', {'quality': 95}), ('b.tif', 'TIFF', {}), ('c.png', 'PNG', {})):
        out = io.BytesIO()
        photo.save(out, fmt, **kwargs)
        files[name] = out.getvalue()
        assert len(out.getvalue()) > 100_000
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        for i, (name, data) in enumerate(files.items()):
            z.writestr(f'c/{name}', data, compress_type=zipfile.ZIP_DEFLATED if i % 2 else zipfile.ZIP_STORED)

    dset = dataset.ZipImageDataset(str(path))
    read_bytes = []
    original = dset.index._read_compressed
    dset.index._read_compressed = lambda i, limit: read_bytes.append(limit) or original(i, limit)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        assert dset.sizes(dset.class_images(0), pool).tolist() == [[800, 600]] * 5
    assert None not in read_bytes and max(read_bytes) <= 70_000  # never a whole file


def test_transient_read_errors_are_not_remembered(tmp_path, mixed_zip):
    dset = dataset.ZipImageDataset(mixed_zip)
    cats = dset.class_images(dset.class_names.index('cats'))
    original = dset.index.read_prefix

    def failing(*args):
        raise OSError('stale file handle')

    dset.index.read_prefix = failing
    assert dset.sizes(cats).tolist() == [[0, 0]] * 3
    dset.index.read_prefix = original
    assert dset.sizes(cats).tolist() == [[40, 30]] * 3  # asked again, unlike a file that really is no image


def test_cache_drops_deleted_and_broken_archives(tmp_path):
    cache = dataset.DatasetCache()
    path = make_zip(tmp_path / 'a.zip')
    dset = cache.get(path)
    fds = len(os.listdir('/proc/self/fd'))

    os.remove(path)
    with pytest.raises(OSError):
        cache.get(path)
    assert cache.stats()['datasets'] == 0 and cache._opening == {}
    del dset
    assert len(os.listdir('/proc/self/fd')) == fds - 1  # the deleted file is not kept open

    make_zip(path)
    cache.get(path)
    with open(path, 'wb') as f:
        f.write(b'no longer a zip file')
    with pytest.raises(dataset.zipindex.ZipIndexError):
        cache.get(path)
    assert cache.stats()['datasets'] == 0 and cache._opening == {}


def test_class_names_in_legacy_code_page(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, 'w') as z:
        z.writestr('QQQQ/1.png', b'')
        z.writestr('QQQQ/WW.png', b'')
        z.writestr('abc/2.png', b'')
    path = tmp_path / 'a.zip'
    path.write_bytes(inner.getvalue().replace(b'QQQQ', '猫犬'.encode('cp932')).replace(b'WW', '鳥'.encode('cp932')))
    dset = dataset.ZipImageDataset(str(path))
    assert dset.class_names == ['abc', '猫犬'] and dset.class_counts.tolist() == [1, 2]
    assert names_of(dset, '猫犬') == ['1.png', '鳥.png']


def test_dataset_json_cannot_exhaust_memory(tmp_path):
    """A description that claims to be far larger than the archive is refused before anything is allocated."""
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('dataset.json', b'{"a": 1}')
        z.writestr('c/1.png', encode_image(4, 4))
    dset = dataset.ZipImageDataset(str(path))
    dset.index.csize[dset.index.find('dataset.json')] = 8 << 30
    assert 'error' in dset.meta()

import io
import os
import tracemalloc
import zipfile

import numpy as np
import pytest

import lib.zipindex as zipindex


def check_against_zipfile(path: str) -> zipindex.ZipIndex:
    """The index must agree with the standard library on every member."""
    index = zipindex.ZipIndex(path)
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        assert len(index) == len(infos)
        for i, info in enumerate(infos):
            assert index.name(i) == info.filename
            assert int(index.csize[i]) == info.compress_size
            assert int(index.usize[i]) == info.file_size
            assert int(index.method[i]) == info.compress_type
            if not info.is_dir():
                data = z.read(info)
                assert index.read(i) == data
                assert index.read_prefix(i, 10) == data[:10]
                assert index.find(info.filename) == i
    return index


def test_stored_and_deflated(tmp_path):
    path = tmp_path / 'a.zip'
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('a/1.bin', rng.bytes(5000))
        z.writestr('a/2.txt', b'hello ' * 2000, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr('b/', b'')
        z.writestr('b/empty', b'')
        z.writestr('b/ünï/日本語.txt', 'テスト'.encode(), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr('top', b'x')
    index = check_against_zipfile(str(path))
    assert index.find('nope') is None and index.find('a/1') is None  # prefixes are not matches
    assert index.nbytes < 1000


@pytest.mark.parametrize('method', [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA, getattr(zipfile, 'ZIP_ZSTANDARD', zipfile.ZIP_DEFLATED)])
def test_other_compression_methods(tmp_path, method):
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w', compression=method) as z:
        z.writestr('x.txt', b'abc' * 1000)
    check_against_zipfile(str(path))


def test_zip64_extra_fields(tmp_path):
    """Sizes and offsets stored in zip64 extra fields (forced, so no multi-gigabyte file is needed)."""
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(5):
            with z.open(zipfile.ZipInfo(f'd/{i}.bin'), 'w', force_zip64=True) as f:
                f.write(bytes([i]) * (100 + i))
        z.writestr('d/normal.bin', b'n' * 50)
    check_against_zipfile(str(path))


def test_many_entries_need_zip64_end_record(tmp_path):
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(70_000):  # more than fit the 16-bit entry count
            z.writestr(f'{i % 7}/{i}.txt', b'')
    index = zipindex.ZipIndex(str(path))
    assert len(index) == 70_000
    assert index.name(69_999) == '6/69999.txt' and index.name(0) == '0/0.txt'
    assert index.find('3/3.txt') == 3


def test_signature_inside_names_and_comments(tmp_path):
    """Bytes that look like a central header must not confuse the vectorized scan."""
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('PK\x01\x02/fake.txt', b'one')
        info = zipfile.ZipInfo('real.txt')
        info.comment = b'PK\x01\x02 in a comment'
        z.writestr(info, b'two')
        z.comment = b'archive comment with PK\x01\x02 inside'
    check_against_zipfile(str(path))


def test_end_record_signature_inside_archive_comment(tmp_path):
    """The standard library gives up on this archive; the comment length tells the real end record apart."""
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('a.txt', b'alpha')
        z.writestr('b/c.txt', b'gamma')
        z.comment = b'comment PK\x05\x06 with a fake end record'
    index = zipindex.ZipIndex(str(path))
    assert [index.name(i) for i in range(len(index))] == ['a.txt', 'b/c.txt']
    assert [index.read(i) for i in range(len(index))] == [b'alpha', b'gamma']


def test_prepended_data(tmp_path):
    """Self-extracting archives carry data in front; all recorded offsets are shifted."""
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, 'w') as z:
        z.writestr('a.txt', b'alpha')
        z.writestr('b.txt', b'beta' * 100, compress_type=zipfile.ZIP_DEFLATED)
    path = tmp_path / 'sfx.zip'
    path.write_bytes(b'#!/bin/sh\n' * 100 + inner.getvalue())
    index = zipindex.ZipIndex(str(path))
    assert [index.read(i) for i in range(2)] == [b'alpha', b'beta' * 100]


def test_empty_archive(tmp_path):
    path = tmp_path / 'empty.zip'
    zipfile.ZipFile(path, 'w').close()
    assert len(zipindex.ZipIndex(str(path))) == 0


def test_rejects_non_zip_and_truncated(tmp_path):
    bad = tmp_path / 'bad.zip'
    bad.write_bytes(b'definitely not a zip file' * 10)
    with pytest.raises(zipindex.ZipIndexError):
        zipindex.ZipIndex(str(bad))

    good = tmp_path / 'good.zip'
    with zipfile.ZipFile(good, 'w') as z:
        z.writestr('a.txt', b'x' * 1000)
    cut = tmp_path / 'cut.zip'
    cut.write_bytes(good.read_bytes()[:-30])
    with pytest.raises(zipindex.ZipIndexError):
        zipindex.ZipIndex(str(cut))


def test_size_limit_is_checked_before_reading(tmp_path):
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('bomb.bin', b'\0' * 5_000_000)  # tiny on disk, large in memory
    index = zipindex.ZipIndex(str(path))
    assert int(index.csize[0]) < 10_000
    with pytest.raises(zipindex.ZipIndexError):
        index.read(0, max_bytes=1_000_000)
    assert len(index.read(0, max_bytes=5_000_000)) == 5_000_000


def test_file_descriptor_is_released(tmp_path):
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('a.txt', b'x')
    before = len(os.listdir('/proc/self/fd'))
    index = zipindex.ZipIndex(str(path))
    assert len(os.listdir('/proc/self/fd')) == before + 1
    del index
    assert len(os.listdir('/proc/self/fd')) == before
    with pytest.raises(zipindex.ZipIndexError):  # a failed open must not leak either
        (tmp_path / 'bad.zip').write_bytes(b'x' * 100)
        zipindex.ZipIndex(str(tmp_path / 'bad.zip'))
    assert len(os.listdir('/proc/self/fd')) == before


def peak_memory(func) -> tuple[object, int]:
    tracemalloc.start()
    try:
        try:
            result = func()
        except Exception as e:
            result = e
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize('method', [zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA, getattr(zipfile, 'ZIP_ZSTANDARD', zipfile.ZIP_DEFLATED)])
def test_decompression_is_bounded_for_every_method(tmp_path, method):
    """A few kilobytes that inflate to 60 MB: neither a prefix read nor a lying size may inflate them."""
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w', compression=method) as z:
        z.writestr('bomb.png', b'\0' * 60_000_000)
    index = zipindex.ZipIndex(str(path))
    assert int(index.csize[0]) < 100_000

    slack = 12_000_000 if method == zipfile.ZIP_LZMA else 4_000_000  # LZMA needs its dictionary (8 MB here)
    prefix, peak = peak_memory(lambda: index.read_prefix(0, 2048, max_bytes=1 << 20))
    assert prefix == b'\0' * 2048 and peak < slack

    error, peak = peak_memory(lambda: index.read(0, max_bytes=10_000_000))  # honest size, over the limit
    assert isinstance(error, zipindex.ZipIndexError) and peak < 1_000_000

    index.usize[0] = 1000  # the archive lies about the size: stop right there instead of inflating everything
    error, peak = peak_memory(lambda: index.read(0, max_bytes=10_000_000))
    assert isinstance(error, zipindex.ZipIndexError) and 'size mismatch' in str(error) and peak < slack


def test_member_claiming_to_be_larger_than_the_archive(tmp_path):
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('dataset.json', b'{}')
        z.writestr('c/1.png', b'x' * 1000)
    index = zipindex.ZipIndex(str(path))
    index.csize[0] = 4 << 30
    error, peak = peak_memory(lambda: index.read(0))
    assert isinstance(error, zipindex.ZipIndexError) and peak < 1_000_000  # no 4 GiB buffer is allocated first


def test_trailing_bytes_after_the_end_record(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, 'w') as z:
        z.writestr('c/a.png', b'alpha')
    for extra in (b'\n', b'\0' * 512, b'signed by some tool ' * 20):
        path = tmp_path / 'a.zip'
        path.write_bytes(inner.getvalue() + extra)
        index = zipindex.ZipIndex(str(path))
        assert [index.name(i) for i in range(len(index))] == ['c/a.png'] and index.read(0) == b'alpha'


def test_damaged_central_directory_is_not_a_smaller_archive(tmp_path):
    good = tmp_path / 'good.zip'
    with zipfile.ZipFile(good, 'w') as z:
        for i in range(10):
            z.writestr(f'c/{i}.png', b'x' * 10)
    data = bytearray(good.read_bytes())
    headers = [i for i in range(len(data)) if data[i:i + 4] == b'PK\x01\x02']
    assert len(headers) == 10
    for damaged in (headers[5], headers[0], headers[9]):
        bad = bytearray(data)
        bad[damaged] = ord('X')
        path = tmp_path / 'bad.zip'
        path.write_bytes(bad)
        with pytest.raises(zipindex.ZipIndexError):
            zipindex.ZipIndex(str(path))
    # A name length that points past the directory
    bad = bytearray(data)
    bad[headers[9] + 28:headers[9] + 30] = b'\xff\xff'
    (tmp_path / 'bad.zip').write_bytes(bad)
    with pytest.raises(zipindex.ZipIndexError):
        zipindex.ZipIndex(str(tmp_path / 'bad.zip'))


def test_last_member_of_a_name_wins(tmp_path):
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('dataset.json', b'{"version": 1}')
        z.writestr('sub/dataset.json', b'{"version": 0}')
    with pytest.warns(UserWarning):
        with zipfile.ZipFile(path, 'a') as z:
            z.writestr('dataset.json', b'{"version": 2}')  # how zip tools "replace" a file
    index = zipindex.ZipIndex(str(path))
    assert index.read(index.find('dataset.json')) == b'{"version": 2}'
    assert index.read(index.find('sub/dataset.json')) == b'{"version": 0}'
    assert index.find('json') is None and index.find('ataset.json') is None


def test_names_in_legacy_code_pages(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, 'w') as z:
        z.writestr('QQQQ/1.png', b'x')  # placeholder with the byte length of the CP932 name
        z.writestr('日本語/2.png', b'y')  # UTF-8, flagged
    path = tmp_path / 'a.zip'
    path.write_bytes(inner.getvalue().replace(b'QQQQ', '猫犬'.encode('cp932')))  # what Windows Explorer writes
    index = zipindex.ZipIndex(str(path))
    assert [index.name(i) for i in range(2)] == ['猫犬/1.png', '日本語/2.png']
    assert zipindex.decode_name(b'caf\x82') == 'caf\u00e9'  # neither UTF-8 nor CP932: the specification's CP437


def test_lzma_dictionary_size_is_capped(tmp_path):
    """The decoder allocates whatever dictionary a member declares, so absurd declarations are refused."""
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_LZMA) as z:
        z.writestr('c/1.png', b'x' * 1000)
    index = zipindex.ZipIndex(str(path))
    assert index.read(0) == b'x' * 1000
    data = bytearray(path.read_bytes())
    start = data.index(b'c/1.png') + len(b'c/1.png')  # version (2), properties size (2), lc/lp/pb (1), dictionary size (4)
    data[start + 5:start + 9] = (0xFFFFFFFF).to_bytes(4, 'little')
    path.write_bytes(data)
    index = zipindex.ZipIndex(str(path))
    error, peak = peak_memory(lambda: index.read(0))
    assert isinstance(error, zipindex.ZipIndexError) and 'dictionary' in str(error) and peak < 1_000_000

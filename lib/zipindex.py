"""Compact, thread-safe, read-only index of a zip archive.

`zipfile.ZipFile` keeps one Python object per archive member, which costs several hundred bytes per entry and
seconds of parsing for datasets with millions of images. This module parses the central directory with numpy
instead and keeps everything in a handful of flat arrays (roughly 60 bytes per entry including the name).

Reads go through `os.pread` on a shared file descriptor, so any number of threads can read concurrently
without a lock and without sharing a file position.
"""

from __future__ import annotations

import bz2
import lzma
import os
import struct
import zlib

import numpy as np

# ------------------------------------------------------------------------------------------------------------
# Zip format constants

_SIG_CDH = b'PK\x01\x02'  # central directory file header
_SIG_LFH = b'PK\x03\x04'  # local file header
_SIG_EOCD = b'PK\x05\x06'  # end of central directory
_SIG_EOCD64 = b'PK\x06\x06'  # zip64 end of central directory
_SIG_EOCD64_LOC = b'PK\x06\x07'  # zip64 end of central directory locator

_EOCD = struct.Struct('<4s4H2LH')
_EOCD64 = struct.Struct('<4sQ2H2L4Q')
_EOCD64_LOC = struct.Struct('<4sLQL')
_LFH = struct.Struct('<4s5H3L2H')

_CDH = np.dtype([
    ('sig', '<u4'), ('ver_made', '<u2'), ('ver_need', '<u2'), ('flags', '<u2'), ('method', '<u2'),
    ('time', '<u2'), ('date', '<u2'), ('crc', '<u4'), ('csize', '<u4'), ('usize', '<u4'),
    ('n', '<u2'), ('m', '<u2'), ('k', '<u2'), ('disk', '<u2'), ('iattr', '<u2'), ('eattr', '<u4'), ('off', '<u4'),
])
assert _CDH.itemsize == 46

_M32 = 0xFFFFFFFF
_FLAG_ENCRYPTED = 0x0001
_FLAG_UTF8 = 0x0800

METHOD_STORED = 0
METHOD_DEFLATED = 8
METHOD_BZIP2 = 12
METHOD_LZMA = 14
METHOD_ZSTD = 93

_MAX_CD_BYTES = 2**32  # refuse absurd central directories instead of trying to allocate them
_PREAD_MAX = 1 << 30  # a single pread() is capped at ~2 GiB by the kernel
_LOCAL_SLACK = 96  # the extra field of a local header is often a little longer than the central one
_NAME_CHUNK = 1 << 16  # entries per chunk when collecting names (bounds temporary memory)
_MAX_LZMA_DICT = 64 << 20  # the decoder allocates the dictionary a member declares; 64 MiB is 7-Zip's "ultra"


class ZipIndexError(Exception):
    """The archive is malformed or uses a feature that is not supported."""


def _pread_full(fd: int, size: int, offset: int) -> bytes:
    """`os.pread` that keeps reading until `size` bytes arrived or the file ended."""
    data = os.pread(fd, min(size, _PREAD_MAX), offset)
    if len(data) == size or not data:
        return data

    parts = [data]
    got = len(data)
    while got < size:
        chunk = os.pread(fd, min(size - got, _PREAD_MAX), offset + got)
        if not chunk:
            break
        parts.append(chunk)
        got += len(chunk)
    return b''.join(parts)


# ------------------------------------------------------------------------------------------------------------
# Central directory parsing


def _find_end_record(tail: bytes) -> tuple[int, tuple] | None:
    """Position and fields of the end-of-central-directory record inside the last bytes of the file."""
    # The last signature whose comment reaches exactly the end of the file wins. Only if there is none (some
    # tools append bytes to an archive) the last one whose record fits at all is taken.
    for exact in (True, False):
        pos = len(tail)
        while True:
            pos = tail.rfind(_SIG_EOCD, 0, pos)
            if pos < 0:
                break
            if pos + _EOCD.size <= len(tail):
                rec = _EOCD.unpack_from(tail, pos)
                end = pos + _EOCD.size + rec[7]
                if end == len(tail) or (not exact and end < len(tail)):
                    return pos, rec
    return None


def _locate_central_directory(fd: int, file_size: int) -> tuple[int, int, int, int, int]:
    """Return `(absolute offset, size, shift, entry count, bits of the entry count)` of the central directory.

    `shift` is the number of bytes prepended to the archive; it has to be added to every recorded offset.
    Without zip64 records the entry count is only known modulo 2^16.
    """
    tail_size = min(file_size, _EOCD.size + 0xFFFF + 4096)
    tail = _pread_full(fd, tail_size, file_size - tail_size)

    found = _find_end_record(tail)
    if found is None:
        raise ZipIndexError('not a zip file (end of central directory not found)')
    pos, eocd = found

    eocd_pos = file_size - tail_size + pos
    cd_size, cd_off = eocd[5], eocd[6]
    count, count_bits = eocd[4], 16
    record_pos = eocd_pos

    # Zip64: a locator sits right in front of the EOCD and the zip64 EOCD right in front of the locator
    loc_pos = eocd_pos - _EOCD64_LOC.size
    if loc_pos >= 0:
        loc = _pread_full(fd, _EOCD64_LOC.size, loc_pos)
        if loc[:4] == _SIG_EOCD64_LOC:
            _, _, rel_off, _ = _EOCD64_LOC.unpack(loc)
            rec64 = b''
            for cand in (loc_pos - _EOCD64.size, rel_off):  # adjacent record first, recorded offset second
                if 0 <= cand <= file_size - _EOCD64.size:
                    rec64 = _pread_full(fd, _EOCD64.size, cand)
                    if rec64[:4] == _SIG_EOCD64:
                        record_pos = cand
                        break
            if rec64[:4] != _SIG_EOCD64:
                raise ZipIndexError('corrupt zip64 end of central directory')
            fields = _EOCD64.unpack(rec64)
            cd_size, cd_off, count, count_bits = fields[8], fields[9], fields[7], 64

    if cd_size == _M32 or cd_off == _M32:
        raise ZipIndexError('zip64 archive without a zip64 end of central directory record')

    # Data prepended to the archive (e.g. a self-extractor) shifts every recorded offset by `concat`
    concat = record_pos - cd_size - cd_off
    if concat < 0:
        raise ZipIndexError('corrupt zip file (central directory overlaps its end record)')
    if cd_size > _MAX_CD_BYTES:
        raise ZipIndexError(f'central directory too large ({cd_size} bytes)')

    return cd_off + concat, cd_size, concat, count, count_bits


def _signature_positions(buf: np.ndarray) -> np.ndarray:
    """Sorted positions of every central-header signature in `buf` (uint8)."""
    sig = np.uint32(int.from_bytes(_SIG_CDH, 'little'))
    found = []
    for phase in range(4):
        n_words = (len(buf) - phase) // 4
        if n_words <= 0:
            continue
        words = buf[phase:phase + 4 * n_words].view('<u4')
        found.append(np.flatnonzero(words == sig).astype(np.int64) * 4 + phase)
    if not found:
        return np.zeros(0, np.int64)
    pos = np.concatenate(found)
    pos.sort()
    return pos


def _u16(buf: np.ndarray, pos: np.ndarray) -> np.ndarray:
    return buf[pos].astype(np.int64) | (buf[pos + 1].astype(np.int64) << 8)


def _walk_headers(cd: bytes) -> np.ndarray:
    """Sequential (slow but always correct) discovery of the header positions."""
    starts = []
    pos = 0
    unpack = struct.Struct('<3H').unpack_from
    end = len(cd)
    while pos + 46 <= end and cd[pos:pos + 4] == _SIG_CDH:
        n, m, k = unpack(cd, pos + 28)
        if pos + 46 + n + m + k > end:
            break
        starts.append(pos)
        pos += 46 + n + m + k
    return np.asarray(starts, np.int64)


def _header_starts(cd: bytes, buf: np.ndarray) -> np.ndarray:
    """Positions of all central headers. Vectorized, with a sequential fallback for unusual archives."""
    cand = _signature_positions(buf)
    cand = cand[cand + 46 <= len(buf)]
    if len(cand) and cand[0] == 0:
        ends = cand + 46 + _u16(buf, cand + 28) + _u16(buf, cand + 30) + _u16(buf, cand + 32)
        if np.array_equal(ends[:-1], cand[1:]) and ends[-1] <= len(buf):
            return cand
    # A signature-like byte sequence inside a name / extra field / comment broke the chain
    return _walk_headers(cd)


def _resolve_zip64(cd: bytes, buf: np.ndarray, starts: np.ndarray, hdr: np.ndarray, usize: np.ndarray, csize: np.ndarray, off: np.ndarray) -> None:
    """Replace 0xFFFFFFFF placeholders by the 64-bit values stored in the zip64 extra field (in place)."""
    f_u, f_c, f_o = usize == _M32, csize == _M32, off == _M32
    need = np.flatnonzero(f_u | f_c | f_o)
    if len(need) == 0:
        return

    ext = starts[need] + 46 + hdr['n'][need].astype(np.int64)
    ext_len = hdr['m'][need].astype(np.int64)
    f_u, f_c, f_o = f_u[need], f_c[need], f_o[need]
    n_fields = f_u.astype(np.int64) + f_c + f_o

    # Fast path: the zip64 record is the first extra record (what virtually every writer produces)
    fast = ext_len >= 4 + 8 * n_fields
    safe_ext = np.where(fast, ext, 0)
    fast &= (_u16(buf, safe_ext) == 0x0001) & (_u16(buf, safe_ext + 2) >= 8 * n_fields)

    if fast.any():
        win8 = np.lib.stride_tricks.sliding_window_view(buf, 8)
        p = ext[fast] + 4
        for flagged, target in ((f_u[fast], usize), (f_c[fast], csize), (f_o[fast], off)):
            vals = win8[p[flagged]].view('<u8')[:, 0].astype(np.int64)
            target[need[fast][flagged]] = vals
            p = p + 8 * flagged

    # Slow path: scan the extra records one by one
    data = cd
    for j in np.flatnonzero(~fast):
        i = int(need[j])
        pos, end = int(ext[j]), int(ext[j] + ext_len[j])
        payload = None
        while pos + 4 <= end:
            tag, size = struct.unpack_from('<2H', data, pos)
            if tag == 0x0001:
                payload = data[pos + 4:pos + 4 + size]
                break
            pos += 4 + size
        want = 8 * int(n_fields[j])
        if payload is None or len(payload) < want:
            raise ZipIndexError('corrupt zip64 extra field')
        vals = iter(struct.unpack_from(f'<{want // 8}Q', payload))
        if f_u[j]:
            usize[i] = next(vals)
        if f_c[j]:
            csize[i] = next(vals)
        if f_o[j]:
            off[i] = next(vals)


def _collect_names(buf: np.ndarray, src: np.ndarray, name_off: np.ndarray) -> bytes:
    """Concatenate all entry names into one blob (`name_off` holds the N + 1 boundaries)."""
    out = np.empty(int(name_off[-1]), np.uint8)
    n = len(src)
    for a in range(0, n, _NAME_CHUNK):
        b = min(a + _NAME_CHUNK, n)
        t0, t1 = int(name_off[a]), int(name_off[b])
        idx = np.arange(t0, t1, dtype=np.int64)
        idx += np.repeat(src[a:b] - name_off[a:b], name_off[a + 1:b + 1] - name_off[a:b])
        out[t0:t1] = buf[idx]
    return out.tobytes()


def decode_name(raw: bytes) -> str:
    """Member name as text. UTF-8 is what current tools write; archives made by Windows Explorer on a Japanese
    system use CP932; the code page of the original specification (CP437) decodes anything."""
    for encoding in ('utf-8', 'cp932'):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode('cp437')


# ------------------------------------------------------------------------------------------------------------
# Decompression


def _inflate(method: int, data: bytes, limit: int) -> bytes:
    """At most `limit` bytes of the decompressed `data`.

    The output is bounded by the caller for every method: a few hundred bytes of bzip2 can expand to hundreds
    of megabytes, so "decompress, then check the size" is not an option.
    """
    limit = max(limit, 1)  # 0 would mean "unlimited" for some of the decompressors
    try:
        if method == METHOD_DEFLATED:
            return zlib.decompressobj(-15).decompress(data, limit)
        if method == METHOD_BZIP2:
            return bz2.BZ2Decompressor().decompress(data, limit)
        if method == METHOD_LZMA:
            # 2 bytes version, 2 bytes properties size, properties (lc/lp/pb byte + dictionary size), raw stream
            psize = struct.unpack_from('<H', data, 2)[0]
            props = data[4:4 + psize]
            d, lc = divmod(props[0], 9)
            pb, lp = divmod(d, 5)
            dict_size = struct.unpack_from('<L', props, 1)[0]
            if dict_size > _MAX_LZMA_DICT:
                raise ZipIndexError(f'LZMA dictionary of {dict_size} bytes is not supported')
            spec = {'id': lzma.FILTER_LZMA1, 'lc': lc, 'lp': lp, 'pb': pb, 'dict_size': dict_size}
            return lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[spec]).decompress(data[4 + psize:], limit)
        if method == METHOD_ZSTD:
            try:
                from compression import zstd
            except ImportError:
                raise ZipIndexError('zstd-compressed members need Python 3.14 or newer') from None
            return zstd.ZstdDecompressor().decompress(data, limit)
    except ZipIndexError:
        raise
    except Exception as e:
        raise ZipIndexError(f'corrupt compressed data ({type(e).__name__}: {e})') from e
    raise ZipIndexError(f'unsupported compression method {method}')


# ------------------------------------------------------------------------------------------------------------
# Public API


class ZipIndex:
    """Index of all members of a zip archive plus lock-free random access to their contents.

    Attributes
    ----------
    names : bytes
        All member names concatenated; member `i` occupies `names[name_off[i]:name_off[i + 1]]`.
    name_off : np.ndarray
        `int64[n + 1]` boundaries into `names`.
    csize, usize : np.ndarray
        `int64[n]` compressed / uncompressed sizes.
    method : np.ndarray
        `uint8[n]` compression methods (255 = a method id that does not fit, never readable).
    """

    def __init__(self, path: str):
        self.path = path
        self._fd = os.open(path, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))
        try:
            st = os.fstat(self._fd)
            self.file_size: int = st.st_size
            self.signature: tuple[int, int, int] = (st.st_size, st.st_mtime_ns, st.st_ino)
            try:
                self._parse()
            except (IndexError, ValueError, struct.error, MemoryError) as e:
                raise ZipIndexError(f'corrupt zip file ({type(e).__name__}: {e})') from e
        except BaseException:
            self.close()
            raise

    def _parse(self) -> None:
        cd_pos, cd_size, concat, count, count_bits = _locate_central_directory(self._fd, self.file_size)
        cd = _pread_full(self._fd, cd_size, cd_pos)
        if len(cd) != cd_size:
            raise ZipIndexError('truncated central directory')
        buf = np.frombuffer(cd, np.uint8)

        if len(buf) < 46:
            starts = np.zeros(0, np.int64)
            hdr = np.zeros(0, _CDH)
        else:
            starts = _header_starts(cd, buf)
            hdr = np.lib.stride_tricks.sliding_window_view(buf, 46)[starts].view(_CDH)[:, 0]

        # A directory that stops making sense half-way must not pass as a smaller archive
        if len(starts) % (1 << count_bits) != count:
            raise ZipIndexError(f'corrupt central directory ({len(starts)} entries are readable, the archive records {count})')

        usize = hdr['usize'].astype(np.int64)
        csize = hdr['csize'].astype(np.int64)
        off = hdr['off'].astype(np.int64)
        _resolve_zip64(cd, buf, starts, hdr, usize, csize, off)

        name_len = hdr['n'].astype(np.int64)
        name_off = np.zeros(len(starts) + 1, np.int64)
        np.cumsum(name_len, out=name_off[1:])

        self.n: int = len(starts)
        self.names: bytes = _collect_names(buf, starts + 46, name_off)
        self.name_off = name_off
        self.csize = csize
        self.usize = usize
        self.method = np.minimum(hdr['method'], 255).astype(np.uint8)
        self._hdr_off = off + concat
        self._flags = hdr['flags'].copy()
        self._ascii = self.names.isascii()

        if self.n and (int(self._hdr_off.max()) >= self.file_size or int(self._hdr_off.min()) < 0):
            raise ZipIndexError('corrupt zip file (member offset outside of the archive)')

    # --------------------------------------------------------------------------------------------------------

    def close(self) -> None:
        fd, self._fd = getattr(self, '_fd', -1), -1
        if fd >= 0:
            os.close(fd)

    def __del__(self):
        self.close()

    def __len__(self) -> int:
        return self.n

    @property
    def nbytes(self) -> int:
        """Memory held by the index."""
        arrays = (self.name_off, self.csize, self.usize, self.method, self._hdr_off, self._flags)
        return len(self.names) + sum(a.nbytes for a in arrays)

    def name(self, i: int) -> str:
        raw = self.names[self.name_off[i]:self.name_off[i + 1]]
        return raw.decode('ascii') if self._ascii else decode_name(raw)

    def find(self, name: str) -> int | None:
        """Entry id of the member called `name`, or None. Of several members with that name the last one
        counts (appending a new version of a file is how zip tools "replace" it)."""
        needle = name.encode('utf-8')
        end = len(self.names)
        while True:
            pos = self.names.rfind(needle, 0, end)
            if pos < 0:
                return None
            i = int(np.searchsorted(self.name_off, pos, side='right')) - 1
            if self.name_off[i] == pos and self.name_off[i + 1] == pos + len(needle):
                return i
            end = pos + len(needle) - 1

    # --------------------------------------------------------------------------------------------------------
    # Reading

    def _read_compressed(self, i: int, limit: int | None) -> bytes:
        """Raw (still compressed) bytes of member `i`; at most `limit` bytes if given."""
        if self._flags[i] & _FLAG_ENCRYPTED:
            raise ZipIndexError('encrypted members are not supported')

        csize = int(self.csize[i])
        want = csize if limit is None else min(csize, limit)
        hdr_off = int(self._hdr_off[i])
        name_len = int(self.name_off[i + 1] - self.name_off[i])
        if want > self.file_size - hdr_off:  # checked before any buffer of that size is allocated
            raise ZipIndexError(f'corrupt zip file ({self.name(i)!r} claims to be larger than the archive)')

        # One pread usually covers the local header and the payload
        head = _pread_full(self._fd, _LFH.size + name_len + _LOCAL_SLACK + want, hdr_off)
        if len(head) < _LFH.size or head[:4] != _SIG_LFH:
            raise ZipIndexError(f'corrupt zip file (bad local header for {self.name(i)!r})')
        fields = _LFH.unpack_from(head)
        data_start = _LFH.size + fields[9] + fields[10]

        data = head[data_start:data_start + want]
        if len(data) < want:
            data += _pread_full(self._fd, want - len(data), hdr_off + data_start + len(data))
        if len(data) < want:
            raise ZipIndexError(f'truncated zip member {self.name(i)!r}')
        return data

    def read(self, i: int, max_bytes: int | None = None) -> bytes:
        """Uncompressed contents of member `i`.

        `max_bytes` rejects members whose compressed or uncompressed size exceeds it *before* reading anything,
        so a huge or malicious member can never be pulled into memory by accident. Whatever the archive
        claims, decompression stops one byte after the recorded size.
        """
        usize = int(self.usize[i])
        if max_bytes is not None and max(usize, int(self.csize[i])) > max_bytes:
            raise ZipIndexError(f'{self.name(i)!r} is too large ({max(usize, int(self.csize[i]))} bytes)')

        data = self._read_compressed(i, None)
        method = int(self.method[i])
        if method == METHOD_STORED:
            return data
        out = _inflate(method, data, usize + 1)
        if len(out) != usize:
            raise ZipIndexError(f'corrupt zip member {self.name(i)!r} (size mismatch)')
        return out

    def read_prefix(self, i: int, n: int, max_bytes: int | None = None) -> bytes:
        """The first (up to) `n` uncompressed bytes of member `i`, reading as little as possible.

        Never produces more than `n` bytes. `max_bytes` bounds the compressed data that may be read for the
        methods that cannot be decoded from a short prefix.
        """
        method = int(self.method[i])
        if method == METHOD_STORED:
            return self._read_compressed(i, n)
        if method == METHOD_DEFLATED:
            # Deflate never expands by more than ~1032x, usually far less; fetch a generous prefix
            return _inflate(method, self._read_compressed(i, n + 4096), n)
        if max_bytes is not None and int(self.csize[i]) > max_bytes:
            raise ZipIndexError(f'{self.name(i)!r} is too large ({int(self.csize[i])} bytes)')
        return _inflate(method, self._read_compressed(i, None), n)

    def advise_willneed(self, ids: np.ndarray, max_span: int = 256 << 20) -> None:
        """Ask the kernel to start reading the byte range covering members `ids` (helps on cold, slow disks)."""
        if len(ids) == 0 or not hasattr(os, 'posix_fadvise'):
            return
        start = int(self._hdr_off[ids].min())
        end = int((self._hdr_off[ids] + self.csize[ids]).max()) + 4096
        if end - start <= max_span:
            try:
                os.posix_fadvise(self._fd, start, end - start, os.POSIX_FADV_WILLNEED)
            except OSError:
                pass

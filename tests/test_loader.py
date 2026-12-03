import dataclasses
import io
import os
import threading
import time
import zipfile

import httpx
import numpy as np
import PIL.Image
import pytest

import lib.client as client
import lib.cmap as cmap
import lib.loader as loader
import lib.schema as schema
from helpers import encode_image


def decode(data: bytes) -> np.ndarray:
    with PIL.Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert('RGB'))


class Session:
    """A viewer without a window: one shared state and one pane."""

    def __init__(self, host: str, **kwargs):
        self.client = client.DatasetClient(host)
        self.shared = loader.Shared(self.client, **kwargs)
        self.loader = loader.PageLoader(self.shared)

    def open(self, path: str) -> client.DatasetInfo:
        self.shared.catalog.fetch(path)
        deadline = time.monotonic() + 20
        while self.shared.catalog.peek(path) is None:
            assert self.shared.catalog.error(path) is None, self.shared.catalog.error(path)
            assert time.monotonic() < deadline
            time.sleep(0.002)
        return self.shared.catalog.peek(path)

    def spec(self, path: str, class_name: str | None = None, **kwargs) -> loader.PageSpec:
        info = self.open(path)
        if class_name is not None:
            kwargs['class_idx'] = info.class_index[class_name]
        return loader.PageSpec(dset=path, uid=info.uid, **kwargs)

    def idle(self, timeout: float = 20) -> None:
        deadline = time.monotonic() + timeout
        while self.loader.busy:
            assert time.monotonic() < deadline, 'the loader did not finish'
            time.sleep(0.002)

    def show(self, spec: loader.PageSpec) -> loader.Page:
        """Request a page and wait until the loader has nothing left to do (including prefetching)."""
        self.loader.request(spec)
        self.idle()
        assert self.loader.error is None, self.loader.error
        page = self.loader.page
        assert page is not None and page.spec == spec and page.done
        return page


@pytest.fixture
def session(live_server):
    return Session(live_server, prefetch=False)


# ------------------------------------------------------------------------------------------------------------
# Pure helpers


@pytest.mark.parametrize('cols,rows', [(1, 1), (1, 7), (7, 1), (8, 8), (16, 16), (3, 11), (64, 64)])
def test_lds_order_is_a_permutation(cols, rows):
    order = loader.lds_order(cols, rows)
    assert sorted(order) == list(range(cols * rows))


def test_lds_order_spreads_over_the_grid():
    order = loader.lds_order(16, 16)[:16]  # the first 1/16 of the tiles ...
    quadrants = {(k % 16 >= 8, k // 16 >= 8) for k in order}
    assert len(quadrants) == 4  # ... already touch every quadrant
    assert len({k // 16 for k in order}) >= 8


def test_fit_max_side():
    sizes = [(1000, 500), (400, 800)]
    assert loader.fit_max_side(sizes, 2, 2, max_canvas_side=4096) == 0  # 2000 x 1600 fits
    assert loader.fit_max_side(sizes, 4, 2, max_canvas_side=2000) == 500  # 4000 wide: halve
    assert loader.fit_max_side(sizes, 2, 4, max_canvas_side=1600) == 400  # 3200 high: the tall image decides
    # Pixel limit: at 500 the cells are 500 x 500 (the tall image is 250 x 500), which is still too much
    assert loader.fit_max_side(sizes, 2, 2, max_canvas_side=10**6, max_canvas_pixels=800_000) == 447  # 894 x 894
    assert loader.fit_max_side([], 8, 8, max_canvas_side=16) == 0
    assert loader.fit_max_side([(0, 0)], 8, 8, max_canvas_side=16) == 0  # unreadable images take no room
    assert loader.fit_max_side(sizes, 64, 64, max_canvas_side=64) == 1  # never zero, which would mean "original"
    # An explicit limit is kept if it fits and lowered if it does not
    assert loader.fit_max_side(sizes, 4, 2, max_canvas_side=2000, limit=256) == 256
    assert loader.fit_max_side(sizes, 4, 2, max_canvas_side=2000, limit=800) == 500


@pytest.mark.parametrize('seed', range(30))
def test_fit_is_the_largest_that_fits(seed):
    """Against brute force, with mixed sizes where the widest image is not the one with the longest side."""
    rng = np.random.default_rng(seed)
    sizes = [(int(w), int(h)) for w, h in rng.integers(1, 400, (int(rng.integers(1, 6)), 2))]
    cols, rows = int(rng.integers(1, 17)), int(rng.integers(1, 17))
    side, pixels = int(rng.integers(64, 2000)), int(rng.integers(64 * 64, 2000 * 2000))
    limit = int(rng.choice([0, 0, 64, 128, 300]))

    def fits(max_side):
        page = loader.Page(loader.PageSpec(dset='x', uid='u', rows=rows, cols=cols), [loader.Item(i, '', w, h) for i, (w, h) in enumerate(sizes)], 1, max_side)
        width, height = page.canvas_size
        return width <= side and height <= side and width * height <= pixels

    fit = loader.fit_max_side(sizes, cols, rows, side, pixels, limit=limit)
    if fits(limit):
        assert fit == limit
    else:
        top = limit or max(max(s) for s in sizes)
        assert fit == max((m for m in range(1, top) if fits(m)), default=1)


def test_compose_canvas_centers_tiles():
    spec = loader.PageSpec(dset='x', uid='u', rows=1, cols=2)
    page = loader.Page(spec, [loader.Item(0, 'a', 4, 2), loader.Item(1, 'b', 2, 4)], total=2, max_side=0)
    assert (page.cell_w, page.cell_h, page.canvas_size) == (4, 4, (8, 4))
    page._settle(0, np.full((2, 4, 3), 10, np.uint8))
    page._settle(1, np.full((4, 2, 3), 20, np.uint8))
    assert page.cell_origin(0) == (0, 1) and page.cell_origin(1) == (5, 0)
    canvas = loader.compose_canvas(page)
    assert canvas.shape == (4, 8, 3)
    assert (canvas[1:3, 0:4] == 10).all() and (canvas[:, 5:7] == 20).all()
    assert int(canvas.sum()) == 10 * 24 + 20 * 24  # everything else is black
    assert list(page.fresh) == [0, 1] and page.progress == 1.0


def test_page_ignores_duplicates_and_crops_oversized_tiles():
    spec = loader.PageSpec(dset='x', uid='u', rows=1, cols=1)
    page = loader.Page(spec, [loader.Item(0, 'a', 4, 4)], total=1, max_side=0)
    page._settle(0, np.ones((9, 9, 3), np.uint8))  # the file was larger than its header said
    page._settle(0, np.zeros((4, 4, 3), np.uint8))  # a second delivery of the same cell is dropped
    assert page.tiles[0].shape == (4, 4, 3) and page.tiles[0].all() and list(page.fresh) == [0]


# ------------------------------------------------------------------------------------------------------------
# Against the real server


def test_tiles_are_the_decoded_images(session, mixed_zip):
    page = session.show(session.spec(mixed_zip, 'cats', rows=2, cols=2))
    assert [it.name for it in page.items] == ['img1.png', 'img2.png', 'img10.png']
    assert (page.total, page.n_pages, page.cell_w, page.cell_h, page.canvas_size) == (3, 1, 40, 30, (80, 60))
    with zipfile.ZipFile(mixed_zip) as z:
        for tile, item in zip(page.tiles, page.items):
            assert np.array_equal(tile, decode(z.read(f'cats/{item.name}')))
            assert not tile.flags.writeable
    assert page.errors == {} and page.n_fetched == 3 and page.progress == 1.0
    assert sorted(page.fresh) == [0, 1, 2]


def test_images_of_different_sizes_share_a_grid(session, mixed_zip):
    page = session.show(session.spec(mixed_zip, 'dogs', rows=1, cols=3))
    assert [t.shape[:2] for t in page.tiles] == [(48, 64), (64, 48), (20, 20)]
    assert (page.cell_w, page.cell_h) == (64, 64)
    assert [page.cell_origin(k) for k in range(3)] == [(0, 8), (64 + 8, 0), (128 + 22, 22)]


def test_broken_image_is_reported_not_fatal(session, mixed_zip):
    page = session.show(session.spec(mixed_zip, 'broken', rows=1, cols=2))
    assert list(page.errors) == [0] and 'cannot decode' in page.errors[0]
    assert page.tiles[0] is None and page.tiles[1].shape == (8, 8, 3)
    assert page.progress == 1.0
    assert loader.compose_canvas(page).shape == (8, 16, 3)


def test_overview(session, mixed_zip):
    page = session.show(session.spec(mixed_zip, view='overview', rows=2, cols=3))
    assert [it.name for it in page.items] == ['root.png', 'broken/bad.png', 'cats/img1.png', 'dogs/a.jpg', 'nested/deep/x.png']
    assert page.total == 5 and len(page.tiles) == 5 and list(page.errors) == [1]


def test_pages_and_cursor(session, tmp_path):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(10):
            z.writestr(f'c/{i}.png', encode_image(8, 8, seed=i))
    first = session.show(session.spec(path, rows=2, cols=2, cursor=0))
    last = session.show(session.spec(path, rows=2, cols=2, cursor=2))
    assert first.n_pages == 3 and [it.name for it in first.items] == ['0.png', '1.png', '2.png', '3.png']
    assert [it.name for it in last.items] == ['8.png', '9.png'] and len(last.tiles) == 2
    beyond = session.show(session.spec(path, rows=2, cols=2, cursor=7))
    assert beyond.items == [] and beyond.progress == 1.0


def test_revisits_come_from_the_cache(session, mixed_zip):
    cats = session.spec(mixed_zip, 'cats', rows=2, cols=2)
    dogs = session.spec(mixed_zip, 'dogs', rows=2, cols=2)
    assert session.show(cats).n_fetched == 3
    assert session.show(dogs).n_fetched == 3
    received = session.client.bytes_received
    again = session.show(cats)
    assert again.n_fetched == 0 and session.client.bytes_received == received  # not a single request
    assert all(t is not None for t in again.tiles)
    # Another grid shape shows the same images: still nothing to fetch
    assert session.show(session.spec(mixed_zip, 'cats', rows=1, cols=3)).n_fetched == 0


def test_color_map_is_applied_on_top_of_the_cache(session, mixed_zip):
    plain = session.show(session.spec(mixed_zip, 'cats', rows=2, cols=2))
    mapped = session.show(session.spec(mixed_zip, 'cats', rows=2, cols=2, cmap='viridis'))
    assert mapped.n_fetched == 0  # the decoded image is cached, the colour map is not
    for a, b in zip(plain.tiles, mapped.tiles):
        assert np.array_equal(b, cmap.apply_color_map_u8(a, 'viridis'))
    assert np.array_equal(session.show(plain.spec).tiles[0], plain.tiles[0])


def test_thumbnails(session, big_zip):
    page = session.show(session.spec(big_zip, 'photos', rows=2, cols=3, max_side=120))
    assert page.max_side == 120
    assert [(it.width, it.height) for it in page.items[:2]] == [(1200, 800), (1200, 840)]  # as stored
    assert page.sizes[:2] == [(120, 80), (120, 84)]  # as shown
    assert all(t.shape[:2] == (h, w) for t, (w, h) in zip(page.tiles, page.sizes))
    assert page.items[-1].name == 'small.png' and page.tiles[-1].shape == (50, 100, 3)  # never upscaled
    # The same images at full resolution are different tiles
    full = session.show(session.spec(big_zip, 'photos', rows=2, cols=3))
    assert full.n_fetched == 5 and full.tiles[0].shape == (800, 1200, 3)  # small.png is the same tile at any limit


def test_grid_is_downscaled_to_fit_the_texture_limit(session, big_zip):
    session.shared.max_canvas_side = 600
    page = session.show(session.spec(big_zip, 'photos', rows=2, cols=3))
    assert page.max_side == 200  # 3 x 1200 px has to fit 600 px
    width, height = page.canvas_size
    assert width <= 600 and height <= 600 and page.cell_w == 200
    assert all(t is not None and t.shape[1] <= 200 for t in page.tiles)
    # An explicit limit below the automatic one is respected, one above it is not
    assert session.show(session.spec(big_zip, 'photos', rows=2, cols=3, max_side=64)).max_side == 64
    assert session.show(session.spec(big_zip, 'photos', rows=2, cols=3, max_side=1024)).max_side == 200


def test_latest_request_wins(session, tmp_path):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(400):
            z.writestr(f'c/{i:03d}.png', encode_image(64, 64, seed=i % 5))
    specs = [session.spec(path, rows=5, cols=5, cursor=c) for c in range(16)]
    for spec in specs:  # scrubbing through the pages faster than they can load
        session.loader.request(spec)
    page = session.show(specs[-1])
    assert [it.name for it in page.items] == [f'{i:03d}.png' for i in range(375, 400)]
    assert all(t is not None for t in page.tiles)
    session.loader.request(None)  # nothing to show: stops without an error
    session.idle()
    assert session.loader.error is None


def test_prefetch_warms_the_neighbouring_pages(live_server, tmp_path):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(30):
            z.writestr(f'c/{i:02d}.png', encode_image(16, 16, seed=i))

    eager = Session(live_server, prefetch=True)
    assert eager.show(eager.spec(path, rows=2, cols=3, cursor=1)).n_fetched == 6
    assert len(eager.shared.tiles) == 18  # pages 0, 1 and 2
    assert eager.show(eager.spec(path, rows=2, cols=3, cursor=2)).n_fetched == 0
    assert eager.show(eager.spec(path, rows=2, cols=3, cursor=0)).n_fetched == 0

    lazy = Session(live_server, prefetch=False)
    lazy.show(lazy.spec(path, rows=2, cols=3, cursor=1))
    assert len(lazy.shared.tiles) == 6
    assert lazy.show(lazy.spec(path, rows=2, cols=3, cursor=2)).n_fetched == 6


def test_cache_budget_is_respected(live_server, big_zip):
    one_image = 1200 * 800 * 3
    session = Session(live_server, cache_bytes=2 * one_image + 1000, prefetch=True)
    page = session.show(session.spec(big_zip, 'photos', rows=2, cols=3))
    assert all(t is not None for t in page.tiles)  # what is on screen is held by the page, not by the cache
    assert session.shared.tiles.nbytes <= session.shared.tiles.max_bytes and len(session.shared.tiles) <= 2

    none = Session(live_server, cache_bytes=0, prefetch=True)
    assert none.show(none.spec(big_zip, 'photos', rows=1, cols=2)).n_fetched == 2
    assert len(none.shared.tiles) == 0


def test_replaced_archive_asks_for_a_reopen(session, tmp_path):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('c/1.png', encode_image(8, 8, seed=1))
        z.writestr('c/2.png', encode_image(8, 8, seed=2))
    old = session.spec(path, rows=1, cols=1)
    shown = session.show(old)

    with zipfile.ZipFile(path + '.new', 'w') as z:
        z.writestr('c/1.png', encode_image(12, 12, seed=3))
    os.replace(path + '.new', path)

    # What is on screen still belongs to the archive as it was opened; the next page needs the server, which objects
    assert session.show(old) is shown
    session.loader.request(loader.PageSpec(dset=path, uid=old.uid, rows=1, cols=1, cursor=1))
    session.idle()
    assert 'changed on disk' in session.loader.error
    assert session.shared.catalog.peek(path) is None  # forgotten, so the viewer opens it again

    new = session.spec(path, rows=1, cols=1)
    assert new.uid != old.uid
    page = session.show(new)
    assert page.total == 1 and page.tiles[0].shape == (12, 12, 3)  # not the stale cached tile of the old file
    assert session.loader.error is None


def test_unknown_dataset_waits_for_the_catalog(session, mixed_zip):
    uid = session.client.open_dataset(mixed_zip).uid  # known to the server, not yet to the viewer's catalog
    spec = loader.PageSpec(dset=mixed_zip, uid=uid, class_idx=2, rows=2, cols=2)
    session.loader.request(spec)
    session.idle()
    assert session.loader.page is None and session.loader.error is None
    # Once the dataset is open, the very same spec is accepted and loaded (this is also what "Retry" relies on)
    session.open(mixed_zip)
    assert len(session.show(spec).tiles) == 3


def test_retry_after_a_failure(session, tmp_path, monkeypatch):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('c/1.png', encode_image(8, 8, seed=1))
    spec = session.spec(path, rows=1, cols=1)

    def broken(request):
        raise client.ServerError('connection lost')

    monkeypatch.setattr(session.client, 'iter_page', broken)
    session.loader.request(spec)
    session.idle()
    assert session.loader.error == 'connection lost' and session.loader.page is None

    monkeypatch.undo()
    session.loader.retry()
    session.idle()
    assert session.loader.error is None and session.loader.page.tiles[0].shape == (8, 8, 3)

    # The retry button also forgets the dataset first; the same spec must still load when it is open again
    monkeypatch.setattr(session.client, 'iter_page', broken)
    session.loader.request(dataclasses.replace(spec, cols=2, max_side=4))
    session.idle()
    assert session.loader.error == 'connection lost'
    monkeypatch.undo()
    session.shared.catalog.invalidate(path)
    session.loader.retry()
    session.idle()
    again = session.spec(path, rows=1, cols=2, max_side=4)
    assert again == dataclasses.replace(spec, cols=2, max_side=4)  # the archive did not change
    assert session.show(again).tiles[0].shape == (4, 4, 3)


def test_catalog_reports_failures(session, tmp_path):
    catalog = session.shared.catalog
    missing = str(tmp_path / 'missing.zip')
    catalog.fetch(missing)
    deadline = time.monotonic() + 10
    while catalog.error(missing) is None:
        assert time.monotonic() < deadline
        time.sleep(0.002)
    assert 'not found' in catalog.error(missing).lower() and catalog.peek(missing) is None
    catalog.invalidate(missing)
    assert catalog.error(missing) is None


# ------------------------------------------------------------------------------------------------------------
# Client


def test_client_lists_and_opens(live_server, mixed_zip):
    c = client.DatasetClient(live_server)
    assert c.health()['status'] == 'ok'
    files, rel, sizes = c.get_available_dsets([os.path.dirname(mixed_zip)])
    assert mixed_zip in files and rel[files.index(mixed_zip)] == 'mixed.zip' and sizes[files.index(mixed_zip)] == os.path.getsize(mixed_zip)
    info = c.open_dataset(mixed_zip)
    assert info.class_index['cats'] == 2 and info.view_total('class', 2) == 3
    assert info.view_total('overview', 0) == 5 and info.view_total('class', 99) == 0


def test_client_stream_can_be_abandoned(live_server, mixed_zip):
    c = client.DatasetClient(live_server)
    stream = c.iter_page(schema.PageRequest(dset_file=mixed_zip, class_idx=2, start=0, count=3))
    manifest = next(stream)
    assert len(manifest['ids']) == 3
    stream.close()  # no exception, and the connection is usable afterwards
    assert len(list(c.iter_page(schema.PageRequest(dset_file=mixed_zip, class_idx=2, start=0, count=3)))) == 4
    with pytest.raises(client.ServerError) as e:
        next(c.iter_page(schema.PageRequest(dset_file=mixed_zip, class_idx=77, start=0, count=3)))
    assert e.value.status == 400


def fake_client(handler) -> client.DatasetClient:
    return client.DatasetClient('example:1', http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_client_explains_version_mismatch():
    newer = fake_client(lambda request: httpx.Response(200, json={'status': 'ok', 'protocol': 99, 'pid': 1}))
    with pytest.raises(client.ServerError, match='protocol version 99'):
        newer.health()
    # The previous server version had no /health at all
    older = fake_client(lambda request: httpx.Response(404, json={'detail': 'Not Found'}))
    with pytest.raises(client.ServerError, match='older version'):
        older.health()


def test_client_reports_unreachable_and_garbled_servers():
    def refuse(request):
        raise httpx.ConnectError('refused')

    with pytest.raises(client.ServerError, match='cannot reach'):
        fake_client(refuse).health()
    with pytest.raises(client.ServerError, match='cannot reach'):
        fake_client(refuse).open_dataset('/x.zip')

    def streamed(body: bytes):
        return lambda request: httpx.Response(200, stream=httpx.ByteStream(body))

    html = fake_client(streamed(b'<html>some proxy page</html>'))
    with pytest.raises(client.ServerError):
        list(html.iter_page(schema.PageRequest(dset_file='/x.zip', start=0, count=1)))
    cut = fake_client(streamed(b'DVZ2\x02\x00\x00\x00{}'))  # no end frame
    with pytest.raises(client.ServerError, match='ended unexpectedly'):
        list(cut.iter_page(schema.PageRequest(dset_file='/x.zip', start=0, count=1)))


# ------------------------------------------------------------------------------------------------------------
# Requests the loader makes


@pytest.fixture
def requests_made(session, monkeypatch):
    """Every `/page` request of the session as `(max_side, number of images asked for)`."""
    made = []
    original = session.client.iter_page

    def spy(request):
        made.append((request.max_side, len(request.want)))
        return original(request)

    monkeypatch.setattr(session.client, 'iter_page', spy)
    return made


def test_fit_needs_no_trial_requests(session, requests_made, tmp_path):
    """The widest image is not the one with the longest side: shrinking step by step took 262 requests."""
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('c/00.png', encode_image(1030, 100))
        z.writestr('c/01.png', encode_image(100, 5000))
        for i in range(2, 16):
            z.writestr(f'c/{i:02d}.png', encode_image(64, 64, seed=i))
    page = session.show(session.spec(path, rows=1, cols=16))
    assert requests_made == [(0, 16), (1024, 16)]  # one optimistic attempt, then the right resolution at once
    assert page.max_side == 1024 and page.cell_w == 1024 and page.canvas_size[0] <= session.shared.max_canvas_side
    assert all(t is not None for t in page.tiles)

    # The grid is now known not to fit: other pages ask for the description first and the data once
    path2 = str(tmp_path / 'b.zip')
    with zipfile.ZipFile(path2, 'w') as z:
        for i in range(8):
            z.writestr(f'c/{i}.png', encode_image(3000, 20, seed=i))
    session.shared.max_canvas_side = 4000
    del requests_made[:]
    session.show(session.spec(path2, rows=1, cols=2, cursor=0))
    session.show(session.spec(path2, rows=1, cols=2, cursor=1))
    session.show(session.spec(path2, rows=1, cols=2, cursor=0))
    assert requests_made == [(0, 2), (2000, 2), (0, 0), (2000, 2)]  # third visit: all from the cache


def test_cached_tiles_are_not_downloaded_again(session, requests_made, tmp_path):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(64):
            z.writestr(f'c/{i:02d}.png', encode_image(32, 32, seed=i))
    session.show(session.spec(path, rows=4, cols=4, cursor=1))  # images 16 .. 31
    received = session.client.bytes_received
    one_page = received

    # A resolution limit above the image size shows the very same tiles
    assert session.show(session.spec(path, rows=4, cols=4, cursor=1, max_side=64)).n_fetched == 0
    assert session.client.bytes_received == received and requests_made[-1] == (0, 16)

    # Another grid shape whose page overlaps what is cached: only the missing images travel
    page = session.show(session.spec(path, rows=8, cols=8, cursor=0))  # images 0 .. 63
    assert page.n_fetched == 48 and all(t is not None for t in page.tiles)
    assert requests_made[-2:] == [(0, 64), (0, 48)]  # the first stream was dropped as soon as the cache was known
    assert session.client.bytes_received - received < 3.6 * one_page  # 48 images, not 64 + 48


def test_error_state_follows_the_requested_page(session, tmp_path, monkeypatch):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(12):
            z.writestr(f'c/{i:02d}.png', encode_image(16, 16, seed=i))
    specs = [session.spec(path, rows=2, cols=2, cursor=c) for c in range(3)]
    original = session.client.iter_page
    release = threading.Event()

    def flaky(request):
        if request.start == 4:
            raise client.ServerError('boom on page 2')
        if request.start == 8:
            release.wait(5)
        return original(request)

    monkeypatch.setattr(session.client, 'iter_page', flaky)
    session.loader.request(specs[1])
    session.idle()
    assert session.loader.error == 'boom on page 2' and not session.loader.loading

    session.loader.request(specs[2])  # while the next page is on its way, the old error is gone
    deadline = time.monotonic() + 5
    while session.loader.error is not None:
        assert time.monotonic() < deadline
        time.sleep(0.002)
    assert session.loader.busy and session.loader.loading
    release.set()
    assert len(session.show(specs[2]).tiles) == 4 and not session.loader.loading


def test_failed_prefetch_is_not_the_panes_problem(live_server, tmp_path, monkeypatch):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(12):
            z.writestr(f'c/{i:02d}.png', encode_image(16, 16, seed=i))
    session = Session(live_server, prefetch=True)
    original = session.client.iter_page

    def only_the_visible_page(request):
        if request.start != 4:
            raise client.ServerError('connection lost')
        return original(request)

    monkeypatch.setattr(session.client, 'iter_page', only_the_visible_page)
    page = session.show(session.spec(path, rows=2, cols=2, cursor=1))  # `show` asserts that there is no error
    assert all(t is not None for t in page.tiles)


def test_exit_does_not_wait_for_a_silent_server(tmp_path):
    """A dataset that is still being opened when the window closes must not keep the process alive."""
    import socket
    import subprocess
    import sys

    with socket.socket() as silent:  # accepts connections and never answers
        silent.bind(('127.0.0.1', 0))
        silent.listen(4)
        script = (
            'import lib.client as client, lib.loader as loader, time\n'
            f'shared = loader.Shared(client.DatasetClient("127.0.0.1:{silent.getsockname()[1]}"))\n'
            'shared.catalog.fetch("/data/huge.zip")\n'
            'time.sleep(0.3)\n'
        )
        start = time.monotonic()
        subprocess.run([sys.executable, '-c', script], cwd=os.path.dirname(os.path.dirname(__file__)), check=True, timeout=60)
        assert time.monotonic() - start < 10  # the read timeout of an `open` is 120 s

import io
import os
import threading
import time
import zipfile

import httpx
import PIL.Image
import pytest

import lib.protocol as protocol
import lib.schema as schema
import server
from helpers import encode_image


@pytest.fixture(scope='module')
def http(live_server):
    with httpx.Client(base_url=f'http://{live_server}', trust_env=False, timeout=30) as client:
        yield client


def get_page(http, **body):
    response = http.post('/page', json=body)
    assert response.status_code == 200, response.text
    decoder = protocol.StreamDecoder()
    frames = decoder.feed(response.content)
    decoder.close()
    return decoder.manifest, frames


def class_index(http, path, name):
    return http.post('/open', json={'dset_file': path}).json()['class_names'].index(name)


def test_health(http):
    body = http.get('/health').json()
    assert body['status'] == 'ok' and body['protocol'] == protocol.PROTOCOL_VERSION and body['pid'] == os.getpid()
    assert http.get('/get_pid').json() == {'pid': os.getpid()}


def test_available_datasets(http, tmp_path):
    for name in ('a10.zip', 'a2.zip', 'sub/B.ZIP', 'sub/deeper/c.zip', '.hidden/x.zip', 'notes.txt', 'sub/.partial.zip'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'x' * (len(name) * 10))
    (tmp_path / 'folder.zip').mkdir()  # a directory with a zip name is not a dataset
    os.symlink(tmp_path, tmp_path / 'sub' / 'loop')  # must neither hang nor list everything twice

    body = http.post('/avail_dsets', json={'dir_paths': [str(tmp_path)]}).json()
    assert body['rel_dset_files'] == ['a2.zip', 'a10.zip', 'sub/B.ZIP', 'sub/deeper/c.zip']
    assert body['dset_files'] == [str(tmp_path / rel) for rel in body['rel_dset_files']]
    assert body['sizes'] == [len(rel) * 10 for rel in body['rel_dset_files']]

    both = http.post('/avail_dsets', json={'dir_paths': [str(tmp_path / 'sub'), str(tmp_path)]}).json()
    # from `sub`, the link legitimately leads to the parent directory, but not back into `sub` again
    assert both['rel_dset_files'] == ['B.ZIP', 'deeper/c.zip', 'loop/a2.zip', 'loop/a10.zip', 'a2.zip', 'a10.zip', 'sub/B.ZIP', 'sub/deeper/c.zip']
    assert http.post('/avail_dsets', json={'dir_paths': [str(tmp_path / 'missing')]}).status_code == 404


def test_open(http, mixed_zip):
    body = http.post('/open', json={'dset_file': mixed_zip}).json()
    assert body['class_names'] == ['', 'broken', 'cats', 'dogs', 'nested/deep']
    assert body['class_counts'] == [1, 2, 3, 3, 1]
    assert body['n_images'] == 10 and body['file_size'] == os.path.getsize(mixed_zip)
    assert body['meta']['labels'] == '<list of 500 items>'
    assert body['uid'] == http.post('/open', json={'dset_file': mixed_zip}).json()['uid']


def test_page_delivers_the_stored_files(http, mixed_zip):
    uid = http.post('/open', json={'dset_file': mixed_zip}).json()['uid']
    manifest, frames = get_page(http, dset_file=mixed_zip, uid=uid, class_idx=class_index(http, mixed_zip, 'cats'), start=0, count=64)
    assert manifest['uid'] == uid and manifest['total'] == 3 and manifest['start'] == 0
    assert manifest['names'] == ['img1.png', 'img2.png', 'img10.png']
    assert manifest['sizes'] == [[40, 30]] * 3
    assert [f.index for f in frames] == [0, 1, 2] and all(f.status == protocol.STATUS_IMAGE for f in frames)
    with zipfile.ZipFile(mixed_zip) as z:
        assert [f.payload for f in frames] == [z.read(f'cats/{name}') for name in manifest['names']]  # not re-encoded


def test_page_window_and_requested_order(http, mixed_zip):
    cats = class_index(http, mixed_zip, 'cats')
    manifest, frames = get_page(http, dset_file=mixed_zip, class_idx=cats, start=1, count=2)
    assert manifest['names'] == ['img2.png', 'img10.png'] and manifest['total'] == 3

    manifest, frames = get_page(http, dset_file=mixed_zip, class_idx=cats, start=0, count=3, want=[2, 0, 7, -1])
    assert len(manifest['ids']) == 3  # the manifest always describes the whole page
    assert [f.index for f in frames] == [2, 0]  # data only for what was asked, in that order

    manifest, frames = get_page(http, dset_file=mixed_zip, class_idx=cats, start=0, count=3, want=[])
    assert len(manifest['ids']) == 3 and frames == []

    manifest, frames = get_page(http, dset_file=mixed_zip, class_idx=cats, start=50, count=8)
    assert manifest['ids'] == [] and frames == [] and manifest['total'] == 3


def test_page_with_thumbnails(http, mixed_zip):
    dogs = class_index(http, mixed_zip, 'dogs')
    manifest, frames = get_page(http, dset_file=mixed_zip, class_idx=dogs, start=0, count=8, max_side=32)
    assert manifest['sizes'] == [[32, 24], [24, 32], [20, 20]]
    assert manifest['orig_sizes'] == [[64, 48], [48, 64], [20, 20]]  # lets the viewer work out any other resolution
    for frame, (w, h) in zip(frames, manifest['sizes']):
        with PIL.Image.open(io.BytesIO(frame.payload)) as im:
            assert im.size == (w, h)
    with zipfile.ZipFile(mixed_zip) as z:
        assert frames[2].payload == z.read('dogs/c.webp')  # already small enough: passed through untouched
        assert frames[0].payload != z.read('dogs/a.jpg')


def test_broken_image_does_not_fail_the_page(http, mixed_zip):
    broken = class_index(http, mixed_zip, 'broken')
    for max_side in (0, 4):
        manifest, frames = get_page(http, dset_file=mixed_zip, class_idx=broken, start=0, count=8, max_side=max_side)
        assert manifest['names'] == ['bad.png', 'ok.png']
        assert manifest['sizes'][0] == [0, 0]
        assert [f.status for f in frames][1] == protocol.STATUS_IMAGE
    # Without scaling the server passes the bytes on (the viewer reports the decode error); with scaling it
    # cannot produce a thumbnail and says so
    assert manifest['sizes'][1] == [4, 4]


def test_overview(http, mixed_zip):
    manifest, frames = get_page(http, dset_file=mixed_zip, view='overview', start=0, count=64)
    assert manifest['total'] == 5
    assert manifest['names'] == ['root.png', 'broken/bad.png', 'cats/img1.png', 'dogs/a.jpg', 'nested/deep/x.png']
    assert len(frames) == 5

    manifest, _ = get_page(http, dset_file=mixed_zip, view='overview', start=2, count=2, instance=2)
    assert manifest['names'] == ['cats/img10.png', 'dogs/c.webp'] and manifest['start'] == 2


def test_request_errors(http, mixed_zip, tmp_path):
    def status(**body):
        return http.post('/page', json=body).status_code

    assert status(dset_file=mixed_zip, uid='stale', start=0, count=1) == 409
    assert status(dset_file=mixed_zip, class_idx=99, start=0, count=1) == 400
    assert status(dset_file=mixed_zip, class_idx=-1, start=0, count=1) == 400
    assert status(dset_file=mixed_zip, start=-1, count=1) == 422
    assert status(dset_file=mixed_zip, start=0, count=schema.MAX_PAGE_ITEMS + 1) == 422
    assert status(dset_file=mixed_zip, start=0, count=1, max_side=-1) == 422
    assert status(dset_file=mixed_zip, start=0, count=1, view='everything') == 422
    assert status(dset_file=mixed_zip, start=0, count=1, want=list(range(schema.MAX_PAGE_ITEMS + 1))) == 422
    assert status(dset_file=str(tmp_path / 'missing.zip'), start=0, count=1) == 404

    (tmp_path / 'secret.txt').write_text('not a dataset')
    assert status(dset_file=str(tmp_path / 'secret.txt'), start=0, count=1) == 400  # only zip files are ever opened

    (tmp_path / 'junk.zip').write_bytes(b'junk' * 100)
    response = http.post('/open', json={'dset_file': str(tmp_path / 'junk.zip')})
    assert response.status_code == 500 and 'not a zip file' in response.json()['detail']


def test_replaced_archive_is_served_fresh(http, tmp_path):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('c/1.png', encode_image(8, 8, seed=1))
    old = http.post('/open', json={'dset_file': path}).json()

    with zipfile.ZipFile(path + '.new', 'w') as z:
        z.writestr('c/1.png', encode_image(9, 9, seed=2))
        z.writestr('d/1.png', encode_image(9, 9, seed=3))
    os.replace(path + '.new', path)

    assert http.post('/page', json={'dset_file': path, 'uid': old['uid'], 'start': 0, 'count': 1}).status_code == 409
    new = http.post('/open', json={'dset_file': path}).json()
    assert new['uid'] != old['uid'] and new['class_names'] == ['c', 'd']
    manifest, _ = get_page(http, dset_file=path, uid=new['uid'], start=0, count=1)
    assert manifest['sizes'] == [[9, 9]]


def test_root_restriction(http, mixed_zip, tmp_path, monkeypatch):
    allowed = tmp_path / 'allowed'
    allowed.mkdir()
    inside = allowed / 'in.zip'
    with zipfile.ZipFile(inside, 'w') as z:
        z.writestr('c/1.png', encode_image(4, 4))
    os.symlink(mixed_zip, allowed / 'link.zip')  # points out of the allowed directory
    monkeypatch.setattr(server, '_roots', [os.path.realpath(allowed)])

    def status(path):
        return http.post('/open', json={'dset_file': str(path)}).status_code

    assert status(inside) == 200
    assert status(mixed_zip) == 403
    assert status(allowed / '..' / 'allowed' / 'in.zip') == 200
    assert status(allowed / '..' / os.path.basename(mixed_zip)) == 403
    assert status(allowed / 'link.zip') == 403
    assert status(str(allowed) + '-other/x.zip') == 403  # a sibling whose name merely starts the same
    assert http.post('/avail_dsets', json={'dir_paths': [str(tmp_path)]}).status_code == 403
    listed = http.post('/avail_dsets', json={'dir_paths': [str(allowed)]})
    assert listed.status_code == 200 and listed.json()['rel_dset_files'] == ['in.zip']  # the link cannot be opened, so it is not offered


def test_stats(http, mixed_zip):
    http.post('/open', json={'dset_file': mixed_zip})
    body = http.get('/stats').json()
    assert body['datasets'] >= 1 and body['index_bytes'] > 0


def test_large_page_is_streamed_in_bounded_pieces(mixed_zip, tmp_path):
    """The generator never holds more than a read-ahead window of images, whatever the page size."""
    path = str(tmp_path / 'many.zip')
    blob = encode_image(64, 64, seed=5)
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(600):
            z.writestr(f'c/{i:04d}.png', blob)
    dset = server._get_dataset(path)
    request = schema.PageRequest(dset_file=path, start=0, count=600)
    chunks = list(server._page_stream(dset, request, dset.class_images(0)[:600], 600))
    assert max(len(c) for c in chunks[1:]) < server.FLUSH_BYTES + len(blob) + 64
    decoder = protocol.StreamDecoder()
    frames = [f for c in chunks for f in decoder.feed(c)]
    decoder.close()
    assert [f.index for f in frames] == list(range(600)) and all(f.payload == blob for f in frames)

    # A client that goes away stops the work: closing the stream cancels what was read ahead
    stream = server._page_stream(dset, request, dset.class_images(0)[:600], 600)
    next(stream)
    next(stream)
    stream.close()


def test_invalid_paths_are_client_errors(http, tmp_path, monkeypatch):
    for roots in ([], [str(tmp_path)]):
        monkeypatch.setattr(server, '_roots', roots)
        for path in ('/tmp/a\0b.zip', '/tmp/\udcff.zip'):
            response = http.post('/open', content=('{"dset_file": %s}' % __import__('json').dumps(path)).encode('utf-8', 'surrogatepass'),
                                 headers={'content-type': 'application/json'})
            assert response.status_code in (400, 422), (roots, path, response.status_code)
        assert http.post('/avail_dsets', json={'dir_paths': ['/tmp/a\0b']}).status_code == 400


def test_deleted_archive_is_forgotten(http, tmp_path):
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('c/1.png', encode_image(8, 8))
    assert http.post('/open', json={'dset_file': path}).status_code == 200
    held = http.get('/stats').json()['datasets']
    os.remove(path)
    assert http.post('/open', json={'dset_file': path}).status_code == 404
    assert http.get('/stats').json()['datasets'] == held - 1  # not kept open until something else evicts it


def test_listing_does_not_leave_the_roots(http, tmp_path, monkeypatch):
    outside = tmp_path / 'outside'
    (outside / 'deep' / 'deeper').mkdir(parents=True)
    (outside / 'deep' / 'x.zip').write_bytes(b'x')
    allowed = tmp_path / 'allowed'
    allowed.mkdir()
    (allowed / 'in.zip').write_bytes(b'x')
    os.symlink(outside, allowed / 'link')
    monkeypatch.setattr(server, '_roots', [os.path.realpath(allowed)])

    scanned = []
    original = os.scandir
    monkeypatch.setattr(server.os, 'scandir', lambda path: scanned.append(str(path)) or original(path))
    body = http.post('/avail_dsets', json={'dir_paths': [str(allowed)]}).json()
    assert body['rel_dset_files'] == ['in.zip']
    assert scanned == [str(allowed)]  # the linked directory tree was not even walked


def test_shutdown_cannot_be_triggered_by_a_web_page(http):
    response = http.post('/shutdown', headers={'Origin': 'https://example.com'})
    assert response.status_code == 403
    assert http.get('/health').status_code == 200


def test_disguised_files_never_reach_other_decoders(http, tmp_path):
    """A PostScript file named like an image: reported as unreadable, not interpreted."""
    eps = b'%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 100 100\n%%EndComments\n0 0 moveto 100 100 lineto stroke\nshowpage\n'
    path = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('c/1.png', eps)
        z.writestr('c/2.png', encode_image(64, 64))
    manifest, frames = get_page(http, dset_file=path, start=0, count=2, max_side=16)
    assert manifest['orig_sizes'] == [[0, 0], [64, 64]] and manifest['sizes'] == [[0, 0], [16, 16]]
    assert frames[1].status == protocol.STATUS_IMAGE
    # no size is known for the first file, so it is passed on as stored and the viewer reports it as undecodable
    assert frames[0].payload == eps


def test_read_ahead_is_bounded_by_bytes(tmp_path, monkeypatch):
    """Large files: the server must not hold a whole window of them for a client that reads slowly."""
    path = str(tmp_path / 'big.zip')
    with zipfile.ZipFile(path, 'w') as z:
        for i in range(40):
            z.writestr(f'c/{i:02d}.png', os.urandom(1 << 20))
    dset = server._get_dataset(path)
    loaded = []
    original = server._load_image
    monkeypatch.setattr(server, '_load_image', lambda *args: loaded.append(args[1]) or original(*args))
    monkeypatch.setattr(server, 'READ_AHEAD_BYTES', 3 << 20)

    stream = server._page_stream(dset, schema.PageRequest(dset_file=path, start=0, count=40), dset.class_images(0), 40)
    next(stream)  # the manifest
    next(stream)  # the first image
    time.sleep(0.3)  # the client does not read on; the pool has all the time it wants
    assert len(loaded) <= 5  # one sent, at most 3 MB waiting, one more being read (16 without the byte limit)
    assert sum(len(chunk) for chunk in stream) > 38 << 20  # and the rest still arrives
    assert len(loaded) == 40


def test_budget_lets_small_holders_share_and_big_ones_wait():
    budget = server.Budget(100)
    order = []
    release_big = threading.Event()

    def big():
        with budget.hold(1000):  # larger than the whole budget: allowed, but only alone
            order.append('big in')
            release_big.wait()
            order.append('big out')

    def small(name):
        with budget.hold(40):
            order.append(name)
            time.sleep(0.05)

    first = threading.Thread(target=big)
    first.start()
    while 'big in' not in order:
        time.sleep(0.001)
    others = [threading.Thread(target=small, args=(f's{i}',)) for i in range(3)]
    for t in others:
        t.start()
    time.sleep(0.05)
    assert order == ['big in']  # nobody joins the big one
    release_big.set()
    for t in [first, *others]:
        t.join()
    assert order[:2] == ['big in', 'big out'] and sorted(order[2:]) == ['s0', 's1', 's2']
    assert budget._used == 0

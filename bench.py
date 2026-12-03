"""Measure the pipeline without the GUI: open a dataset and load pages the way the viewer does.

    uv run python bench.py /path/to/dataset.zip                          # starts a local server
    uv run python bench.py /mnt/data/dataset.zip --host 127.0.0.1:54482  # path as the server sees it
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
import urllib.request

import lib.client as client
import lib.loader as loader
import lib.local_server as local_server


def wait(condition, timeout: float = 600.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError
        time.sleep(0.0005)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('dataset', help='zip archive, as the server sees it')
    parser.add_argument('--host', default='standalone', help='`host:port` of a running server (default: start one)')
    args = parser.parse_args()

    server_proc = None
    if args.host == 'standalone':
        server_proc, host = local_server.launch()
        path = os.path.abspath(args.dataset)
    else:
        host, path = args.host, args.dataset

    try:
        dset_client = client.DatasetClient(host)
        dset_client.health()
        shared = loader.Shared(dset_client, cache_bytes=1 << 30, prefetch=False)

        start = time.perf_counter()
        shared.catalog.fetch(path)
        wait(lambda: shared.catalog.peek(path) is not None or shared.catalog.error(path) is not None)
        if shared.catalog.error(path) is not None:
            raise SystemExit(f'[Error] {shared.catalog.error(path)}')
        info = shared.catalog.peek(path)
        print(f'{"open the dataset":<36}{time.perf_counter() - start:8.3f} s   {len(info.class_names):,} classes, {info.n_images:,} images')

        pane = loader.PageLoader(shared)

        def show(label: str, **changes) -> None:
            spec = dataclasses.replace(loader.PageSpec(dset=path, uid=info.uid), **changes)
            start = time.perf_counter()
            pane.request(spec)
            wait(lambda: pane.error is not None or (pane.page is not None and pane.page.spec == spec and pane.page.done))
            if pane.error is not None:
                raise SystemExit(f'[Error] {pane.error}')
            page = pane.page
            source = f'{page.n_fetched} from the server ({page.bytes_fetched / 1024:,.0f} KB)' if page.n_fetched else 'from the cache'
            print(f'{label:<36}{time.perf_counter() - start:8.3f} s   {len(page.items)} images, {source}, grid {page.canvas_size[0]} x {page.canvas_size[1]} px')

        n = len(info.class_names)
        show('page of 8 x 8', class_idx=1 % n, rows=8, cols=8)
        show('page of 16 x 16', class_idx=2 % n, rows=16, cols=16)
        show('page of 8 x 8 again', class_idx=1 % n, rows=8, cols=8)
        show('page of 16 x 16 with a color map', class_idx=2 % n, rows=16, cols=16, cmap='viridis')
        show('overview, 16 x 16', view='overview', rows=16, cols=16)
        show('page of 16 x 16, 128 px thumbnails', class_idx=3 % n, rows=16, cols=16, max_side=128)

        print(f'viewer: {len(shared.tiles)} images ({shared.tiles.nbytes / 2**20:.0f} MB) in the cache, {dset_client.bytes_received / 2**20:.1f} MB received')
        with urllib.request.urlopen(f'http://{host}/stats') as response:
            print(f'server: {json.load(response)}')
    finally:
        if server_proc is not None:
            local_server.stop(server_proc)


if __name__ == '__main__':
    main()

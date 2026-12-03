# dataset_viz

A viewer for image datasets stored as zip archives. It shows two panes side by side, each a grid of up to
16 x 16 images, and stays responsive with archives of millions of files, locally or over an SSH tunnel.

- Any zip of images works: a **class is a directory**, images directly at the root form the class `(root)`.
  `dataset.json` is optional and only shown as information.
- PNG, JPEG, BMP, GIF, WebP and TIFF; images of different sizes can share a grid. 16-bit and floating-point
  images are scaled to 8 bits for display.

## Quick start

```bash
uv sync

# Local datasets: a server is started automatically and ends with the viewer (also if the viewer is killed)
uv run viz.py /path/to/datasets

# Datasets on a remote machine (the server is running on A6000 1st server at port 54482)
ssh -L 54482:localhost:54482 A6000   # forward the port; Visual Studio Code can do this as well
uv run viz.py --host=127.0.0.1:54482 /mnt/data3/araka/datasets/fractal
```

The positional arguments are the directories that are searched (recursively) for `*.zip` files, as seen by
the machine the server runs on.

> **Upgrading from the first version:** viewer and server now talk a different protocol. Update and restart
> the server as well (see [Server](#server)); the viewer tells you if the versions do not match.

| Option | Default | |
| --- | --- | --- |
| `--host` | `standalone` | `host:port` of a running server, or `standalone` to start one locally |
| `--cache-mb` | `1024` | memory budget for decoded images (what makes going back to a page instant) |
| `--no-prefetch` | | do not load the previous / next page in the background |
| `--out-dir` | `.` | where "Save grid as PNG" writes |

## Using the viewer

Each pane has its own toolbar on the left.

| | |
| --- | --- |
| **H / W** | grid size, 1 to 16 each |
| **Datasets** | pick an archive; *Rescan* searches the directories again and re-opens the datasets |
| **Overview** | one image per class instead of the images of one class; *Instance* picks which one |
| **Class** | text filter, previous / next buttons and a list (with the number of images per class) |
| **Page** | page within the class (or within the overview) |
| **Resolution** | *Original*, or let the server downscale to 64 ... 1024 px for less transfer and memory |
| **Color map** | maps the gray value of the images through a color map |
| **Info** | counts, what is shown, load time and source (server or cache), `dataset.json` summary |
| **Save grid as PNG** | writes the grid as it is shown, color map included |
| **Follow the first pane** | (second pane) mirror class, page and grid of the first pane, e.g. to compare two datasets or two color maps |

| Input | Action |
| --- | --- |
| `Up` / `Down` | previous / next page in the first pane |
| `Left` / `Right` | previous / next page in the second pane |
| `Shift` + the keys above | previous / next class (within the class filter) |
| `Ctrl` + click on a slider | type the value |
| Mouse over an image | file name, position in the class and size |
| Middle click on an image | copy the file name to the clipboard |
| Drag / scroll in a pane | pan / zoom (double click resets the view, right click shows the native resolution) |

If a grid would exceed the maximum texture size of the GPU, the images are downscaled just enough to fit, and
the info section says so. Images that cannot be read are reported per image and leave their cell black; they
never break the page.

## Server

```bash
uv sync --no-default-groups          # the server needs neither the GUI libraries nor a display
uv run --no-sync python server.py    # --host 0.0.0.0 --port 54482 --workers 1 --root /mnt/data ...
```

With Docker (what runs on A6000):

```bash
cd docker
docker compose up -d --build         # DATA_DIR and DATA3_DIR are read from docker/.env
```

| Setting | Default | |
| --- | --- | --- |
| `--root DIR` / `DATASET_VIZ_ROOTS` | unrestricted | only serve archives below these directories (`:`-separated in the variable) |
| `--workers N` / `DATASET_VIZ_WORKERS` | `1` | server processes; see below |
| `DATASET_VIZ_INDEX_CACHE_MB` | `2048` | memory budget for the indexes of open datasets |
| `DATASET_VIZ_MAX_DATASETS` | `16` | number of datasets kept open |

One process is enough for many viewers: requests run on a thread pool, and reading, decompression and
thumbnail generation do not hold the interpreter lock. Every additional process keeps its own index of every
open dataset, so only add processes if many people use thumbnails at the same time.

The server has no authentication; reach it through SSH port forwarding, or bind it to a trusted network only,
and use `--root` so that it serves nothing but the dataset directories. Archives are treated as untrusted
input: whatever their directory claims, no more than the configured limits is read or decompressed, and only
the six image formats above are ever decoded.

## How it works

```
zip archive ──► index (numpy) ──► page stream ──► decode pool ──► tile cache ──► texture
               server.py, lib/zipindex.py,       lib/client.py, lib/loader.py,   viz.py
               lib/dataset.py                    lib/cache.py
```

- **Index.** The central directory of the archive is parsed with numpy into a few arrays (62 MB for a million
  files); no Python object per file is created. Classes, natural file order within a class and image sizes
  are worked out lazily, for what is actually looked at.
- **Transfer.** A page is one HTTP request. The server streams the image files exactly as they are stored in
  the archive (no decoding, no re-encoding) in the order the viewer wants them, so a loading grid fills in
  evenly. Only when a lower resolution is requested are thumbnails generated on the server.
- **Viewer.** A loader thread per pane, "latest wins": scrolling quickly through pages cancels what is no
  longer needed. Decoded images live in a cache with a byte budget, the neighbouring pages are fetched in the
  background, and every image is uploaded once into its cell of a single texture.
- **Memory.** Everything is bounded by bytes rather than by counts: the image cache of the viewer, the index
  cache of the server, the read-ahead per request, the pixels being decoded for thumbnails, the size of a
  single image file, what is decompressed from an archive member, and the texture.

Measured with `finefractaldb_v2.zip` (1,000,000 PNG files of 362 x 362 px in 1,000 classes, 6.3 GB), viewer and
server on one machine, file cache warm:

| | first version\* | now |
| --- | --- | --- |
| Open the dataset | 5.1 s | 0.7 s |
| Show a page of 64 images | 0.18 s | 0.03 s |
| Show a page of 256 images | 0.65 s | 0.07 s |
| Data transferred for 256 images | 131 MB | 2.8 MB |
| Memory of a server process that has the dataset open | 1.15 GB (16 processes in the Docker setup) | 0.3 GB (1 process) |

Going back to a page that is still in the cache takes about 1 ms. One server process delivers about 40,000
images per second in total, whether 1 or 16 viewers ask at the same time. `bench.py` repeats the "now" column
for any archive: `uv run python bench.py /path/to/dataset.zip`.

\* The first version required `labels` and `shapes` entries in `dataset.json`, which this archive does not
have; they were supplied in memory for the measurement.

## Development

```bash
uv run pytest                                             # needs no display; starts servers on free local ports
DATASET_VIZ_GUI_TEST=1 uv run pytest tests/test_gui.py    # opens the viewer for a few seconds and checks what it draws
uv run python bench.py /path/to/dataset.zip               # timings without the GUI
```

`pyviewer-extended` tracks the main branch of `pyviewer` but is not compatible with its current head, so
`pyproject.toml` pins `pyviewer` to the last compatible commit (`[tool.uv] override-dependencies`). Remove
the pin once `pyviewer-extended` has caught up.

"""Dataset visualizer
"""

# isort: skip_file
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import functools
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import types
import typing

import numpy as np
import OpenGL.GL as gl
import PIL.Image
import pyviewer_extended
import pyviewer_extended.multi_textures_viewer as mtv
from imgui_bundle import hello_imgui, imgui  # type: ignore

import lib.client as client
import lib.cmap as cmap
import lib.loader as loader
import lib.local_server as local_server

# autopep8: on

WINDOW_TITLE = 'Dataset Visualizer'

CMAPS = ['Off'] + sorted(list(cmap.available_color_maps()))
MAX_SIDES = [0, 64, 128, 256, 512, 1024]  # 0: original resolution
MAX_SIDE_LABELS = ['Original'] + [f'{s} px' for s in MAX_SIDES[1:]]

GRID_MAX = 16  # rows / columns of a grid
UPLOAD_BUDGET = 0.008  # seconds per frame and pane spent on texture uploads, so loading never freezes the UI
UPLOAD_STRIP_BYTES = 4 << 20  # larger tiles go to the GPU in strips of rows, over several frames if need be
COLOR_ERROR = (1.0, 0.35, 0.35, 1.0)


def format_bytes(n: float) -> str:
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f'{n:.0f} {unit}' if unit in ('B', 'KB') else f'{n:.1f} {unit}'
        n /= 1024
    return ''


def class_label(name: str) -> str:
    return name if name else '(root)'


# ---------------------------------------------------------------------------
# Data classes


@dataclasses.dataclass
class UIState:
    # autopep8: off
    dset              : str
    class_name        : str = ''
    cursor            : int = 0
    H                 : int = 8
    W                 : int = 8
    cmap_id           : int = 0      # No color map
    max_side_id       : int = 0      # Original resolution
    overview          : bool = False # One image per class instead of the images of one class
    instance          : int = 0      # Overview only: which image of every class
    class_filter      : str = ''
    follow            : bool = False # Mirror class / page / grid of the first pane
    # autopep8: on


@dataclasses.dataclass
class Pane:
    """Per-pane state that belongs to the UI thread."""

    loader: loader.PageLoader
    shown: loader.Page | None = None  # the page whose texture is allocated
    partial: tuple[int, int] | None = None  # (cell, next row) of a tile that is only partly on the GPU
    drawn_frame: int = -1  # frame in which the texture window of the pane was drawn last
    n_pages: int = 1

    # Class list filtered by the text filter (rebuilt only when the dataset or the filter changes)
    filter_key: tuple | None = None
    class_ids: list[int] = dataclasses.field(default_factory=list)
    class_labels: list[str] = dataclasses.field(default_factory=list)
    class_pos: dict[int, int] = dataclasses.field(default_factory=dict)  # class id -> position in the two lists
    max_instances: int = 1

    message: str = ''  # result of the last "save" action


# ---------------------------------------------------------------------------
# Main viewer


class DatasetViewer(pyviewer_extended.MultiTexturesDockingViewer):
    # autopep8: off
    KEY_MAIN_WINDOW_0   : typing.Final[str] = 'Main window 0'
    KEY_MAIN_WINDOW_1   : typing.Final[str] = 'Main window 1'

    WINDOW_KEYS = [
        KEY_MAIN_WINDOW_0,
        KEY_MAIN_WINDOW_1,
    ]
    PAGE_KEYS = [
        (imgui.Key.up_arrow,   imgui.Key.down_arrow),   # previous / next page of the first pane
        (imgui.Key.left_arrow, imgui.Key.right_arrow),  # ... of the second pane
    ]
    # autopep8: on

    def __init__(self, base_dirs: list[str], dset_client: client.DatasetClient, dsets: tuple[list[str], list[str], list[int]], cache_bytes: int, prefetch: bool, out_dir: str):
        self.base_dirs: list[str] = base_dirs
        self.client = dset_client
        self.out_dir = out_dir

        self.avail_dsets, self.rel_avail_dsets, self.dset_sizes = dsets
        self.dset_labels = self._make_dset_labels()
        self.list_error: str | None = None
        self._rescanned: tuple[list[str], list[str], list[int]] | None = None  # result of a rescan, applied by the UI thread

        self.shared = loader.Shared(dset_client, cache_bytes=cache_bytes, prefetch=prefetch, notify=self._wake)
        self.panes = [Pane(loader.PageLoader(self.shared, name=f'pane-{i}')) for i in range(len(self.WINDOW_KEYS))]
        self._clear_fbo: int | None = None
        self._ready = False

        # -----------------------------------------------------------------------------
        # CHECK
        # Remove ini file ... ugly
        # .ini for window and app state saving'
        ini_filename = WINDOW_TITLE.lower().strip().replace(' ', '_') + '.ini'
        ini_path = pathlib.Path(hello_imgui.ini_folder_location(hello_imgui.IniFolderType.app_user_config_folder)) / ini_filename
        if os.path.exists(ini_path):
            os.remove(str(ini_path))
            print(f'Removed {ini_path}')

        # -----------------------------------------------------------------------------
        super().__init__(
            name=WINDOW_TITLE,
            texture_names=[self.KEY_MAIN_WINDOW_0, self.KEY_MAIN_WINDOW_1],
            enable_vsync=True,
            full_screen_mode=hello_imgui.FullScreenMode.full_monitor_work_area,
            with_implot=True,
            # No icon is used, and pyviewer-extended's icon font loading does not work with current imgui-bundle
            with_font_awesome=False,
        )

    # ---------------------------------------------------------------------------
    # Background helpers

    def _wake(self) -> None:
        """Called from loader threads: make the (possibly idling) UI loop draw a frame now."""
        if self._ready:
            try:
                mtv.glfw.post_empty_event()
            except Exception:
                pass

    def _make_dset_labels(self) -> list[str]:
        return [f'{rel}  ({format_bytes(size)})' for rel, size in zip(self.rel_avail_dsets, self.dset_sizes)]

    def _refresh_dsets(self) -> None:
        """Re-scan the base directories and forget what is known about the datasets (runs on its own thread)."""
        def task():
            try:
                dsets = self.client.get_available_dsets(self.base_dirs)
                if dsets[0]:
                    self._rescanned = dsets  # the lists are swapped by the UI thread, between two frames
                self.list_error = None if dsets[0] else f'No datasets found in {self.base_dirs}'
                self.shared.catalog.invalidate()
            except Exception as e:
                self.list_error = str(e)
            self._wake()

        threading.Thread(target=task, daemon=True).start()

    def _save_grid(self, idx: int) -> None:
        """Write the grid of pane `idx` as shown (color map included) to a PNG file (on its own thread)."""
        pane = self.panes[idx]
        page = pane.loader.page
        if page is None:
            return
        info = self.shared.catalog.peek(page.spec.dset)
        subject = 'overview' if page.spec.view == 'overview' else class_label(info.class_names[page.spec.class_idx]) if info else 'class'
        name = f'{pathlib.Path(page.spec.dset).stem}_{subject}_p{page.spec.cursor + 1}_{page.spec.rows}x{page.spec.cols}.png'
        path = pathlib.Path(self.out_dir) / name.replace('/', '_').replace(os.sep, '_')
        pane.message = 'Saving ...'

        def task():
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                PIL.Image.fromarray(loader.compose_canvas(page)).save(path, compress_level=3)
                pane.message = f'Saved {path}'
            except Exception as e:
                pane.message = f'Could not save: {e}'
            self._wake()

        threading.Thread(target=task, daemon=True).start()

    # ---------------------------------------------------------------------------
    # State -> loader

    def _sync_pane(self, idx: int) -> None:
        """Validate the UI state of a pane against its dataset and hand the resulting spec to the loader."""
        state, pane = self.states[idx], self.panes[idx]

        if idx > 0 and state.follow:
            lead = self.states[0]
            state.class_name, state.cursor, state.H, state.W = lead.class_name, lead.cursor, lead.H, lead.W
            state.overview, state.instance = lead.overview, lead.instance

        # Whatever was typed into the sliders: the grid has at least one cell and at most 16 x 16
        state.H, state.W = min(max(int(state.H), 1), GRID_MAX), min(max(int(state.W), 1), GRID_MAX)

        if state.dset not in self.avail_dsets:
            state.dset = self.avail_dsets[0]

        info = self.shared.catalog.peek(state.dset)
        if info is None:
            self.shared.catalog.fetch(state.dset)  # non-blocking; the pane keeps showing what it has meanwhile
            return

        # Class list for the combo box
        key = (info.uid, info.path, state.class_filter)
        if pane.filter_key != key:
            needle = state.class_filter.lower()
            pane.class_ids = [i for i, name in enumerate(info.class_names) if needle in name.lower()]
            pane.class_labels = [f'{class_label(info.class_names[i])}  ({info.class_counts[i]})' for i in pane.class_ids]
            pane.class_pos = {c: pos for pos, c in enumerate(pane.class_ids)}
            pane.max_instances = max(info.class_counts, default=1)
            pane.filter_key = key

        # Keep the class when switching datasets if the new one has it too, otherwise start at the first class
        if state.class_name not in info.class_index:
            state.class_name = info.class_names[0] if info.class_names else ''
            state.cursor = 0
        class_idx = info.class_index.get(state.class_name, 0)

        view = 'overview' if state.overview else 'class'
        state.instance = min(max(state.instance, 0), pane.max_instances - 1)
        total = info.view_total(view, class_idx)
        pane.n_pages = max(1, -(-total // (state.H * state.W)))
        state.cursor = min(max(state.cursor, 0), pane.n_pages - 1)

        pane.loader.request(loader.PageSpec(
            dset=state.dset,
            uid=info.uid,
            view=view,
            class_idx=class_idx,
            instance=state.instance if state.overview else 0,
            cursor=state.cursor,
            rows=state.H,
            cols=state.W,
            max_side=MAX_SIDES[state.max_side_id],
            cmap=CMAPS[state.cmap_id] if state.cmap_id != 0 else None,  # 0 is Off
        ))

    def _update_window_title(self) -> None:
        title = WINDOW_TITLE
        loading = []
        for state, pane in zip(self.states, self.panes):
            title += f' - {"overview" if state.overview else class_label(state.class_name)} {state.cursor + 1} / {pane.n_pages}'
            page = pane.loader.page
            if pane.loader.loading:
                loading.append(page.progress if page is not None and page.spec == pane.loader.wanted else 0.0)
        if loading:
            title += f' - Loading: {min(loading):.0%}'
        if title != self._window_title:
            self.set_window_title(title)

    # ---------------------------------------------------------------------------
    # Texture upload (UI thread)

    def _clear_texture(self, tex: int) -> None:
        """Fill a texture with opaque black on the GPU."""
        if self._clear_fbo is None:
            self._clear_fbo = gl.glGenFramebuffers(1)
        last_fbo = gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING)
        last_color = gl.glGetFloatv(gl.GL_COLOR_CLEAR_VALUE)
        scissor = gl.glIsEnabled(gl.GL_SCISSOR_TEST)

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._clear_fbo)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, tex, 0)
        gl.glDisable(gl.GL_SCISSOR_TEST)
        gl.glClearColor(0.0, 0.0, 0.0, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, 0, 0)

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, int(last_fbo))
        gl.glClearColor(*last_color)
        if scissor:
            gl.glEnable(gl.GL_SCISSOR_TEST)

    def _upload_tiles(self, idx: int) -> None:
        """Replacement of the texture window's full-image upload: send only the tiles that arrived.

        The grid lives in one texture. A new page clears it once; afterwards every tile is written exactly
        once into its cell, so neither a canvas in RAM nor repeated full-texture uploads are needed.
        """
        pane = self.panes[idx]
        pane.drawn_frame = imgui.get_frame_count()
        unit = self.texture_windows[self.WINDOW_KEYS[idx]]
        page = pane.loader.page
        texture = unit._texture
        if page is None or texture is None:
            return
        if page is pane.shown and pane.partial is None and not page.fresh:
            return  # nothing new (the usual frame)

        t0 = time.perf_counter()
        last_texture = gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture.tex)

        if page is not pane.shown:
            width, height = page.canvas_size
            if tuple(texture.shape[:2]) != (height, width) or texture.is_fp:
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, width, height, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
                texture.shape = (height, width, 4)
                texture.is_fp = False
            self._clear_texture(texture.tex)
            unit.image = types.SimpleNamespace(shape=(height, width, 4))  # the window only needs the size
            unit.img_shape = [4, height, width]
            pane.shown = page
            pane.partial = None

        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)  # RGB rows are not padded to 4 bytes
        fresh = page.fresh
        in_time = True
        while in_time and (pane.partial is not None or fresh):
            k, row = pane.partial or (fresh.popleft(), 0)
            pane.partial = None
            tile = page.tiles[k]
            if tile is None:
                continue
            if not tile.flags.c_contiguous:
                tile = np.ascontiguousarray(tile)
            height, width = tile.shape[:2]
            x, y = page.cell_origin(k)
            # One call per tile, unless the tile is huge: a single upload of hundreds of megabytes would
            # freeze the window, so those are sent a few megabytes at a time and continued in the next frame.
            strip = max(1, UPLOAD_STRIP_BYTES // max(1, tile.strides[0]))
            while row < height and in_time:
                n = min(strip, height - row)
                gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, x, y + row, width, n, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, ctypes.c_void_p(tile.ctypes.data + row * tile.strides[0]))
                row += n
                in_time = time.perf_counter() - t0 <= UPLOAD_BUDGET
            if row < height:
                pane.partial = (k, row)  # the rest follows in the next frame
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 4)
        gl.glBindTexture(gl.GL_TEXTURE_2D, int(last_texture))

    def _has_uploads(self, pane: Pane) -> bool:
        page = pane.loader.page
        return page is not None and (page is not pane.shown or pane.partial is not None or bool(page.fresh))

    def _texture_window(self, idx: int, draw: typing.Callable[[], None]) -> None:
        """Texture window plus a tooltip that identifies the image under the mouse."""
        draw()

        page = self.panes[idx].shown
        if page is None or not page.items or not imgui.is_window_hovered() or imgui.is_mouse_down(0):
            return
        area = self.texture_windows[self.WINDOW_KEYS[idx]]._pannable_area
        if not area.mouse_hovers_content():
            return
        u, v = area.get_hovered_uv_image()
        if not (0.0 <= u < 1.0 and 0.0 <= v < 1.0):
            return
        k = int(v * page.spec.rows) * page.spec.cols + int(u * page.spec.cols)
        if k >= len(page.items):
            return

        item = page.items[k]
        text = f'{item.name}\n#{page.spec.start + k + 1} of {page.total}   {item.width} x {item.height}'
        if page.sizes[k] != (item.width, item.height):
            text += f'   (shown at {page.sizes[k][0]} x {page.sizes[k][1]})'
        if k in page.errors:
            text += f'\n{page.errors[k]}'
        imgui.set_tooltip(text)
        if imgui.is_mouse_clicked(2):  # middle click
            imgui.set_clipboard_text(item.name)

    # ---------------------------------------------------------------------------

    @typing.override
    def setup_state(self):
        self.states: list[UIState] = [UIState(dset=self.avail_dsets[0]) for _ in self.WINDOW_KEYS]

        self.gl_max_tex_size: int = int(gl.glGetIntegerv(gl.GL_MAX_TEXTURE_SIZE))
        self.shared.max_canvas_side = min(self.shared.max_canvas_side, self.gl_max_tex_size)

        # Tiles are uploaded one by one instead of as one big image
        for i, key in enumerate(self.WINDOW_KEYS):
            self.texture_windows[key].upload_texture = functools.partial(self._upload_tiles, i)

        self._ready = True

    @typing.override
    def pre_new_frame(self):
        if not self._ready:
            return
        if self._rescanned is not None:
            (self.avail_dsets, self.rel_avail_dsets, self.dset_sizes), self._rescanned = self._rescanned, None
            self.dset_labels = self._make_dset_labels()
        self._handle_keys()
        for i in range(len(self.states)):
            self._sync_pane(i)
        self._update_window_title()

        # Draw at full speed while something is arriving, fall back to idling afterwards. Tiles that wait for
        # a pane that is not drawn (its window is closed or hidden behind a tab) are no reason to keep drawing,
        # and neither is the background loading of neighbouring pages.
        frame = imgui.get_frame_count()
        busy = any(pane.loader.loading or (pane.drawn_frame >= frame - 1 and self._has_uploads(pane)) for pane in self.panes)
        hello_imgui.get_runner_params().fps_idling.enable_idling = not busy

    @typing.override
    def compute(self) -> dict[str, np.ndarray] | None:
        return None  # pages are loaded by the pane loaders and uploaded tile by tile

    @typing.override
    def draw_status_bar(self):
        tiles = self.shared.tiles
        imgui.text(f'Server: {self.client.host}   |   Image cache: {format_bytes(tiles.nbytes)} / {format_bytes(tiles.max_bytes)} ({len(tiles)} images)   |   Received: {format_bytes(self.client.bytes_received)}')

    # ---------------------------------------------------------------------------
    # Toolbars

    def _handle_keys(self) -> None:
        """Arrow keys turn pages; with Shift they step through the classes.

        Handled once per frame, independent of the toolbars: the keys also work while a toolbar is closed or
        hidden behind another tab. (This runs before `NewFrame`, so it sees the key state of the last frame.)
        """
        if imgui.get_frame_count() < 1 or imgui.is_any_item_active():  # not while a value is typed or dragged
            return
        shift = imgui.is_key_down(imgui.Key.left_shift) or imgui.is_key_down(imgui.Key.right_shift)
        for idx, (key_prev, key_next) in enumerate(self.PAGE_KEYS):
            state, pane = self.states[idx], self.panes[idx]
            if idx > 0 and state.follow:
                continue
            step = int(imgui.is_key_pressed(key_next, repeat=True)) - int(imgui.is_key_pressed(key_prev, repeat=True))
            if step == 0:
                continue
            if shift:
                self._step_class(idx, step)
            else:
                state.cursor = (state.cursor + step) % pane.n_pages

    def _step_class(self, idx: int, step: int) -> None:
        state, pane = self.states[idx], self.panes[idx]
        info = self.shared.catalog.peek(state.dset)
        if info is None or not pane.class_ids or state.overview:
            return
        current = pane.class_pos.get(info.class_index.get(state.class_name, 0))
        if current is not None:
            pos = (current + step) % len(pane.class_ids)
        else:
            pos = 0 if step > 0 else len(pane.class_ids) - 1  # the filter hides the current class: enter the list
        state.class_name = info.class_names[pane.class_ids[pos]]
        state.cursor = 0

    def _class_combo(self, idx: int, info: client.DatasetInfo) -> None:
        """List of the classes that pass the filter. Only the rows that are visible are submitted, so a frame
        costs the same whether the dataset has ten classes or a hundred thousand."""
        state, pane = self.states[idx], self.panes[idx]
        cur_pos = pane.class_pos.get(info.class_index.get(state.class_name, 0), -1)
        if not imgui.begin_combo(f'## Class {idx}', pane.class_labels[cur_pos] if cur_pos >= 0 else '', imgui.ComboFlags_.height_large):
            return
        clipper = imgui.ListClipper()
        clipper.begin(len(pane.class_labels))
        if cur_pos >= 0:
            clipper.include_item_by_index(cur_pos)  # lets the list open at the current class
        while clipper.step():
            for pos in range(clipper.display_start, clipper.display_end):
                imgui.push_id(pos)
                if imgui.selectable(pane.class_labels[pos], pos == cur_pos)[0]:
                    state.class_name = info.class_names[pane.class_ids[pos]]
                    state.cursor = 0
                if pos == cur_pos:
                    imgui.set_item_default_focus()
                imgui.pop_id()
        imgui.end_combo()

    @pyviewer_extended.dockable
    def toolbar_0(self):
        self.toolbar_impl(0)

    @pyviewer_extended.dockable
    def toolbar_1(self):
        self.toolbar_impl(1)

    def toolbar_impl(self, idx: int):
        state, pane = self.states[idx], self.panes[idx]
        info = self.shared.catalog.peek(state.dset)
        following = idx > 0 and state.follow

        if idx > 0:
            state.follow = imgui.checkbox('Follow the first pane', state.follow)[1]
            imgui.set_item_tooltip('Mirror class, page and grid of the first pane (dataset, resolution and color map stay independent)')

        # ---------------------------------------------------------------------------------------------------
        imgui.separator()

        imgui.begin_disabled(following)
        clamp = imgui.SliderFlags_.always_clamp  # also what is typed after Ctrl + click
        state.H = imgui.slider_int('H', state.H, 1, GRID_MAX, flags=clamp)[1]
        state.W = imgui.slider_int('W', state.W, 1, GRID_MAX, flags=clamp)[1]
        imgui.end_disabled()

        # ---------------------------------------------------------------------------------------------------
        # Dataset path
        imgui.separator_text('Datasets')

        cur_dset_id = self.avail_dsets.index(state.dset) if state.dset in self.avail_dsets else 0
        imgui.set_next_item_width(-1)
        dset_id = imgui.combo(f'## Dataset {idx}', current_item=cur_dset_id, items=self.dset_labels)[1]
        state.dset = self.avail_dsets[min(dset_id, len(self.avail_dsets) - 1)]

        if imgui.small_button(f'Rescan## {idx}'):
            self._refresh_dsets()
        imgui.set_item_tooltip('Search the base directories again and re-open the datasets')
        if self.list_error is not None:
            imgui.push_style_color(imgui.Col_.text, COLOR_ERROR)
            imgui.text_wrapped(self.list_error)
            imgui.pop_style_color()

        # ---------------------------------------------------------------------------------------------------
        # Classes
        imgui.separator_text('Classes')

        imgui.begin_disabled(following)
        state.overview = imgui.checkbox(f'Overview (one image per class)## {idx}', state.overview)[1]

        if state.overview:
            imgui.set_next_item_width(-imgui.calc_text_size('Instance').x - imgui.get_style().item_inner_spacing.x)
            state.instance = imgui.slider_int(f'Instance## {idx}', state.instance + 1, 1, pane.max_instances, flags=clamp)[1] - 1
        elif info is not None:
            imgui.set_next_item_width(-1)
            state.class_filter = imgui.input_text_with_hint(f'## Class filter {idx}', 'Filter classes ...', state.class_filter)[1]

            if imgui.arrow_button(f'## Previous class {idx}', imgui.Dir.left):
                self._step_class(idx, -1)
            imgui.same_line()
            if imgui.arrow_button(f'## Next class {idx}', imgui.Dir.right):
                self._step_class(idx, +1)
            imgui.same_line()

            imgui.set_next_item_width(-1)
            if pane.class_ids:
                self._class_combo(idx, info)
            else:
                imgui.text_disabled('No class matches the filter')

        # Page
        imgui.set_next_item_width(-imgui.calc_text_size('Page').x - imgui.get_style().item_inner_spacing.x)
        state.cursor = imgui.slider_int(f'Page## {idx}', state.cursor + 1, 1, pane.n_pages, flags=clamp)[1] - 1
        imgui.end_disabled()

        # ---------------------------------------------------------------------------------------------------
        imgui.separator_text('Resolution')

        imgui.set_next_item_width(-1)
        state.max_side_id = imgui.combo(f'## Resolution {idx}', state.max_side_id, MAX_SIDE_LABELS)[1]
        imgui.set_item_tooltip('Images larger than this are downscaled on the server: less data to transfer, less memory')

        # ---------------------------------------------------------------------------------------------------
        imgui.separator_text('Color map')

        imgui.set_next_item_width(-1)
        state.cmap_id = imgui.combo(f'## Color map {idx}', state.cmap_id, CMAPS)[1]

        # ---------------------------------------------------------------------------------------------------
        imgui.separator_text('Info')

        page = pane.loader.page
        if info is not None:
            imgui.text_wrapped(f'{len(info.class_names):,} classes, {info.n_images:,} images, {format_bytes(info.file_size)}')
        if page is not None and page.items:
            imgui.text_wrapped(f'Showing {page.spec.start + 1} - {page.spec.start + len(page.items)} of {page.total:,}, cell {page.cell_w} x {page.cell_h} px')
            if page.max_side != page.spec.max_side:
                imgui.text_wrapped(f'Downscaled to {page.max_side} px to fit the maximum texture size')
            if page.seconds is not None:
                source = f'{page.n_fetched} images ({format_bytes(page.bytes_fetched)}) from the server' if page.n_fetched else 'from the cache'
                imgui.text_wrapped(f'Loaded in {page.seconds * 1e3:.0f} ms, {source}')
            if page.errors:
                imgui.text_colored(COLOR_ERROR, f'{len(page.errors)} images could not be read')
        if info is not None and info.meta and imgui.tree_node(f'dataset.json## {idx}'):
            for key, value in info.meta.items():
                imgui.text_wrapped(f'{key}: {value}')
            imgui.tree_pop()

        if imgui.button(f'Save grid as PNG## {idx}'):
            self._save_grid(idx)
        if pane.message:
            imgui.text_wrapped(pane.message)

        # ---------------------------------------------------------------------------------------------------
        imgui.separator()

        error = self.shared.catalog.error(state.dset) or pane.loader.error
        if error is not None:
            imgui.push_style_color(imgui.Col_.text, COLOR_ERROR)
            imgui.text_wrapped(error)
            imgui.pop_style_color()
            if imgui.button(f'Retry## {idx}'):
                self.shared.catalog.invalidate(state.dset)
                pane.loader.retry()
        elif info is None:
            imgui.text('Opening dataset ...')
        elif pane.loader.loading:
            if page is not None and page.spec == pane.loader.wanted:
                imgui.progress_bar(page.progress, (-1, 0))
            else:
                imgui.progress_bar(0.0, (-1, 0), 'Loading ...')  # the pane still shows the previous page

    @typing.override
    def setup_docking_layout(self, layout_funcs):
        # Graceful initial layout ----------------------------------------------------------------------------------------------------------------
        # Window layout
        #   + ---------------------------- + ---------------------------- + ---------------------------- +
        #   |                              |                              |                              |
        #   + 'toolbar_0'                  +                              +                              |
        #   |                              |                              |                              |
        #   + ---------------------------- + 'Main Window 0'              + 'Main Window 1'              |
        #   |                              |                              |                              |
        #   | 'toolbar_1'                  |                              |                              |
        #   |                              |                              |                              |
        #   + ---------------------------- + ---------------------------- + ---------------------------- +
        #
        # Dockspace names
        #   + ---------------------------- + ---------------------------- + ---------------------------- +
        #   |                              |                              |                              |
        #   + 'MainDockSpace'              +                              +                              |
        #   |                              |                              |                              |
        #   + ---------------------------- + 'Dock01'                     + 'Docke02'                    |
        #   |                              |                              |                              |
        #   | 'Dock10'                     |                              |                              |
        #   |                              |                              |                              |
        #   + ---------------------------- + ---------------------------- + ---------------------------- +

        splits = [
            # autopep8: off
            # Split colomns first
            mtv.hello_imgui.DockingSplit('MainDockSpace', 'Dock01', imgui.Dir.right, ratio_=5/6),
            mtv.hello_imgui.DockingSplit(       'Dock01', 'Dock02', imgui.Dir.right, ratio_=1/2),

            # Next, along row
            mtv.hello_imgui.DockingSplit('MainDockSpace', 'Dock10',  imgui.Dir.down, ratio_=1/2),
            # autopep8: on
        ]

        title_to_dockspace_name = {
            # autopep8: off
            'toolbar_0' : 'MainDockSpace', self.KEY_MAIN_WINDOW_0: 'Dock01', self.KEY_MAIN_WINDOW_1: 'Dock02',
            'toolbar_1' :        'Dock10',
            # autopep8: on
        }

        def gui_function(f):
            # Texture windows additionally show which image is under the mouse
            if f._title in self.WINDOW_KEYS:
                return functools.partial(self._texture_window, self.WINDOW_KEYS.index(f._title), f)
            return f

        windows = [mtv.hello_imgui.DockableWindow(f._title, title_to_dockspace_name[f._title], gui_function(f), can_be_closed_=True) for f in layout_funcs]

        return splits, windows


# ---------------------------------------------------------------------------
# Entry point


def _exit_on_signal(signum, frame) -> typing.NoReturn:
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser('Dataset Visualizer', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--host', type=str, default='standalone', help='Ip address (e.g. `192.168.0.8:54482`) of the host server. If `standalone`, a new server will be launched on your local machine.')
    parser.add_argument('--cache-mb', type=int, default=1024, help='Memory budget for decoded images kept for fast paging, in MiB.')
    parser.add_argument('--no-prefetch', action='store_true', help='Do not load the neighbouring pages in the background.')
    parser.add_argument('--out-dir', type=str, default='.', help='Directory for images saved with "Save grid as PNG".')
    parser.add_argument('base_dirs', type=str, nargs='+', help='Base directories to search for zip-format datasets.')
    args = parser.parse_args()

    # `kill` or a closed terminal ends the program like closing the window does, clean-up included
    for name in ('SIGTERM', 'SIGHUP'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _exit_on_signal)

    server_proc: subprocess.Popen | None = None
    try:
        if args.host == 'standalone':
            server_proc, host = local_server.launch()
            base_dirs = [os.path.abspath(d) for d in args.base_dirs]  # the local server may run in another directory
        else:
            host = args.host
            base_dirs = args.base_dirs

        # Fail early, with a readable message, before any window is opened
        dset_client = client.DatasetClient(host)
        try:
            dset_client.health()
            dsets = dset_client.get_available_dsets(base_dirs)
        except client.ServerError as e:
            sys.exit(f'[Error] {e}')
        if len(dsets[0]) == 0:
            sys.exit(f'[Error] No datasets found in {base_dirs}')

        # ------------------------------------------------------------------------------
        # Main ui (returns when the window is closed)

        DatasetViewer(base_dirs, dset_client, dsets, cache_bytes=args.cache_mb << 20, prefetch=not args.no_prefetch, out_dir=args.out_dir)

    finally:
        # ------------------------------------------------------------------------------
        # Clean up

        if server_proc is not None:
            local_server.stop(server_proc)

    print('Bye!')


if __name__ == '__main__':
    main()

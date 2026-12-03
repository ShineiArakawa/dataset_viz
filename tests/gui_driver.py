"""Scripted run of the real viewer window: drives the UI state and compares what is on the GPU with the pages.

Not collected by pytest; `tests/test_gui.py` runs it in a subprocess (it needs a display and opens a window):

    python tests/gui_driver.py DIRECTORY_WITH_a.zip_AND_b.zip OUTPUT_DIRECTORY
"""

import os
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import OpenGL.GL as gl
from imgui_bundle import hello_imgui, imgui

import lib.client as client
import lib.loader as loader
import lib.local_server as local_server
import viz

STEP_TIMEOUT = 60.0  # seconds a single step may take before the run counts as hung
SETTLE_TIME = 0.3  # seconds a state has to be on screen before it is checked


def read_texture(tex: int, width: int, height: int) -> np.ndarray:
    gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
    data = gl.glGetTexImage(gl.GL_TEXTURE_2D, 0, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 4)
    gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
    return np.frombuffer(data, np.uint8).reshape(height, width, 3)


N_STEPS = 13


class Driver(viz.DatasetViewer):
    step = 0
    t_step: float | None = None
    failed = False
    queue: list = []  # input events still to be sent, one per frame
    hidden: frozenset = frozenset()  # panes whose window is not drawn
    combo_rect: tuple | None = None  # where the class list of the first pane is on screen
    popup_open = False
    saw_partial = False  # a tile was uploaded over more than one frame

    def settled(self) -> bool:
        for i, pane in enumerate(self.panes):
            page = pane.loader.page
            if pane.loader.busy or pane.loader.error or page is None or not page.done:
                return False
            if i not in self.hidden and (page.fresh or pane.partial is not None or pane.shown is not page):
                return False
        return True

    def _class_combo(self, idx, info):
        super()._class_combo(idx, info)
        if idx == 0:
            self.popup_open = imgui.is_popup_open('', imgui.PopupFlags_.any_popup_id | imgui.PopupFlags_.any_popup_level)
            if not self.popup_open:
                lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                self.combo_rect = (lo.x, lo.y, hi.x, hi.y)

    def _upload_tiles(self, idx):
        super()._upload_tiles(idx)
        self.saw_partial |= self.panes[idx].partial is not None

    def window_of(self, idx: int):
        return hello_imgui.get_runner_params().docking_params.dockable_window_of_name(self.WINDOW_KEYS[idx])

    def verify(self, label: str) -> None:
        """The texture of every pane must hold exactly the tiles of its page, each in its cell."""
        for i, pane in enumerate(self.panes):
            page = pane.shown
            width, height = page.canvas_size
            texture = self.texture_windows[self.WINDOW_KEYS[i]]._texture
            same = np.array_equal(read_texture(texture.tex, width, height), loader.compose_canvas(page))
            print(f'[{label}] pane {i}: {len(page.items)} images, texture {width} x {height}, matches the page: {same}')
            if not same or page.errors:
                self.failed = True

    def pre_new_frame(self):
        super().pre_new_frame()
        try:
            self.script()
        except Exception:
            traceback.print_exc()
            self.failed = True
            hello_imgui.get_runner_params().app_shall_exit = True

    def tap(self, *keys) -> None:
        io = imgui.get_io()
        for key in keys:
            io.add_key_event(key, True)
        self.queue = [lambda: [io.add_key_event(key, False) for key in reversed(keys)]]

    def click(self, x: float, y: float) -> None:
        io = imgui.get_io()
        io.add_mouse_pos_event(x, y)
        self.queue = [lambda: io.add_mouse_button_event(0, True), lambda: io.add_mouse_button_event(0, False), lambda: None, lambda: None]

    def script(self) -> None:
        now = time.perf_counter()
        if self.t_step is None:
            self.t_step = now
        if now - self.t_step > STEP_TIMEOUT:
            raise RuntimeError(f'step {self.step} did not settle: loader errors {[p.loader.error for p in self.panes]}, catalog errors {[self.shared.catalog.error(s.dset) for s in self.states]}')
        if self.queue:
            self.queue.pop(0)()
            return
        if not self.settled() or now - self.t_step < SETTLE_TIME:
            return

        first, second = self.states
        dset_a = next(d for d in self.avail_dsets if d.endswith('a.zip'))
        dset_b = next(d for d in self.avail_dsets if d.endswith('b.zip'))

        if self.step == 0:
            assert first.dset == dset_a and first.class_name == 'c0'
            self.verify('first class, 8 x 8')
            assert len(self.panes[0].shown.items) == 40
            first.H = first.W = 4
            first.cursor = 1
            second.overview, second.cmap_id, second.H, second.W = True, viz.CMAPS.index('viridis'), 3, 5
        elif self.step == 1:
            self.verify('second page 4 x 4 | overview with color map')
            assert self.panes[0].shown.spec.start == 16 and self.panes[1].shown.spec.view == 'overview'
            assert len(self.panes[1].shown.items) == 12 and self.panes[1].shown.spec.cmap == 'viridis'
            first.max_side_id = viz.MAX_SIDES.index(64)
            second.dset, second.overview, second.cmap_id = dset_b, False, 0
        elif self.step == 2:
            self.verify('thumbnails | other dataset')
            assert self.panes[0].shown.cell_w == 64 and self.panes[1].shown.cell_w == 48
            assert second.class_name == 'x'  # 'c0' does not exist in the other dataset: first class
            self.tap(imgui.Key.down_arrow)
        elif self.step == 3:
            assert first.cursor == 2, first.cursor  # one page further
            self.tap(imgui.Key.left_shift, imgui.Key.down_arrow)
        elif self.step == 4:
            assert (first.class_name, first.cursor) == ('c1', 0), (first.class_name, first.cursor)  # next class
            self.verify('next class by keyboard')
            second.dset, second.follow = dset_a, True
        elif self.step == 5:
            assert (second.class_name, second.cursor, second.H, second.W) == (first.class_name, first.cursor, first.H, first.W)
            self.verify('second pane follows the first')
            first.class_filter = 'c1'
            self._save_grid(0)
        elif self.step == 6:
            assert [self.panes[0].class_labels[i].split()[0] for i in range(3)] == ['c1', 'c10', 'c11'], self.panes[0].class_labels
            assert self.panes[0].message.startswith('Saved'), self.panes[0].message
            assert any(name.endswith('.png') for name in os.listdir(self.out_dir))
            first.class_filter = ''
            first.H, first.W = 0, 99  # what Ctrl + click on a slider lets one type
        elif self.step == 7:
            assert (first.H, first.W) == (1, 16), (first.H, first.W)
            self.verify('grid size is clamped')
            x0, y0, x1, y1 = self.combo_rect
            self.click((x0 + x1) / 2, (y0 + y1) / 2)  # open the class list
        elif self.step == 8:
            assert self.popup_open, 'the class list did not open'
            style = imgui.get_style()
            x0, y0, x1, y1 = self.combo_rect
            line = imgui.get_text_line_height()
            self.click((x0 + x1) / 2, y1 + style.window_padding.y + 5 * (line + style.item_spacing.y) + line / 2)  # sixth row
        elif self.step == 9:
            assert not self.popup_open and first.class_name != 'c1' and first.cursor == 0, (self.popup_open, first.class_name, first.cursor)
            print(f'picked {first.class_name!r} from the class list')
            self.verify('class picked from the list')
            # A pane that is not drawn: its tiles wait, and that must not keep the program from idling
            self.window_of(1).is_visible = False
            self.hidden = frozenset({1})
            second.follow, second.cmap_id = False, viz.CMAPS.index('magma')
        elif self.step == 10:
            assert self._has_uploads(self.panes[1]), 'the hidden pane was drawn'
            assert hello_imgui.get_runner_params().fps_idling.enable_idling, 'waiting tiles of a hidden pane keep the program busy'
            self.window_of(1).is_visible = True
            self.hidden = frozenset()
        elif self.step == 11:
            assert self.panes[1].shown.spec.cmap == 'magma'
            self.verify('hidden pane catches up when it is shown again')
            viz.UPLOAD_BUDGET = 0.0  # one strip per frame, so that the upload has to be continued
            first.dset, first.H, first.W, first.max_side_id = next(d for d in self.avail_dsets if d.endswith('big.zip')), 1, 2, 0
        elif self.step == 12:
            assert self.panes[0].shown.canvas_size == (4800, 1800), self.panes[0].shown.canvas_size
            assert self.saw_partial, 'the large tiles were uploaded in one piece'
            self.verify('large tiles uploaded in strips')
            hello_imgui.get_runner_params().app_shall_exit = True
        self.step += 1
        self.t_step = now


def main(data_dir: str, out_dir: str) -> int:
    server_proc, host = local_server.launch()
    try:
        dset_client = client.DatasetClient(host)
        dset_client.health()
        dsets = dset_client.get_available_dsets([data_dir])
        ui = Driver([data_dir], dset_client, dsets, cache_bytes=256 << 20, prefetch=True, out_dir=out_dir)  # returns when the window closes
        ok = not ui.failed and ui.step == N_STEPS
        print('RESULT:', 'OK' if ok else f'FAILED at step {ui.step}')
        return 0 if ok else 1
    finally:
        local_server.stop(server_proc)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))

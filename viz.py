"""Dataset visualizer
"""

# isort: skip_file
from __future__ import annotations

import argparse
import concurrent.futures as futures
import copy
import dataclasses
import hashlib
import itertools
import json
import os
import pathlib
import socket
import time
import typing

import torch  # Include torch before pyviewer_extended

import cachetools
import numpy as np
import OpenGL.GL as gl
import pydantic
import pyviewer_extended
import pyviewer_extended.multi_textures_viewer as mtv
import torch.nn.functional as F
import typing_extensions
from imgui_bundle import hello_imgui, imgui  # type: ignore

import lib.client as client
import lib.cmap as cmap

# autopep8: on

device = 'cuda' if torch.cuda.is_available() else 'cpu'

WINDOW_TITLE = 'Dataset Visulizer'


def pad_to_size(x: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    pad_h = max(target_h - h, 0)
    pad_w = max(target_w - w, 0)
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)


# ---------------------------------------------------------------------------
# Data classes


@pydantic.dataclasses.dataclass
class UIState:
    # autopep8: off
    dset              : str
    class_name        : str
    cursor            : int = 0
    H                 : int = 8
    W                 : int = 8
    cmap_id           : int = 0  # No color map
    # autopep8: on

    def deterministic_hash(self) -> str:
        """Compute a deterministic hash of the UI state, which is stable across sessions.
        """
        state_bytes = json.dumps(dataclasses.asdict(self)).encode()
        return hashlib.sha256(state_bytes).hexdigest()


@pydantic.dataclasses.dataclass
class DatasetState:
    dset_file: str | None
    files: dict[str, list[str]]

    classes: list[str] | None = None

    def __post_init__(self):
        self.classes = sorted(list(self.files.keys()))


@pydantic.dataclasses.dataclass(config=pydantic.config.ConfigDict(arbitrary_types_allowed=True))
class RenderState:
    last_ui_state: UIState

    # Inputs
    order: list[tuple[int, int]]
    i: int
    start_idx: int
    end_idx: int
    img_size: tuple[int, int]

    # Outputs
    output: torch.Tensor | None

    flip_order: bool = False


CMAPS = ['Off'] + sorted(list(cmap.available_color_maps()))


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
    # autopep8: on

    def __init__(self, base_dirs: list[str], host: str):
        self.base_dirs: str = base_dirs

        self._avail_dsets: list[str] | None = None  # Lazy initialization
        self._rel_avail_dsets: list[str] | None = None  # Lazy initialization

        self.worker_pool = client.ClientWorkerPool([host,])

        self._dset_state_cache = cachetools.FIFOCache(maxsize=32)

        self.error_msg: str | None = None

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
            with_font_awesome=True,
        )

    def _fetch_avail_dsets(self) -> None:
        def get_avail_dsets_task(worker: client.ClientWorker):
            return worker.get_available_dsets(self.base_dirs)

        future = self.worker_pool.submit(get_avail_dsets_task)
        ret = future.result(timeout=60.0)

        self._avail_dsets = ret[0]
        self._rel_avail_dsets = ret[1]

    @property
    def avail_dsets(self) -> list[str]:
        if self._avail_dsets is None:
            self._fetch_avail_dsets()
        return self._avail_dsets

    @property
    def rel_avail_dsets(self) -> list[str]:
        if self._rel_avail_dsets is None:
            self._fetch_avail_dsets()
        return self._rel_avail_dsets

    def _get_dset_state(self, dset_file: str) -> DatasetState:
        if dset_file not in self._dset_state_cache:
            def get_files_task(worker: client.ClientWorker):
                return worker.get_file_tree(dset_file, ext_filter=['.png', '.jpg'])

            future = self.worker_pool.submit(get_files_task)
            files: dict[str, list[str]] = future.result(timeout=60.0)

            self._dset_state_cache[dset_file] = DatasetState(dset_file=dset_file, files=files)

        return self._dset_state_cache[dset_file]

    def _get_lds(self, W, H):
        """Low discrepancy ordering"""
        def phi(d, iter=20):
            x = 2.0
            for _ in range(iter):
                x = pow(1+x, 1/(d+1))
            return x
        phis = [1/phi(2), 1/phi(2)**2]  # inverse powers of plastic number

        def R2(i: int, dim: int):
            return (phis[dim] * i) % 1

        pos = []  # ordering, (x, y)
        occ = np.zeros([W, H], dtype=np.int8)
        i = 0
        while len(pos) < W * H:
            x = np.floor(W * R2(i, 0)).astype(np.int32)  # strictly < W
            y = np.floor(H * R2(i, 1)).astype(np.int32)
            i += 1
            if not occ[x, y]:
                occ[x, y] = 1
                pos.append((x, y))

        return pos

    def _set_window_title(self, states: list[UIState], dset_states: list[DatasetState]) -> None:
        title = WINDOW_TITLE

        for i in range(len(states)):
            num_imgs_per_page = states[i].H * states[i].W
            num_pages = (len(dset_states[i].files[self.states[i].class_name]) + num_imgs_per_page - 1) // num_imgs_per_page
            title += f' - {states[i].class_name} {states[i].cursor + 1} / {num_pages}'

        self.set_window_title(title)

    # ---------------------------------------------------------------------------

    def render(self, worker: client.ClientWorker, *args, **kargs) -> torch.Tensor:
        return worker.render(*args, **kargs)

    # ---------------------------------------------------------------------------

    @typing_extensions.override
    def setup_state(self):
        assert len(self.avail_dsets) > 0, f'No datasets found in {self.base_dirs}'
        init_dset_state = self._get_dset_state(self.avail_dsets[0])

        assert len(init_dset_state.classes) > 0, f'No classes found in {init_dset_state.dset_file}'

        self.states: list[UIState] = [
            UIState(dset=init_dset_state.dset_file, class_name=init_dset_state.classes[0]),
            UIState(dset=init_dset_state.dset_file, class_name=init_dset_state.classes[0]),
        ]

        self.render_cache: dict[str, torch.Tensor] = cachetools.FIFOCache(maxsize=256)

        self.dset_states: list[DatasetState] = [copy.deepcopy(init_dset_state), copy.deepcopy(init_dset_state)]
        self.render_states: list[RenderState] = [None, None]

        self.gl_max_tex_size: int = gl.glGetIntegerv(gl.GL_MAX_TEXTURE_SIZE)

    @typing_extensions.override
    def compute(self) -> dict[str, np.ndarray]:
        # Detach
        states = copy.deepcopy(self.states)

        # Fetch latest dataset
        for i in range(len(states)):
            if self.dset_states[i] is None or self.dset_states[i].dset_file != states[i].dset or states[i].class_name not in self.dset_states[i].classes:
                self.dset_states[i] = self._get_dset_state(states[i].dset)
                return None  # Next loop

        # Detach
        dset_states = self.dset_states

        # Check if the parameters have changed
        for i in range(len(states)):
            if self.render_states[i] is None or self.render_states[i].last_ui_state != states[i]:
                # ------------------------------------------
                # Fetch max image size
                num_imgs = states[i].H * states[i].W
                start_idx = num_imgs * states[i].cursor
                end_idx = min(start_idx + num_imgs, len(dset_states[i].files[states[i].class_name]))
                file_names = dset_states[i].files[states[i].class_name][start_idx:end_idx]
                rel_paths = [f'{states[i].class_name}/{file_name}' for file_name in file_names]

                def fetch_img_size_task(worker: client.ClientWorker):
                    return worker.get_max_img_size(dset_states[i].dset_file, rel_paths)

                future = self.worker_pool.submit(fetch_img_size_task)
                max_img_size = future.result(timeout=60.0)

                entire_h = max_img_size[1] * states[i].H
                entire_w = max_img_size[0] * states[i].W
                if entire_h > self.gl_max_tex_size or entire_w > self.gl_max_tex_size:
                    self.error_msg = f'The entire image size ({entire_h}, {entire_w}) exceeded OpenGL maximum texture size ({self.gl_max_tex_size}, {self.gl_max_tex_size}). Please reduce the number of images.'
                    return
                else:
                    self.error_msg = None

                # ------------------------------------------
                # Compute order
                order_all = self._get_lds(states[i].W, states[i].H)
                order = []
                for x, y in order_all:
                    idx = y * states[i].W + x
                    if start_idx + idx < len(dset_states[i].files[states[i].class_name]):
                        order.append((x, y))
                if self.render_states[i] is not None and self.render_states[i].flip_order:
                    order.reverse()

                # ------------------------------------------
                # Update render state
                self.render_states[i] = RenderState(
                    last_ui_state=states[i],
                    order=order,
                    flip_order=False,
                    i=0,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    img_size=max_img_size,
                    output=torch.zeros(
                        (entire_h, entire_w, 3),
                        dtype=torch.float32,
                        device=device
                    ),
                )

        def compute_task(
            worker: client.ClientWorker,
            state: UIState,
            render_state: RenderState,
            dset_state: DatasetState,
            i: int,
            state_id: str
        ) -> tuple[torch.Tensor, tuple[int, int, int]]:
            assert i < len(render_state.order)
            coord = render_state.order[i]

            x, y = coord
            idx = y * state.W + x

            # Run and add output to cache
            s_hash = f'{state.deterministic_hash()}_{i}'
            if s_hash not in self.render_cache:
                if i == 0:
                    # Show black image
                    self.texture_windows.update_image(**{self.WINDOW_KEYS[state_id]: render_state.output})

                file_name = dset_state.files[state.class_name][start_idx + idx]
                img = self.render(worker, dset_file=dset_state.dset_file, rel_path=f'{state.class_name}/{file_name}')
                if img is None:
                    return None  # early out (state change) or worker died
                self.render_cache[s_hash] = img.detach().cpu()

            # Get output
            img = self.render_cache[s_hash].to(device)

            # Color map
            if state.cmap_id != 0:  # 0 is Off
                if img.ndim == 3:
                    img = img.mean(dim=0)
                img = cmap.apply_color_map(img, color_map_type=CMAPS[state.cmap_id])  # [h, w, 3]
                img = img.permute(2, 0, 1)

            # zero-padding
            img = pad_to_size(img, target_h=render_state.img_size[1], target_w=render_state.img_size[0]).permute(1, 2, 0)

            return img, coord, state_id

        if all([self.render_states[i].i == len(self.render_states[i].order) for i in range(len(states))]):
            return None

        assert self.worker_pool.num_active() > 0, 'No workers online'
        temp_futs: list[list[futures.Future]] = []
        for i_window in range(len(states)):
            temp_futs.append([])
            for i in range(self.render_states[i_window].i, self.render_states[i_window].end_idx - self.render_states[i_window].start_idx):
                temp_futs[i_window].append(self.worker_pool.submit(compute_task, states[i_window], self.render_states[i_window], dset_states[i_window], i, i_window))

        futs: list[futures.Future] = [x for pair in itertools.zip_longest(*temp_futs, fillvalue=None) for x in pair if x is not None]

        # Busy loop in order to react to UI changes quickly
        n_total = len(futs)
        while len(futs) > 0:
            progress = 1 - len(futs) / n_total
            self.set_window_title(f'Rendering: {progress:.1%}')

            # UI has changed => early out
            for i_state in range(len(states)):
                if self.render_states[i_state].last_ui_state != self.states[i_state]:
                    self.worker_pool.clear_tasks(block=False)  # non-blocking, stray results removed in next iteration

                    # Flip rendering order
                    for j_state in range(len(states)):
                        if j_state != i_state:
                            self.render_states[j_state].flip_order = True

                    return None

            # Next finished task
            f = next((f for f in futs if f.done()), None)
            if f is None:
                time.sleep(20/1000)  # 20ms
                continue

            futs.remove(f)
            ret = f.result()

            if ret is not None:
                img: torch.Tensor = ret[0]
                x, y = ret[1]
                state_id: int = ret[2]

                # Insert to grid
                w, h = self.render_states[state_id].img_size
                self.render_states[state_id].output[y * h:(y + 1) * h, x * w:(x + 1) * w, :] = img
                self.texture_windows.update_image(**{self.WINDOW_KEYS[state_id]: self.render_states[state_id].output})

        self._set_window_title(states, dset_states)

        # Sanity
        assert self.worker_pool.task_queue.empty()

        # All done
        for i_state in range(len(states)):
            self.render_states[i_state].i = len(self.render_states[i_state].order)

        return self.texture_windows.update_image(**{self.KEY_MAIN_WINDOW_0: self.render_states[0].output, self.KEY_MAIN_WINDOW_1: self.render_states[1].output})

    @pyviewer_extended.dockable
    def toolbar_0(self):
        state = self.states[0]
        dset_state = self.dset_states[0]

        class_names = sorted(list(dset_state.files.keys()))

        # ---------------------------------------------------------------------------------------------------
        # Keyboard callbacks

        is_any_item_active = imgui.is_any_item_active()

        if not is_any_item_active and state.class_name in class_names:  # Except when inputting values ...
            num_imgs_per_page = state.H * state.W
            num_pages = (len(dset_state.files[state.class_name]) + num_imgs_per_page - 1) // num_imgs_per_page

            if self.keyhit(imgui.Key.down_arrow):
                # Next image
                state.cursor = (state.cursor + 1) % num_pages
            elif self.keyhit(imgui.Key.up_arrow):
                state.cursor = (state.cursor - 1) % num_pages

        self.toolbar_impl(state, class_names, 0)

    @pyviewer_extended.dockable
    def toolbar_1(self):
        state = self.states[1]
        dset_state = self.dset_states[1]

        class_names = sorted(list(dset_state.files.keys()))

        # ---------------------------------------------------------------------------------------------------
        # Keyboard callbacks

        is_any_item_active = imgui.is_any_item_active()

        if not is_any_item_active and state.class_name in class_names:  # Except when inputting values ...
            num_imgs_per_page = state.H * state.W
            num_pages = (len(dset_state.files[state.class_name]) + num_imgs_per_page - 1) // num_imgs_per_page

            if self.keyhit(imgui.Key.right_arrow):
                # Next image
                state.cursor = (state.cursor + 1) % num_pages
            elif self.keyhit(imgui.Key.left_arrow):
                state.cursor = (state.cursor - 1) % num_pages

        self.toolbar_impl(state, class_names, 1)

    def toolbar_impl(self, state: UIState, class_names: list[str], idx: int):
        # ---------------------------------------------------------------------------------------------------
        imgui.separator()

        state.H = imgui.slider_int('H', state.H, 1, 16)[1]
        state.W = imgui.slider_int('W', state.W, 1, 16)[1]

        # ---------------------------------------------------------------------------------------------------
        # Dataset path
        imgui.separator_text('Datasets')

        if self.avail_dsets is not None:
            dset_items = self.rel_avail_dsets
            cur_dset_id = self.avail_dsets.index(state.dset) if state.dset in self.avail_dsets else 0
            imgui.set_next_item_width(-1)
            dset_id = imgui.combo(f'## Dataset {idx}', current_item=cur_dset_id, items=dset_items)[1]
            state.dset = self.avail_dsets[dset_id]

        # Classes
        imgui.separator_text('Classes')

        if len(class_names) > 0:
            class_name = state.class_name
            cur_cls_id = class_names.index(class_name) if class_name in class_names else 0
            imgui.set_next_item_width(-1)
            cls_id = imgui.combo(f'## Class {idx}', cur_cls_id, items=class_names)[1]
            state.class_name = class_names[min(cls_id, len(class_names) - 1)]
            if cur_cls_id != cls_id:
                state.cursor = 0

        # ---------------------------------------------------------------------------------------------------
        imgui.separator_text('Color map')

        state.cmap_id = imgui.combo(f'## Color map {idx}', state.cmap_id, CMAPS)[1]

        # ---------------------------------------------------------------------------------------------------
        imgui.separator()

        if self.error_msg is not None:
            imgui.text_colored((255, 0, 0, 255), self.error_msg)

    @typing_extensions.override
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

        windows = [mtv.hello_imgui.DockableWindow(f._title, title_to_dockspace_name[f._title], f, can_be_closed_=True) for f in layout_funcs]

        return splits, windows


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Dataset Visualizer', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--host', type=str, default='standalone', help='Ip address (e.g. `192.168.0.8:54482`) of the host server. If `standalone`, a new server will be launched on your local machine.')
    parser.add_argument('base_dirs', type=str, nargs='+', help='Base directories to search for zip-format datasets.')
    args = parser.parse_args()

    server_proc: subprocess.Popen = None

    if args.host == 'standalone':
        server_hostname = '0.0.0.0'
        server_port = 54482

        import subprocess
        import sys

        server_cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "datasets.viz.server:app",
            "--host",
            server_hostname,
            "--port",
            str(server_port),
            "--workers",
            "4",
        ]

        # Start uvicorn as a fully detached child with valid stdio so workers can inherit stdin
        server_proc = subprocess.Popen(
            server_cmd,
            stdin=subprocess.PIPE,              # ensure a valid fd exists
            stdout=subprocess.PIPE,             # capture logs if needed
            stderr=subprocess.STDOUT,
            start_new_session=True,             # detach from this session
            text=True,
            bufsize=1,
            encoding='utf-8',
        )

        client_hostname = '127.0.0.1'
        client_port = server_port

        host = f'{client_hostname}:{client_port}'

        # Wait for port
        is_ready = False
        timeout = 30.0
        start = time.time()
        while True:
            try:
                with socket.create_connection((client_hostname, client_port), timeout=1):
                    is_ready = True
                    break
            except OSError:
                if time.time() - start >= timeout:
                    break
                time.sleep(0.2)

        if not is_ready:
            print(f'[Error]')
            print(f'# STDOUT -----------------------------------------------------------------------------')
            print(server_proc.stdout.read())
            raise TimeoutError(f"Server at {client_hostname}:{client_port} not ready after {timeout} seconds")
    else:
        host = args.host

    # ------------------------------------------------------------------------------
    # Main ui

    ui = DatasetViewer(args.base_dirs, host)

    # ------------------------------------------------------------------------------
    # Clean up

    if server_proc is not None:
        server_proc.kill()

    print('Bye!')

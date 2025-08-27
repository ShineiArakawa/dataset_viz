import asyncio
import glob
import json
import os
import signal
import threading
import time
import zipfile

import cachetools
import fastapi
import natsort
import numpy as np
import PIL.Image

import lib.schema as schema
import lib.utils as utils

PIL.Image.init()


# --------------------------------------------------------------------------------------------------------------------------------
# Thread-safe access to zipped image files

class SafeZippedImageFile:
    _lock = asyncio.Lock()

    def __init__(self, file_path: str):
        self._zip = zipfile.ZipFile(file_path, mode='r')
        self._file_path = file_path

        with self._zip.open('dataset.json') as file:
            dataset_state = json.load(file)

            # Image paths
            self._file_list: list[str] = natsort.natsorted(list(dataset_state['labels'].keys()))

            # Image size
            self._img_sizes: dict[str, tuple[int, int]] = {}
            for img_path in self._file_list:
                img_size = dataset_state['shapes'][img_path]
                self._img_sizes[img_path] = (img_size[1], img_size[0])  # Flip

    def __del__(self):
        if self._zip is not None:
            self._zip.close()
        self._zip = None

    async def get_img_size(self, path: str) -> tuple[int, int]:
        return self._img_sizes[path]

    async def read_img(self, path: str) -> np.ndarray:
        async with self._lock:
            with self._zip.open(path) as file:
                image = np.array(PIL.Image.open(file).convert("RGB"))

        return image

    async def get_file_list(self) -> list[str]:
        return self._file_list


zip_cache: dict[str, SafeZippedImageFile] = cachetools.FIFOCache(maxsize=32)


# --------------------------------------------------------------------------------------------------------------------------------
# Application


app = fastapi.FastAPI()


@app.post('/avail_dsets', response_model=schema.AvailableDatasetsResponse)
async def get_available_dsets(request: schema.AvailableDatasetsRequest):
    avail_dsets = []
    avail_dsets_rel = []
    for dir_path in request.dir_paths:
        dir_path = os.path.abspath(dir_path)
        if not os.path.exists(dir_path):
            raise fastapi.HTTPException(status_code=404, detail=f'Directory not found: {dir_path}')

        globed_files = glob.glob(os.path.join(dir_path, '**', '*.zip'), recursive=True)

        globed_files = [os.path.abspath(p) for p in globed_files]
        globed_files_rel = [os.path.relpath(p, dir_path) for p in globed_files]

        avail_dsets.extend(globed_files)
        avail_dsets_rel.extend(globed_files_rel)

    return schema.AvailableDatasetsResponse(dset_files=avail_dsets, rel_dset_files=avail_dsets_rel)


@app.post('/file_tree', response_model=schema.FileTreeResponse)
async def get_file_tree(request: schema.FileTreeRequest):
    dset_file = os.path.abspath(request.dset_file)
    if not os.path.exists(dset_file):
        raise fastapi.HTTPException(status_code=404, detail=f'Zip file not found: {dset_file}')

    if dset_file not in zip_cache:
        zip_cache[dset_file] = SafeZippedImageFile(dset_file)
    file = zip_cache[dset_file]

    rel_path: dict[str, list[str]] = {}
    file_list = await file.get_file_list()
    for file in file_list:
        ext = os.path.splitext(file)[-1]
        if ext not in request.exts:
            continue

        tokens = os.path.split(file)
        class_name = tokens[0]
        file_name = os.path.join(*(tokens[1:]))

        if class_name not in rel_path:
            rel_path[class_name] = []

        rel_path[class_name].append(file_name)

    return schema.FileTreeResponse(rel_path=rel_path)


@app.get('/get_pid', response_class=fastapi.responses.JSONResponse)
async def get_pid():
    """Get PID of the server process, can be used to check if the server is running"""
    return fastapi.responses.JSONResponse(content=dict(pid=os.getpid()))


@app.post('/render', response_model=schema.RenderResponse)
async def render(request: schema.RenderRequest):
    dset_file = os.path.join(request.dset_file)
    if not os.path.exists(dset_file):
        raise fastapi.HTTPException(status_code=404, detail=f'Dataset not found: {dset_file}')

    if dset_file not in zip_cache:
        zip_cache[dset_file] = SafeZippedImageFile(dset_file)
    image = await zip_cache[dset_file].read_img(request.rel_path)

    image_base64 = utils.encode_ndarray(image)

    return schema.RenderResponse(img=image_base64)


@app.post('/max_img_size', response_model=schema.GetMaxImageSizeResponse)
async def get_max_img_size(request: schema.GetMaxImageSizeRequest):
    dset_file = os.path.join(request.dset_file)
    if not os.path.exists(dset_file):
        raise fastapi.HTTPException(status_code=404, detail=f'Dataset not found: {dset_file}')

    try:
        if dset_file not in zip_cache:
            zip_cache[dset_file] = SafeZippedImageFile(dset_file)
    except Exception as e:
        raise fastapi.HTTPException(status_code=500, detail=f'Failed to open zip file: {e}')

    try:
        max_size = [0, 0]
        for rel_path in request.rel_path:
            img_size = await zip_cache[dset_file].get_img_size(rel_path)
            max_size[0] = max(max_size[0], img_size[0])
            max_size[1] = max(max_size[1], img_size[1])
    except Exception as e:
        raise fastapi.HTTPException(status_code=500, detail=f'Failed to compute image size: {e}')

    return schema.GetMaxImageSizeResponse(max_size=max_size)


@app.post('/shutdown')
async def shutdown():
    """Gracefully stop the server process.
    Under a process manager (e.g., gunicorn/uvicorn workers), this triggers a SIGTERM to self.
    """

    def _terminate():
        time.sleep(0.2)
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except Exception:
            pass

    threading.Thread(target=_terminate, daemon=True).start()
    return {"ok": True}


# --------------------------------------------------------------------------------------------------------------------------------
# Entry point

if __name__ == "__main__":
    import uvicorn
    uvicorn.run('datasets.viz.server:app', host="0.0.0.0", port=54482, workers=16)

# --------------------------------------------------------------------------------------------------------------------------------

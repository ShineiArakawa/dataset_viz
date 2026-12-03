"""Http client for interacting with the API server.
"""

from __future__ import annotations

import dataclasses
import functools
import typing

import httpx

import lib.protocol as protocol
import lib.schema as schema

# A dataset index is built on first access, which can take a while on a cold network drive
TIMEOUT = httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=30.0)
# A page stream that stays silent this long is given up, so that a stalled server cannot block a pane for long
PAGE_TIMEOUT = httpx.Timeout(connect=5.0, read=30.0, write=30.0, pool=30.0)


class ServerError(Exception):
    """The server answered with an error, cannot be reached, or speaks a different protocol version."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclasses.dataclass(frozen=True)
class DatasetInfo:
    """What the server reports about an opened dataset."""

    path: str
    uid: str
    file_size: int
    n_images: int
    class_names: list[str]
    class_counts: list[int]
    meta: dict[str, typing.Any]

    @functools.cached_property
    def class_index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.class_names)}

    def view_total(self, view: str, class_idx: int) -> int:
        """Number of items in a view: the images of a class, or one image per class for the overview."""
        if view == 'overview':
            return len(self.class_names)
        return self.class_counts[class_idx] if 0 <= class_idx < len(self.class_counts) else 0


class DatasetClient:
    """Client of one dataset server. Safe to use from several threads at once."""

    def __init__(self, host: str, http: httpx.Client | None = None):
        self.host = host
        self.base_url = host if '://' in host else f'http://{host}'
        # trust_env=False: ignore proxy settings of the environment, the server is reached directly
        self._http = http or httpx.Client(trust_env=False, timeout=TIMEOUT, headers={'Accept-Encoding': 'identity'})
        self.bytes_received = 0  # image stream bytes, for display

    def close(self) -> None:
        self._http.close()

    # --------------------------------------------------------------------------------------------------------

    def _fail(self, response: httpx.Response) -> typing.NoReturn:
        try:
            detail = response.json().get('detail')
        except Exception:
            detail = response.text[:200]
        if response.status_code == 404 and detail == 'Not Found':
            detail = f'the server at {self.host} does not know this request; it probably runs an older version and needs to be updated'
        raise ServerError(str(detail), response.status_code)

    def _post(self, path: str, body: dict) -> dict:
        try:
            response = self._http.post(f'{self.base_url}{path}', json=body)
        except httpx.HTTPError as e:
            raise ServerError(f'cannot reach the server at {self.host} ({type(e).__name__})') from e
        if response.status_code != 200:
            self._fail(response)
        return response.json()

    # --------------------------------------------------------------------------------------------------------

    def health(self, timeout: float = 5.0) -> dict:
        """Check that the server is up and speaks the same protocol version."""
        try:
            response = self._http.get(f'{self.base_url}/health', timeout=timeout)
        except httpx.HTTPError as e:
            raise ServerError(f'cannot reach the server at {self.host} ({type(e).__name__})') from e
        if response.status_code != 200:
            self._fail(response)
        info = response.json()
        if info.get('protocol') != protocol.PROTOCOL_VERSION:
            raise ServerError(f'the server at {self.host} speaks protocol version {info.get("protocol")}, this viewer needs {protocol.PROTOCOL_VERSION}; update both to the same version')
        return info

    def get_available_dsets(self, dir_paths: list[str]) -> tuple[list[str], list[str], list[int]]:
        """Zip datasets below the given directories: `(absolute paths, relative paths, file sizes)`."""
        body = self._post('/avail_dsets', schema.AvailableDatasetsRequest(dir_paths=dir_paths).model_dump())
        return body['dset_files'], body['rel_dset_files'], body['sizes']

    def open_dataset(self, dset_file: str) -> DatasetInfo:
        body = self._post('/open', schema.OpenRequest(dset_file=dset_file).model_dump())
        return DatasetInfo(path=dset_file, **body)

    def iter_page(self, request: schema.PageRequest) -> typing.Iterator[dict | protocol.Frame]:
        """Stream a page: yields the manifest (a dict) first, then one `Frame` per image as it arrives.

        Closing the generator early closes the connection, which makes the server stop reading.
        """
        try:
            with self._http.stream('POST', f'{self.base_url}/page', json=request.model_dump(), timeout=PAGE_TIMEOUT) as response:
                if response.status_code != 200:
                    response.read()
                    self._fail(response)

                decoder = protocol.StreamDecoder()
                manifest_sent = False
                for chunk in response.iter_raw():
                    self.bytes_received += len(chunk)
                    frames = decoder.feed(chunk)
                    if not manifest_sent and decoder.manifest is not None:
                        manifest_sent = True
                        yield decoder.manifest
                    yield from frames
                decoder.close()
        except httpx.HTTPError as e:
            raise ServerError(f'connection to the server at {self.host} failed ({type(e).__name__})') from e
        except protocol.ProtocolError as e:
            raise ServerError(str(e)) from e

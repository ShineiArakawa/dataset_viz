"""Schemas for http requests and responses
"""

import typing

import pydantic

MAX_PAGE_ITEMS = 4096  # upper bound of images per page request


class HealthResponse(pydantic.BaseModel):
    status: str
    protocol: int
    pid: int


class AvailableDatasetsRequest(pydantic.BaseModel):
    dir_paths: list[str]


class AvailableDatasetsResponse(pydantic.BaseModel):
    dset_files: list[str]
    rel_dset_files: list[str]
    sizes: list[int]


class OpenRequest(pydantic.BaseModel):
    dset_file: str


class OpenResponse(pydantic.BaseModel):
    uid: str  # changes whenever the archive on disk changes
    file_size: int
    n_images: int
    class_names: list[str]
    class_counts: list[int]
    meta: dict[str, typing.Any]  # summary of dataset.json, if the archive has one


class PageRequest(pydantic.BaseModel):
    dset_file: str
    uid: str | None = None  # if given, the request fails with 409 when the archive has changed since `open`

    # 'class': the images of class `class_idx`; 'overview': the `instance`-th image of every class
    view: typing.Literal['class', 'overview'] = 'class'
    class_idx: int = 0
    instance: int = 0

    start: int = pydantic.Field(0, ge=0)
    count: int = pydantic.Field(..., ge=0, le=MAX_PAGE_ITEMS)

    # Page-relative indices whose image data should be sent, in this order. None: all of them, in page order.
    want: list[int] | None = pydantic.Field(None, max_length=MAX_PAGE_ITEMS)

    # If > 0, images whose longer side exceeds this are downscaled on the server before sending
    max_side: int = pydantic.Field(0, ge=0)

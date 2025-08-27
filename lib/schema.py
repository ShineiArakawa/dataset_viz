"""Schemas for http requests and responses
"""

import pydantic


class AvailableDatasetsRequest(pydantic.BaseModel):
    dir_paths: list[str]


class AvailableDatasetsResponse(pydantic.BaseModel):
    dset_files: list[str]
    rel_dset_files: list[str]


class FileTreeRequest(pydantic.BaseModel):
    dset_file: str
    exts: list[str]


class FileTreeResponse(pydantic.BaseModel):
    rel_path: dict[str, list[str]]


class RenderRequest(pydantic.BaseModel):
    dset_file: str
    rel_path: str


class RenderResponse(pydantic.BaseModel):
    img: str


class GetMaxImageSizeRequest(pydantic.BaseModel):
    dset_file: str
    rel_path: list[str]


class GetMaxImageSizeResponse(pydantic.BaseModel):
    max_size: tuple[int, int]

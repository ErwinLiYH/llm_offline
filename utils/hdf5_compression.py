"""Shared lossless HDF5 compression helpers for offline trajectory generation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
from typing import Any
import uuid

import h5py
import numpy as np

HDF5_LIBVER = "latest"
HDF5_COMPRESSION = "gzip"
HDF5_COMPRESSION_OPTS = 4
HDF5_SHUFFLE = True


def _is_compressible_array(array: np.ndarray, dtype: Any = None) -> bool:
    resolved_dtype = np.dtype(dtype) if dtype is not None else array.dtype
    return array.ndim > 0 and array.size > 0 and resolved_dtype.kind != "O"


def _copy_attrs(
    src_attrs: h5py.AttributeManager,
    dst_attrs: h5py.AttributeManager,
) -> None:
    for key, value in src_attrs.items():
        dst_attrs[key] = value


def _attr_equal(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if np.isnan(a) and np.isnan(b):
            return True
    return bool(a == b)


def _attrs_match(
    src_attrs: h5py.AttributeManager,
    dst_attrs: h5py.AttributeManager,
    context: str,
) -> None:
    src_keys = set(src_attrs.keys())
    dst_keys = set(dst_attrs.keys())
    if src_keys != dst_keys:
        raise AssertionError(f"HDF5 attribute keys mismatch at {context}: {src_keys} != {dst_keys}")
    for key in src_keys:
        if not _attr_equal(src_attrs[key], dst_attrs[key]):
            raise AssertionError(
                f"HDF5 attribute value mismatch at {context}[{key!r}]: "
                f"{src_attrs[key]!r} != {dst_attrs[key]!r}"
            )


def create_compressed_dataset(
    group: h5py.Group,
    name: str,
    data: Any,
    *,
    dtype: Any = None,
) -> h5py.Dataset:
    """Create a lossless gzip-4 + shuffle dataset (single chunk per array)."""

    array = np.asarray(data) if dtype is None else np.asarray(data, dtype=dtype)
    effective_dtype = array.dtype if dtype is None else dtype
    if _is_compressible_array(array, effective_dtype):
        return group.create_dataset(
            name,
            data=array,
            dtype=effective_dtype,
            chunks=array.shape,
            compression=HDF5_COMPRESSION,
            compression_opts=HDF5_COMPRESSION_OPTS,
            shuffle=HDF5_SHUFFLE,
        )
    return group.create_dataset(name, data=data, dtype=dtype)


def _sorted_group_keys(group: h5py.Group) -> list[str]:
    def _sort_key(name: str) -> tuple[int, int | str]:
        if name.startswith("episode_"):
            suffix = name.split("_", 1)[1]
            if suffix.isdigit():
                return (0, int(suffix))
        return (1, name)

    return sorted(group.keys(), key=_sort_key)


def copy_group_compressed(
    src_group: h5py.Group,
    dst_group: h5py.Group,
) -> None:
    """Recursively copy an HDF5 group using lossless dataset compression."""

    _copy_attrs(src_group.attrs, dst_group.attrs)
    for key in _sorted_group_keys(src_group):
        obj = src_group[key]
        if isinstance(obj, h5py.Group):
            sub_dst = dst_group.create_group(key)
            copy_group_compressed(obj, sub_dst)
        elif isinstance(obj, h5py.Dataset):
            raw = obj[()]
            if isinstance(raw, np.ndarray) and _is_compressible_array(raw, obj.dtype):
                ds = dst_group.create_dataset(
                    key,
                    data=raw,
                    dtype=obj.dtype,
                    chunks=raw.shape,
                    compression=HDF5_COMPRESSION,
                    compression_opts=HDF5_COMPRESSION_OPTS,
                    shuffle=HDF5_SHUFFLE,
                )
            else:
                ds = dst_group.create_dataset(key, data=raw, dtype=obj.dtype)
            _copy_attrs(obj.attrs, ds.attrs)
        else:
            raise TypeError(f"Unsupported HDF5 object {key!r}: {type(obj)}")


def _verify_group_equal(
    src_group: h5py.Group,
    dst_group: h5py.Group,
    context: str,
) -> None:
    _attrs_match(src_group.attrs, dst_group.attrs, context)
    src_keys = set(src_group.keys())
    dst_keys = set(dst_group.keys())
    if src_keys != dst_keys:
        raise AssertionError(f"HDF5 keys mismatch at {context}: {src_keys} != {dst_keys}")
    for key in _sorted_group_keys(src_group):
        sobj = src_group[key]
        dobj = dst_group[key]
        child_ctx = f"{context}/{key}"
        if isinstance(sobj, h5py.Group):
            if not isinstance(dobj, h5py.Group):
                raise AssertionError(f"Expected HDF5 Group at {child_ctx}")
            _verify_group_equal(sobj, dobj, child_ctx)
        elif isinstance(sobj, h5py.Dataset):
            if not isinstance(dobj, h5py.Dataset):
                raise AssertionError(f"Expected HDF5 Dataset at {child_ctx}")
            if sobj.dtype != dobj.dtype or sobj.shape != dobj.shape:
                raise AssertionError(
                    f"Shape/dtype mismatch at {child_ctx}: "
                    f"{(sobj.shape, sobj.dtype)} != {(dobj.shape, dobj.dtype)}"
                )
            _attrs_match(sobj.attrs, dobj.attrs, child_ctx)
            sarr = sobj[()]
            darr = dobj[()]
            if not np.array_equal(sarr, darr, equal_nan=True):
                raise AssertionError(f"Array data mismatch at {child_ctx}")
            if isinstance(darr, np.ndarray) and _is_compressible_array(darr, dobj.dtype):
                if (
                    dobj.compression != HDF5_COMPRESSION
                    or dobj.compression_opts != HDF5_COMPRESSION_OPTS
                    or bool(dobj.shuffle) != HDF5_SHUFFLE
                ):
                    raise AssertionError(
                        f"Unexpected compression settings at {child_ctx}: "
                        f"{dobj.compression}/{dobj.compression_opts}/{dobj.shuffle}"
                    )


def _update_minari_metadata_size(data_dir: Path) -> None:
    meta_path = data_dir / "metadata.json"
    if not meta_path.is_file():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if "dataset_size" not in meta:
        return
    total_bytes = sum(
        p.stat().st_size
        for p in data_dir.rglob("*")
        if p.is_file() and not p.name.startswith(".")
    )
    meta["dataset_size"] = float(np.round(total_bytes / 1_000_000.0, 1))
    tmp = meta_path.with_name(f".{meta_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(meta, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, meta_path)
    finally:
        tmp.unlink(missing_ok=True)


def repack_hdf5_lossless(
    h5_path: str | os.PathLike[str],
    *,
    verify: bool = False,
) -> tuple[int, int]:
    """Atomically rewrite an HDF5 file with libver=latest + gzip-4 + shuffle compression."""

    path = Path(h5_path).expanduser().resolve()
    orig_stat = path.stat()
    orig_bytes = orig_stat.st_size
    tmp_path = path.with_name(
        f".{path.name}.compress.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        with h5py.File(path, "r") as src, h5py.File(tmp_path, "w", libver=HDF5_LIBVER) as dst:
            copy_group_compressed(src, dst)
            dst.flush()

        fd = os.open(tmp_path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

        if verify:
            with h5py.File(path, "r") as src, h5py.File(tmp_path, "r") as chk:
                _verify_group_equal(src, chk, str(path))

        os.chmod(tmp_path, stat.S_IMODE(orig_stat.st_mode))
        new_bytes = tmp_path.stat().st_size
        os.replace(tmp_path, path)
        _update_minari_metadata_size(path.parent)
        return orig_bytes, new_bytes
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

"""Export an aligned WebKnossos color layer to a local destination."""

import ctypes
import errno
import os
import re
import shutil
import sys
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from itertools import product
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4


class DownloadFormat(Enum):
    CZI = ".czi"
    OME_ZARR = ".ome.zarr"


_INVALID_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_DEVICE_NAME = re.compile(
    r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³]", re.I
)


def _output_stem(name: str) -> str:
    name = name.strip()
    for file_format in DownloadFormat:
        if name.lower().endswith(file_format.value):
            return name[: -len(file_format.value)]
    return name


def output_filename(stem: str, file_format: DownloadFormat) -> str:
    stem = _output_stem(stem)
    if (
        not stem
        or stem.endswith((".", " "))
        or _INVALID_NAME.search(stem)
        or _DEVICE_NAME.fullmatch(stem.split(".")[0].rstrip())
    ):
        raise ValueError("Provide a valid output name without directory separators.")
    name = stem + file_format.value
    if len(name.encode("utf-8")) > 255:
        raise ValueError("Choose a shorter output name.")
    return name


def suggested_output_stem(dataset_name: str) -> str:
    stem = _output_stem(_INVALID_NAME.sub("_", dataset_name)).strip(" .")
    # Leave room for either extension and stay within filesystem name limits.
    stem = stem.encode("utf-8")[:240].decode("utf-8", errors="ignore").rstrip(" .")
    if not stem or _DEVICE_NAME.fullmatch(stem.split(".")[0].rstrip()):
        return "webknossos_dataset"
    return stem


@contextmanager
def open_webknossos_dataset(token: str, reference: str):
    import webknossos as wk

    token, reference = token.strip(), reference.strip()
    if not token or not reference:
        raise ValueError("Provide a WebKnossos token and dataset ID or URL.")
    url = urlsplit(reference)
    if url.scheme and (url.scheme not in ("https", "http") or not url.netloc):
        raise ValueError("Provide a dataset ID or an HTTP(S) dataset URL.")
    if url.scheme:
        server = f"{url.scheme}://{url.netloc}"
        kwargs = {"dataset_name_or_url": reference}
    else:
        server = "https://webknossos.org"
        kwargs = {"dataset_id": reference}
    with wk.webknossos_context(token=token, url=server):
        yield wk.Dataset.open_remote(**kwargs, read_only=True)


def lookup_dataset_name(token: str, reference: str) -> str:
    with open_webknossos_dataset(token, reference) as dataset:
        return suggested_output_stem(dataset.name)


def _rename_without_replacing(source: Path, destination: Path) -> None:
    if os.name == "nt":
        source.rename(destination)
        return

    # POSIX rename can replace an existing file or empty directory. Use the
    # platform's exclusive rename so even a destination created during download
    # is preserved, without publishing an incomplete final path.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = (
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        at_fdcwd, rename_noreplace = -100, 1
        args = (
            at_fdcwd,
            os.fsencode(source),
            at_fdcwd,
            os.fsencode(destination),
            rename_noreplace,
        )
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename = libc.renamex_np
        rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        rename_excl = 4
        args = (os.fsencode(source), os.fsencode(destination), rename_excl)
    else:
        raise OSError("This platform does not support publishing the download safely.")
    if rename(*args) != 0:
        error = ctypes.get_errno()
        if error in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise OSError("This filesystem does not support publishing the download safely.")
        raise OSError(error, os.strerror(error), str(destination))


@contextmanager
def _stage_download(destination: Path, file_format: DownloadFormat):
    temporary = destination.with_name(
        f"download-{uuid4().hex}.partial{file_format.value}"
    )
    if file_format is DownloadFormat.OME_ZARR:
        temporary.mkdir()
    else:
        temporary.touch(exist_ok=False)
    try:
        yield temporary
        _rename_without_replacing(temporary, destination)
    finally:
        if file_format is DownloadFormat.OME_ZARR:
            if temporary.exists():
                shutil.rmtree(temporary)
        else:
            temporary.unlink(missing_ok=True)


def _write_wk_czi(path, mag, layer, dataset_name, voxel_size_nm, compression_level):
    from ._czi import write_czi_volume

    total_planes = mag.bounding_box.size_xyz.z
    log_path = path.with_suffix(".log")
    print(f"WebKnossos CZI timing log: {log_path}", flush=True)
    with log_path.open("x", encoding="utf-8", buffering=1) as log:

        def trace(message):
            timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
            print(f"{timestamp} {message}", file=log)

        def planes():
            with mag.get_buffered_slice_reader(buffer_size=1, dimension="z") as reader:
                for z in range(total_planes):
                    plane = f"Z plane {z + 1}/{total_planes}"
                    trace(f"{plane}: WebKnossos read started")
                    start = perf_counter()
                    try:
                        data_cxy = next(reader)
                    except StopIteration:
                        raise ValueError(
                            f"WebKnossos returned fewer than {total_planes} Z planes."
                        ) from None
                    trace(
                        f"{plane}: WebKnossos read finished in {perf_counter() - start:.2f} s "
                        f"({data_cxy.nbytes} bytes)"
                    )
                    if data_cxy.ndim != 3:
                        raise ValueError(f"Expected CXY slices, got shape {data_cxy.shape}.")
                    trace(f"{plane}: CZI write started")
                    start = perf_counter()
                    for channel in range(data_cxy.shape[0]):
                        yield z, channel, data_cxy[channel].T
                    del data_cxy
                    # The writer has consumed all channel tiles before resuming here.
                    trace(f"{plane}: CZI write finished in {perf_counter() - start:.2f} s")
                    print(f"WebKnossos CZI: wrote {plane} to {path.name}", flush=True)

        trace(
            f"CZI staging started: {path.name}, {total_planes} Z planes, "
            f"Zstd level {compression_level}"
        )
        try:
            write_czi_volume(
                path,
                planes(),
                tuple(v * 1e-9 for v in voxel_size_nm),
                f"zstd0:ExplicitLevel={compression_level}",
                {
                    c: "color" if layer.num_channels == 1 else f"color {c}"
                    for c in range(layer.num_channels)
                },
                document_name=dataset_name,
                exist_ok=True,
                log_channels=False,
            )
        except Exception as exc:
            # WebKnossos error messages may contain request URLs.
            trace(f"CZI staging failed ({type(exc).__name__})")
            raise
        trace("CZI writer closed successfully")


def _add_pyramid_level(source, target, step_y: int, step_x: int) -> None:
    _, z_size, y_size, x_size = target.shape
    _, z_chunk, y_chunk, x_chunk = target.chunks
    for channel, z, y, x in product(
        range(target.shape[0]),
        range(0, z_size, z_chunk),
        range(0, y_size, y_chunk),
        range(0, x_size, x_chunk),
    ):
        z_range = slice(z, min(z + z_chunk, z_size))
        y_end, x_end = min(y + y_chunk, y_size), min(x + x_chunk, x_size)
        target[channel, z_range, y:y_end, x:x_end] = source[
            channel,
            z_range,
            y * step_y:y_end * step_y:step_y,
            x * step_x:x_end * step_x:step_x,
        ]


def _write_wk_ome_zarr(path, mag, layer, dataset_name, voxel_size_nm, compression_level):
    from numcodecs.zstd import Zstd
    from ome_zarr.format import FormatV04
    from ome_zarr.writer import write_multiscales_metadata
    from webknossos import BoundingBox
    import zarr

    # NGFF 0.4 stores the metadata in the Zarr v2 group's attributes and can
    # be opened by readers that support OME-Zarr v0.4.
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    codec = Zstd(level=compression_level)
    source_box = mag.bounding_box
    bbox = BoundingBox(source_box.topleft_xyz, source_box.size_xyz)
    shape = (layer.num_channels, *reversed(bbox.size.to_tuple()))
    if not all(shape):
        raise ValueError("The dataset has no pixels to export.")

    def create_level(index, shape):
        return root.create_array(
            str(index),
            shape=shape,
            chunks=tuple(min(size, chunk) for size, chunk in zip(shape, (1, 16, 256, 256))),
            dtype=layer.dtype,
            compressors=codec,
        )

    level = create_level(0, shape)
    for box in bbox.chunk(level.chunks[:0:-1]):
        x, y, z = (box.topleft - bbox.topleft).to_tuple()
        width, height, depth = box.size.to_tuple()
        pixels = mag.read_cxyz(absolute_bounding_box=box)
        level[:, z:z + depth, y:y + height, x:x + width] = pixels.transpose(0, 3, 2, 1)
        del pixels

    x_nm, y_nm, z_nm = voxel_size_nm
    datasets = []
    for index in range(5):
        datasets.append({
            "path": str(index),
            "coordinateTransformations": [
                {"type": "scale", "scale": [1.0, z_nm, y_nm, x_nm]}
            ],
        })
        channels, depth, height, width = level.shape
        if index == 4 or (height == 1 and width == 1):
            break
        # Downsample only XY for viewing. Level 0 contains the original pixels.
        step_y, step_x = 2 if height > 1 else 1, 2 if width > 1 else 1
        downsampled = create_level(
            index + 1, (channels, depth, (height + 1) // 2, (width + 1) // 2)
        )
        _add_pyramid_level(level, downsampled, step_y, step_x)
        level = downsampled
        y_nm *= step_y
        x_nm *= step_x

    write_multiscales_metadata(
        root,
        datasets,
        fmt=FormatV04(),
        axes=[
            {"name": "c", "type": "channel"},
            *(
                {"name": axis, "type": "space", "unit": "nanometer"}
                for axis in "zyx"
            ),
        ],
        name=dataset_name,
    )


def download_webknossos(
    token: str,
    reference: str,
    destination: Path,
    file_format: DownloadFormat,
    compression_level: int,
) -> None:
    if os.path.lexists(destination):
        raise FileExistsError(f"Output already exists: {destination}")
    if destination.name != output_filename(destination.name, file_format):
        raise ValueError(f"The output name must end in {file_format.value}.")
    writer = _write_wk_czi if file_format is DownloadFormat.CZI else _write_wk_ome_zarr
    with open_webknossos_dataset(token, reference) as dataset:
        if "color" not in dataset.layers:
            raise ValueError(f"Dataset has no color layer. Available layers: {list(dataset.layers)}")
        layer = dataset.get_layer("color")
        mag = layer.get_mag(1)
        name = dataset.name
        voxel_size_nm = tuple(float(v) for v in dataset.voxel_size)
        print(f"Downloading {name} from bounding box {mag.bounding_box} to {destination}")
        with _stage_download(destination, file_format) as temporary:
            writer(temporary, mag, layer, name, voxel_size_nm, compression_level)

"""Shared streaming CZI writer for local exports and remote downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def write_czi_plane(writer, image_yx, z_index, channel=0, tile_size=1024, *, origin=(0, 0)):
    image_yx = np.asarray(image_yx)
    if image_yx.ndim != 2:
        raise ValueError(f"Expected a YX plane, got shape {image_yx.shape}.")
    # Keep each write comfortably below libCZI's 10 MB block limit.
    tile_size = min(
        tile_size, int(np.sqrt(8_000_000 / image_yx.dtype.itemsize))
    )
    height, width = image_yx.shape
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            tile = np.ascontiguousarray(
                image_yx[y : y + tile_size, x : x + tile_size, None]
            )
            # pylibCZIrw expects Y, X, channels, including singleton channels.
            location = (origin[0] + x, origin[1] + y)
            if (
                writer.write(
                    data=tile,
                    location=location,
                    plane={"Z": z_index, "C": channel},
                )
                is False
            ):
                raise OSError(
                    f"CZI write failed at Z={z_index}, C={channel}, XY={location}."
                )


def write_czi_volume(
    path: Path,
    planes,
    voxel_size_m,
    compression_options,
    channel_names,
    document_name=None,
    exist_ok=False,
):
    """Consume (Z, channel, YX plane) tuples without materializing the volume."""
    write_czi_regions(
        path, ((z, channel, (0, 0), image) for z, channel, image in planes),
        voxel_size_m, compression_options, channel_names, document_name,
        exist_ok, log_channels=True,
    )


def write_czi_regions(
    path: Path,
    regions,
    voxel_size_m,
    compression_options,
    channel_names,
    document_name=None,
    exist_ok=False,
    *,
    log_channels=False,
    custom_attributes=None,
):
    """Write (Z, channel, XY origin, YX image) regions as CZI tiles."""
    from pylibCZIrw import czi

    with czi.create_czi(
        path, exist_ok=exist_ok, compression_options=compression_options
    ) as writer:
        count = 0
        for z, channel, origin, image_yx in regions:
            write_czi_plane(writer, image_yx, z, channel, origin=origin)
            del image_yx  # Release this view before requesting the next plane.
            count += 1
            if log_channels:
                print(f"CZI wrote Z={z}, C={channel}")
        if not count:
            raise ValueError("The dataset has no image planes to export.")
        writer.write_metadata(
            document_name=document_name or path.stem,
            channel_names=channel_names,
            scale_x=voxel_size_m[0],
            scale_y=voxel_size_m[1],
            scale_z=voxel_size_m[2],
            custom_attributes=custom_attributes,
        )


def crop_czi_xy(
    path: Path, roi, z_count, channel_names, voxel_size_m, compression_options,
    document_name, source_xy, *, custom_attributes=None,
):
    """Replace a staged CZI with its XY crop, reading one tile at a time."""
    from pylibCZIrw import czi

    x0, y0, width, height = roi
    tile_size = 1024
    with TemporaryDirectory(prefix="czi-crop-", dir=path.parent) as temp_dir:
        cropped = Path(temp_dir) / path.name
        with czi.open_czi(str(path)) as reader:

            def regions():
                for z in range(z_count):
                    for channel in channel_names:
                        for y in range(0, height, tile_size):
                            for x in range(0, width, tile_size):
                                tile = reader.read(
                                    roi=(
                                        x0 + x, y0 + y,
                                        min(tile_size, width - x),
                                        min(tile_size, height - y),
                                    ),
                                    plane={"Z": z, "C": channel},
                                )
                                yield z, channel, (x, y), tile[..., 0]
                                del tile

            write_czi_regions(
                cropped, regions(), voxel_size_m, compression_options, channel_names,
                document_name=document_name,
                custom_attributes={
                    **(custom_attributes or {}),
                    "ATLAS_WebKnossos_CropOriginX": source_xy[0] + x0,
                    "ATLAS_WebKnossos_CropOriginY": source_xy[1] + y0,
                },
            )
        cropped.replace(path)

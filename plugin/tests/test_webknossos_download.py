from concurrent.futures import Future
from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from ome_zarr.format import FormatV04
from ome_zarr.io import parse_url
from ome_zarr.reader import Reader
from pylibCZIrw import czi
from qtpy.QtWidgets import QApplication
from webknossos import BoundingBox, Dataset

from napari_atlas_cci import AtlasCCIWidget, _settings, _webknossos_download
from napari_atlas_cci._czi import write_czi_plane
from napari_atlas_cci._settings import PluginSettings
from napari_atlas_cci._webknossos_download import DownloadFormat, lookup_dataset_name
from napari_atlas_cci.gui import DownloadDataDialog


@pytest.fixture(scope="session")
def app():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def widget(app, tmp_path, monkeypatch):
    monkeypatch.setattr(
        _settings, "settings_path", lambda: tmp_path / "preferences.json"
    )
    monkeypatch.setattr(
        AtlasCCIWidget, "refresh_local_folder_tree", lambda self: None
    )
    widget = AtlasCCIWidget(SimpleNamespace())
    widget.main_directory = tmp_path
    yield widget
    widget.close()
    widget._export_timer.stop()
    widget._export_executor.shutdown()
    widget._zalign_executor.shutdown()


def test_tiles_are_bounded_yxc_and_handle_edges():
    image = np.arange(1031 * 7, dtype=np.uint16).reshape(7, 1031)
    tiles = []
    writer = SimpleNamespace(write=lambda **kwargs: tiles.append(kwargs))
    write_czi_plane(writer, image, 2, channel=1)
    assert len(tiles) == 2
    restored = np.zeros_like(image)
    for tile in tiles:
        data = tile["data"]
        assert data.shape[2] == 1
        assert data.nbytes < 10_000_000
        assert tile["plane"] == {"Z": 2, "C": 1}
        x, y = tile["location"]
        restored[y : y + data.shape[0], x : x + data.shape[1]] = data[..., 0]
    np.testing.assert_array_equal(restored, image)


def test_failed_tile_write_is_reported():
    with pytest.raises(OSError, match="CZI write failed"):
        write_czi_plane(
            SimpleNamespace(write=lambda **kwargs: False), np.zeros((2, 3)), 0
        )


@pytest.mark.parametrize(
    "dataset_reference",
    ["dataset-id", "https://webknossos.org/datasets/dataset-id/view"],
)
@pytest.mark.parametrize("crop_xy", [True, False])
def test_download_round_trip_real_wk_reader_and_czi(
    widget, tmp_path, monkeypatch, capsys, dataset_reference, crop_xy
):
    dataset = Dataset(tmp_path / "wk", voxel_size=(4, 6, 40))
    layer = dataset.add_layer(
        "color",
        category="color",
        dtype="uint16",
        num_channels=2,
        data_format="zarr3",
    )
    box = BoundingBox((13, 17, 4), (2051, 7, 61))
    layer.bounding_box = box
    mag = layer.add_mag(1, chunk_shape=(32, 32, 32), shard_shape=(32, 32, 32))
    data = np.arange(2 * 2051 * 7 * 61, dtype=np.uint16).reshape(2, 2051, 7, 61)
    data[:, :11] = 0
    data[:, -7:] = 0
    data[:, :, (0, 6), :] = 0
    mag.write(data, absolute_bounding_box=box, allow_unaligned=True)
    opened = []
    context = []

    def open_remote(**kwargs):
        opened.append(kwargs)
        return dataset

    monkeypatch.setattr(Dataset, "open_remote", open_remote)
    monkeypatch.setattr(
        "webknossos.webknossos_context",
        lambda **kwargs: context.append(kwargs) or nullcontext(),
    )
    original = mag.read_cxyz
    reads = []
    proxy_reads = []
    fail_proxy = dataset_reference.startswith("https://")

    def read_stream(*, absolute_bounding_box):
        reads.append(absolute_bounding_box.size.to_tuple())
        return original(absolute_bounding_box=absolute_bounding_box)

    def read_proxy(*, absolute_bounding_box):
        proxy_reads.append(absolute_bounding_box.size.to_tuple())
        if fail_proxy:
            raise OSError("Proxy read unavailable")
        return original(absolute_bounding_box=absolute_bounding_box)

    monkeypatch.setattr(mag, "read_cxyz", read_stream)
    proxy_mag = SimpleNamespace(read_cxyz=read_proxy)
    monkeypatch.setattr(
        layer, "get_mag", lambda index, **kwargs: proxy_mag if kwargs else mag,
    )
    output = tmp_path / "download.czi"
    success, message, payload = widget._download_from_webknossos_worker(
        "secret", dataset_reference, output, DownloadFormat.CZI, 3, crop_xy
    )
    assert success, message
    assert payload == output
    expected_reads = [(x, 7, depth) for depth in (28, 32, 1) for x in (2035, 16)]
    if fail_proxy:
        assert proxy_reads == expected_reads[:1]
        assert reads == expected_reads
    else:
        assert proxy_reads == expected_reads
        assert not reads
    assert context == [{"token": "secret", "url": "https://webknossos.org"}]
    assert opened[0]["read_only"] is True
    assert (
        opened[0].get("dataset_id", opened[0].get("dataset_name_or_url"))
        == dataset_reference
    )
    expected = data[:, 11:2044, 1:6, :] if crop_xy else data
    with czi.open_czi(str(output)) as reader:
        for z in range(61):
            for channel in range(2):
                np.testing.assert_array_equal(
                    reader.read(plane={"Z": z, "C": channel})[..., 0],
                    expected[channel, :, :, z].T,
                )
        attributes = reader.custom_attributes_metadata
        assert attributes["ATLAS_Source"] == "WebKnossos"
        assert attributes["Microscope"] == "WebKnossos"
        assert attributes["AcquisitionDate"]
        assert attributes["ATLAS_AcquisitionDateSource"] == "download time"
        if crop_xy:
            assert {key: attributes[key] for key in (
                "ATLAS_WebKnossos_CropOriginX", "ATLAS_WebKnossos_CropOriginY"
            )} == {
                "ATLAS_WebKnossos_CropOriginX": 24,
                "ATLAS_WebKnossos_CropOriginY": 18,
            }
        distances = reader.metadata["ImageDocument"]["Metadata"]["Scaling"][
            "Items"
        ]["Distance"]
        scales = {entry["@Id"]: float(entry["Value"]) for entry in distances}
        assert scales == pytest.approx({"X": 4e-9, "Y": 6e-9, "Z": 40e-9})
    assert not list(tmp_path.glob("*.partial.czi"))
    progress = [
        line for line in capsys.readouterr().out.splitlines()
        if line.startswith("WebKnossos CZI: wrote Z plane")
    ]
    plane_groups = ("1–28/61", "29–60/61", "61–61/61")
    assert len(progress) == len(plane_groups)
    for planes, line in zip(plane_groups, progress, strict=True):
        assert f"Z planes {planes}" in line
        assert line.endswith(".partial.czi")
    [log_path] = tmp_path.glob("download-*.partial.log")
    log = log_path.read_text(encoding="utf-8")
    events = [
        f"Z planes {planes}, XY ({x}, 0): {event}"
        for planes in plane_groups
        for x in (0, 2035)
        for event in (
            "WebKnossos read started",
            "WebKnossos read finished",
            "CZI write started",
            "CZI write finished",
        )
    ]
    assert sorted(events, key=log.index) == events
    assert "Using WebKnossos storage proxy" in log
    assert ("Storage proxy read failed" in log) == fail_proxy
    if crop_xy:
        assert "X [11, 2044), Y [1, 6)" in log
        assert "kept all 61 Z planes" in log
    else:
        assert "XY crop disabled. Saved the full volume." in log
    assert "secret" not in log


def test_czi_block_budget_preserves_depth_by_reducing_xy():
    assert _webknossos_download._czi_block_shape((4096, 4096, 77), 2) == (1024, 1024, 32)
    assert _webknossos_download._czi_block_shape((4096, 4096, 77), 4) == (512, 1024, 32)


def test_ome_zarr_round_trip_preserves_pixels_axes_calibration_and_pyramid(
    widget, tmp_path, monkeypatch
):
    dataset = Dataset(tmp_path / "wk", voxel_size=(4, 6, 40), name="Aligned Color")
    layer = dataset.add_layer(
        "color", category="color", dtype="uint16", num_channels=2, data_format="zarr3"
    )
    box = BoundingBox((13, 17, 4), (259, 11, 17))
    layer.bounding_box = box
    mag = layer.add_mag(1, chunk_shape=(32, 32, 32), shard_shape=(32, 32, 32))
    data = np.arange(2 * 259 * 11 * 17, dtype=np.uint16).reshape(2, 259, 11, 17)
    mag.write(data, absolute_bounding_box=box, allow_unaligned=True)
    monkeypatch.setattr(Dataset, "open_remote", lambda **kwargs: dataset)
    monkeypatch.setattr("webknossos.webknossos_context", lambda **kwargs: nullcontext())

    read = mag.read_cxyz
    reads = []

    def read_block(*, absolute_bounding_box):
        reads.append(absolute_bounding_box.size.to_tuple())
        assert len(list(tmp_path.glob("*.partial.ome.zarr"))) == 1
        assert not output.exists()
        return read(absolute_bounding_box=absolute_bounding_box)

    monkeypatch.setattr(mag, "read_cxyz", read_block)
    output = tmp_path / "download.ome.zarr"
    success, message, payload = widget._download_from_webknossos_worker(
        "secret", "id", output, DownloadFormat.OME_ZARR, 7
    )
    assert success, message
    assert payload == output
    assert sorted(reads) == [(3, 11, 1), (3, 11, 16), (256, 11, 1), (256, 11, 16)]
    assert not list(tmp_path.glob("*.partial.ome.zarr"))

    [image] = list(Reader(parse_url(str(output), fmt=FormatV04()))())
    assert image.metadata["name"] == "Aligned Color"
    assert image.metadata["axes"] == [
        {"name": "c", "type": "channel"},
        *({"name": axis, "type": "space", "unit": "nanometer"} for axis in "zyx"),
    ]
    assert len(image.data) == 5
    base = data.transpose(0, 3, 2, 1)
    for level, array in enumerate(image.data):
        transform = image.metadata["coordinateTransformations"][level]
        assert transform == [{"type": "scale", "scale": [1.0, 40, 6 * 2**level, 4 * 2**level]}]
        np.testing.assert_array_equal(array.compute(), base[:, :, ::2**level, ::2**level])
    root = zarr.open_group(output, mode="r")
    assert root["0"].chunks == (1, 16, 11, 256)
    for level in range(5):
        (codec,) = root[str(level)].compressors
        assert codec.get_config() == {"id": "zstd", "level": 7, "checksum": False}


def test_local_export_streams_without_loading_volume(
    widget, tmp_path, monkeypatch
):
    planes = np.arange(2 * 1 * 1031, dtype=np.uint16).reshape(2, 1, 1031)
    accesses = []

    class Source:
        ndim = 3
        shape = planes.shape
        attrs = {"AtlasMetadata": {"axes": "ZYX"}}

        def __array__(self, *args, **kwargs):
            raise AssertionError("Do not load the entire volume")

        def __getitem__(self, key):
            accesses.append(key[0])
            return planes[key]

    monkeypatch.setattr("zarr.open_array", lambda *args, **kwargs: Source())
    output = tmp_path / "local.czi"
    assert widget._export_to_czi_worker(
        tmp_path / "unused.zarr", output, 0.004, 0.04, None
    )[0]
    assert accesses == [0, 1]
    with czi.open_czi(str(output)) as reader:
        for z in range(2):
            np.testing.assert_array_equal(
                reader.read(plane={"Z": z})[..., 0], planes[z]
            )


def test_download_refuses_to_overwrite(widget, tmp_path):
    output = tmp_path / "existing.czi"
    output.write_bytes(b"preserve this")
    success, message, _ = widget._download_from_webknossos_worker(
        "secret", "id", output, DownloadFormat.CZI, 3
    )
    assert not success
    assert "already exists" in message
    assert output.read_bytes() == b"preserve this"


def test_download_network_error_reports_failure_without_creating_czi(
    widget, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "webknossos.webknossos_context", lambda **kwargs: nullcontext()
    )

    def fail(**kwargs):
        raise RuntimeError("Access denied")

    monkeypatch.setattr(Dataset, "open_remote", fail)
    output = tmp_path / "failed.czi"
    success, message, payload = widget._download_from_webknossos_worker(
        "secret", "id", output, DownloadFormat.CZI, 3
    )
    assert not success
    assert "Access denied" in message
    assert payload is None
    assert not output.exists()


@pytest.mark.parametrize("file_format", list(DownloadFormat))
@pytest.mark.parametrize("race", [False, True])
def test_download_cleans_partial_output_and_preserves_a_racing_destination(
    widget, tmp_path, monkeypatch, file_format, race
):
    dataset = SimpleNamespace(
        name="Aligned",
        layers=["color"],
        voxel_size=(4, 6, 40),
        get_layer=lambda name: SimpleNamespace(
            get_mag=lambda mag: SimpleNamespace(bounding_box="box")
        ),
    )
    monkeypatch.setattr(Dataset, "open_remote", lambda **kwargs: dataset)
    monkeypatch.setattr("webknossos.webknossos_context", lambda **kwargs: nullcontext())
    output = tmp_path / f"aligned{file_format.value}"

    def write(path, *args):
        assert path.parent == output.parent
        assert path.name.endswith(f".partial{file_format.value}")
        if file_format is DownloadFormat.OME_ZARR:
            (path / "partial").write_bytes(b"partial image")
        else:
            path.write_bytes(b"partial image")
        if not race:
            raise OSError("Transfer failed")
        if file_format is DownloadFormat.OME_ZARR:
            output.mkdir()
        else:
            output.write_bytes(b"competing image")

    writer = "_write_wk_czi" if file_format is DownloadFormat.CZI else "_write_wk_ome_zarr"
    monkeypatch.setattr(_webknossos_download, writer, write)
    success, message, payload = widget._download_from_webknossos_worker(
        "secret", "id", output, file_format, 3
    )
    assert not success
    assert payload is None
    assert not list(tmp_path.glob("*.partial*"))
    if not race:
        assert "Transfer failed" in message
        assert not output.exists()
    elif file_format is DownloadFormat.OME_ZARR:
        assert output.is_dir()
        assert not list(output.iterdir())
    else:
        assert output.read_bytes() == b"competing image"


def test_download_failure_restores_button(widget, tmp_path, monkeypatch):
    future = Future()
    monkeypatch.setattr(
        widget._export_executor, "submit", lambda *args: future
    )
    widget._download_from_webknossos(
        {
            "wkn_token": "token",
            "dataset_id": "id",
            "output_path": tmp_path / "failed.czi",
            "output_format": DownloadFormat.CZI,
            "crop_xy": True,
        }
    )
    errors = []
    monkeypatch.setattr(
        import_module("napari_atlas_cci.Atlas_CCI_Widget"),
        "show_error",
        errors.append,
    )
    future.set_result((False, "Download failed", None))
    widget._poll_export_future()
    assert errors == ["Download failed"]
    assert widget.download_wkn_button.isEnabled()


def test_download_dialog_fields_validation_and_cancel(app, tmp_path):
    dialog = DownloadDataDialog(location=tmp_path, submit_lookup=lambda *args: Future())
    emitted = []
    dialog.download_requested.connect(emitted.append)
    dialog._request_download()
    assert not emitted
    assert not dialog.validation_error.isHidden()
    dialog.wkn_token_input.setText("token")
    dialog.dataset_id_input.setText("dataset-id")
    dialog.output_name_input.setText("../bad.czi")
    dialog._request_download()
    assert not emitted
    dialog.output_name_input.setText("aligned")
    assert dialog.values()["output_path"] == tmp_path / "aligned.czi"
    dialog.reject()
    assert not emitted
    dialog._request_download()
    assert emitted[0]["dataset_id"] == "dataset-id"


def test_lookup_uses_the_remote_display_name_instead_of_the_id(monkeypatch):
    monkeypatch.setattr(
        Dataset, "open_remote", lambda **kwargs: SimpleNamespace(name="Aligned / volume")
    )
    monkeypatch.setattr("webknossos.webknossos_context", lambda **kwargs: nullcontext())
    assert lookup_dataset_name("token", "dataset-id") == "Aligned _ volume"


def test_dialog_allows_editing_remote_name_before_download(app, tmp_path):
    future = Future()
    calls = []
    dialog = DownloadDataDialog(
        location=tmp_path, submit_lookup=lambda *args: calls.append(args) or future
    )
    emitted = []
    dialog.download_requested.connect(emitted.append)
    dialog.wkn_token_input.setText("token")
    dialog.dataset_id_input.setText("dataset-id")
    dialog._request_download()
    assert not emitted
    assert calls == [("token", "dataset-id")]
    assert not dialog.download_button.isEnabled()

    future.set_result("Fine-aligned dataset")
    dialog._poll_lookup()
    assert dialog.download_button.isEnabled()
    assert dialog.output_name_input.text() == "Fine-aligned dataset"
    assert dialog.values()["output_path"] == tmp_path / "Fine-aligned dataset.czi"
    assert dialog.values()["crop_xy"] is True
    dialog.crop_xy_checkbox.setChecked(False)
    assert dialog.values()["crop_xy"] is False
    dialog.crop_xy_checkbox.setChecked(True)
    dialog.output_name_input.setText("my.volume.czi")
    dialog.output_format_input.setCurrentIndex(1)
    assert dialog.output_name_input.text() == "my.volume.czi"
    assert dialog.output_extension.text() == ".ome.zarr"
    dialog.output_name_input.setText("my.volume")
    dialog._request_download()
    assert emitted[0]["output_path"] == tmp_path / "my.volume.ome.zarr"
    assert emitted[0]["output_format"] is DownloadFormat.OME_ZARR
    assert emitted[0]["crop_xy"] is False
    assert not dialog.crop_xy_checkbox.isEnabled()


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("file_format", list(DownloadFormat))
def test_download_reuses_executor_compression_and_completion(
    widget, monkeypatch, tmp_path, enabled, file_format
):
    widget.settings = PluginSettings.from_dict(
        {"compression_enabled": enabled, "compression_level": 7}
    )
    calls = []
    future = Future()
    monkeypatch.setattr(
        widget._export_executor,
        "submit",
        lambda *args: calls.append(args) or future,
    )
    path = tmp_path / f"download{file_format.value}"
    widget._download_from_webknossos(
        {
            "wkn_token": "token",
            "dataset_id": "id",
            "output_path": path,
            "output_format": file_format,
            "crop_xy": file_format is DownloadFormat.CZI,
        }
    )
    assert calls[0][-3:] == (file_format, 7, file_format is DownloadFormat.CZI)
    assert not widget.download_wkn_button.isEnabled()
    assert "Download" in widget.download_wkn_button.text()
    messages = []
    monkeypatch.setattr(
        import_module("napari_atlas_cci.Atlas_CCI_Widget"),
        "show_info",
        messages.append,
    )
    future.set_result((True, "done", path))
    widget._poll_export_future()
    assert widget.download_wkn_button.isEnabled()
    assert str(path) in messages[0]

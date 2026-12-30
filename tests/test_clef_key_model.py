# ruff: noqa: S101
import hashlib
import os
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np
import pytest

from homr import clef_key_model
from homr.clef_key_model import (
    CLEFS,
    KEYS,
    ClefKeyModel,
    ClefKeyReader,
    LineReading,
    _staff_start,
    prefix_of_reading,
    read_line,
)
from homr.debug import Debug
from homr.main import ProcessingConfig, main, read_page
from homr.model import MultiStaff, Staff, StaffPoint
from homr.point_mapping import Point, identity
from homr.staff_parsing import parse_staff_image, parse_staffs
from homr.transformer.configs import default_config
from homr.transformer.decoder_inference import StaffPrefix
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray
from validation.ned_benchmark import Sample
from validation.tools import TOOLS, HomrTool


def _reading(
    clef: str = "G2", key: int = 0, clef_p: float = 0.999, key_p: float = 0.999
) -> LineReading:
    return LineReading(clef, clef_p, key, key_p)


def test_a_sure_reading_is_the_prefix() -> None:
    assert prefix_of_reading([_reading("C3", -2)]) == StaffPrefix("clef_C3", "keySignature_-2")


def test_an_unsure_key_is_left_to_the_transformer() -> None:
    assert prefix_of_reading([_reading("F4", 1, key_p=0.97)]) == StaffPrefix("clef_F4")


def test_an_unsure_clef_forces_nothing() -> None:
    assert prefix_of_reading([_reading("C3", 0, clef_p=0.97)]) is None


def test_no_clef_printed_forces_nothing() -> None:
    assert prefix_of_reading([_reading("none", 2)]) is None
    assert prefix_of_reading([_reading("perc", 0)]) is None
    assert prefix_of_reading([]) is None


def test_a_grand_staff_gets_the_key_its_staffs_share() -> None:
    both = [_reading("G2", 3), _reading("F4", 3)]
    assert prefix_of_reading(both) == StaffPrefix(key="keySignature_3")
    assert prefix_of_reading([_reading("C3", 3), _reading("C4", 2)]) is None
    assert prefix_of_reading([_reading("G2", 3), _reading("F4", 3, key_p=0.5)]) is None


def test_the_staff_start_is_found_by_its_lines() -> None:
    unit = 20
    image = np.full((200, 400), 255, np.uint8)
    lines = [60 + i * unit for i in range(5)]
    for y in lines:
        cv2.line(image, (100, y), (390, y), 0, 2)
    # the grid says the staff starts a staff space and a half to the right
    start = _staff_start(image, [float(y) for y in lines], 130.0, unit)
    assert start == pytest.approx(100, abs=1)


# homr's page is the user's image without a margin of (60, 40) and at half the size
def _to_image(point: Point) -> Point:
    return 2 * point[0] + 60, 2 * point[1] + 40


def _drawn_grand_staff() -> tuple[NDArray, Staff]:
    """The user's image, and the staff in the coordinates of homr's page. The staffs fall by 20
    pixels. The upper one has a mark on its top line, the lower one on its bottom line, both
    five staff spaces after the start."""
    unit = 20
    image = np.full((700, 900), 255, np.uint8)
    points = []
    for x in (100, 800):
        ys = [y + (x - 100) // 35 for y in (*range(200, 281, unit), *range(400, 481, unit))]
        points.append(StaffPoint((x - 60) / 2, [(y - 40) / 2 for y in ys], 0))
    for y in (*range(200, 281, unit), *range(400, 481, unit)):
        cv2.line(image, (100, y), (800, y + 20), 0, 2)
    for y in (200, 480):
        cv2.circle(image, (200, y + 3), 8, 0, -1)
    staff = Staff(points)
    staff.is_grandstaff = True
    return image, staff


def test_the_start_of_each_staff_is_cut_straight() -> None:
    image, staff = _drawn_grand_staff()
    model = mock.Mock()
    assert len(read_line(model, image, staff, _to_image)) == 2
    for call, mark_y in zip(model.read.call_args_list, (32, 64), strict=True):
        piece = call.args[0]
        assert piece.shape == (96, 176)
        # 8 pixels per staff space, the middle line at 48 and the start of the staff at 12
        for y in (32, 40, 48, 56, 64):
            for x in (20, 100, 170):
                assert piece[y - 1 : y + 2, x].min() < 200
                assert piece[y + 4, x] > 240
        assert piece[:, :10].min() > 240
        mark = [y for y in range(20, 76) if piece[y - 2 : y + 2, 50:55].max() < 100]
        assert mark and np.mean(mark) == pytest.approx(mark_y, abs=1)


def test_the_model_gets_ink_as_one_and_its_outputs_are_probabilities() -> None:
    clef, octave, key = (np.zeros((1, n), np.float32) for n in (len(CLEFS), 3, len(KEYS)))
    clef[0, 5] = 9  # C4
    octave[0, 2] = 99
    key[0, 4] = 9  # 3 flats
    piece = np.full((96, 176), 255, np.uint8)
    piece[0, 0] = 0
    with mock.patch("homr.clef_key_model.ort.InferenceSession") as session:
        session().get_inputs.return_value = [mock.Mock()]
        session().run.return_value = [clef, octave, key]
        reading = ClefKeyModel("model.onnx").read(piece)
        (x,) = session().run.call_args.args[1].values()
    assert x.shape == (1, 1, 96, 176)
    assert (x[0, 0, 0, 0], x.sum()) == (1, 1)
    assert (reading.clef, reading.key) == ("C4", -3)
    assert 0.99 < reading.clef_p < 1
    assert 0.99 < reading.key_p < 1


def test_the_expected_file_is_kept(tmp_path: Path) -> None:
    def download(_url: str, filename: str) -> None:
        Path(filename).write_bytes(b"model")

    path = tmp_path / "model.onnx"
    digest = hashlib.sha256(b"model").hexdigest()
    with (
        mock.patch("homr.clef_key_model.download_utils.download_file", download),
        mock.patch.object(clef_key_model, "model_path", str(path)),
        mock.patch.object(clef_key_model, "MODEL_SHA256", digest),
    ):
        clef_key_model.download_model()
    assert path.read_bytes() == b"model"


def test_a_file_with_another_hash_is_not_used(tmp_path: Path) -> None:
    def download(_url: str, filename: str) -> None:
        Path(filename).write_bytes(b"not the model")

    with (
        mock.patch.object(clef_key_model, "model_path", str(tmp_path / "model.onnx")),
        mock.patch("homr.clef_key_model.download_utils.download_file", download),
        pytest.raises(ValueError, match="not the expected file"),
    ):
        clef_key_model.download_model()
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("option", [[], ["--clef-key-model"]])
def test_main_passes_the_option_on(option: list[str], tmp_path: Path) -> None:
    page = tmp_path / "page.png"
    page.touch()

    def run_homr(images: list[str], config: ProcessingConfig, _: Any) -> None:
        read_page(images[0], config)

    with (
        mock.patch("sys.argv", ["homr", "--no-title", *option, str(page)]),
        mock.patch("homr.main.download_weights"),
        mock.patch.object(clef_key_model, "model_path", str(tmp_path / "model.onnx")),
        mock.patch("homr.main.clef_key_model.download_model") as download,
        mock.patch("homr.main.run_homr", run_homr),
        mock.patch("homr.main.detect_staffs_in_image", return_value=[mock.MagicMock()] * 6),
        mock.patch("homr.main.repair_systems"),
        mock.patch("homr.main.clef_key_model.ClefKeyReader", return_value="reader"),
        mock.patch("homr.main.parse_staffs", return_value=[]) as parse_staffs_mock,
    ):
        main()
        assert download.call_count == len(option)
        (tmp_path / "model.onnx").touch()
        main()
    assert download.call_count == len(option)
    expected = "reader" if option else None
    assert parse_staffs_mock.call_args.kwargs["clef_key_reader"] == expected


def test_the_benchmark_tool_uses_the_option(tmp_path: Path) -> None:
    page = tmp_path / "page.png"
    page.touch()
    tool = TOOLS["homr-clef-key"]
    assert isinstance(tool, HomrTool)
    with mock.patch("validation.tools.subprocess.run") as run:
        run.return_value.returncode = 0
        with pytest.raises(RuntimeError, match="no .musicxml"):
            tool("", page)
        assert run.call_args.args[0][-1] == "--clef-key-model"
        run.reset_mock()
        tool.batch_run([Sample("page", "", page)])
        assert run.call_args.args[0][-1] == "--clef-key-model"


def test_the_transformer_gets_the_prefix() -> None:
    prefix = StaffPrefix("clef_C1")
    staff = _staff(0)
    image = np.zeros((8, 8), np.uint8)
    with (
        mock.patch("homr.staff_parsing.prepare_staff_image", return_value=(image, staff, None)),
        mock.patch("homr.staff_parsing.parse_staff_tromr", return_value=[]) as tromr,
        mock.patch("homr.staff_parsing.read_numbers", return_value=[]),
    ):
        parse_staff_image(
            mock.Mock(), 0, staff, image, mock.Mock(), default_config, identity, prefix
        )
    assert tromr.call_args.kwargs["prefix"] == prefix


def _staff(number: int) -> Staff:
    return Staff([StaffPoint(x, [100.0 * number + 10 * i for i in range(5)], 0) for x in (0, 99)])


def _number(staff: Staff) -> int:
    return int(staff.min_y // 100)


def _parse(
    tmp_path: Path,
    systems: list[MultiStaff],
    readings: list[LineReading],
    transformer: list[list[EncodedSymbol]],
) -> list[StaffPrefix | None]:
    """Runs parse_staffs() where the model reads readings[n] and the transformer transformer[n]
    on _staff(n). Returns the prefix of each staff."""
    prefixes: list[StaffPrefix | None] = [None] * len(readings)

    def parse_staff_image(*args: Any) -> list[EncodedSymbol]:
        staff, prefix = args[2], args[7]
        prefixes[_number(staff)] = prefix
        return transformer[_number(staff)]

    def read(_model: Any, _image: NDArray, staff: Staff, to_image: Any) -> list[LineReading]:
        assert to_image is _to_image  # the model reads the image the user provided
        return [readings[_number(staff)]]

    page = str(tmp_path / "page.png")
    image = np.zeros((8, 8), np.uint8)
    cv2.imwrite(page, image)
    with (
        mock.patch("homr.clef_key_model.cached"),
        mock.patch(
            "homr.clef_key_model.read_line",
            side_effect=read,
        ),
        mock.patch("homr.staff_parsing.parse_staff_image", parse_staff_image),
    ):
        debug = Debug(image, page, False)
        reader = ClefKeyReader(page)
        parse_staffs(debug, systems, image, default_config, -1, _to_image, reader)
    return prefixes


def test_each_staff_is_read_with_its_own_prefix(tmp_path: Path) -> None:
    systems = [MultiStaff([_staff(0), _staff(1)], []), MultiStaff([_staff(2), _staff(3)], [])]
    readings = [_reading("G2"), _reading("C4"), _reading("C1"), _reading("F4", clef_p=0.5)]
    notes = [[EncodedSymbol("note_4", "C4", "_")] for _ in readings]
    prefixes = _parse(tmp_path, systems, readings, notes)
    key = "keySignature_0"
    assert prefixes[:3] == [StaffPrefix(f"clef_{c}", key) for c in ("G2", "C4", "C1")]
    assert prefixes[3] is None

"""
A small model which reads the clef and key signature at the start of every line before
the transformer reads the line, see --clef-key-model.

A misread clef or key makes most notes of the line wrong. Where the model is sure of its
reading, the transformer has to start the line with it (StaffPrefix).

The model is CC0 1.0, its training data is listed in LICENSE_FAQ.md.
"""

import functools
import hashlib
import os
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

from homr import download_utils
from homr.model import Staff
from homr.point_mapping import PointMapping
from homr.simple_logging import eprint
from homr.transformer.decoder_inference import StaffPrefix
from homr.type_definitions import NDArray

MODEL_URL = "https://www.zq1.de/~bernhard/music/omr/tools/inkmap-omr/models/ck8.onnx"
MODEL_SHA256 = "17652ecdf41596c2a71e8936261b5c06cf3e2df1d7650ce484881d46ac5b7d34"
model_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "clef_key_model", "ck8.onnx")

CLEFS = ["G2", "G1", "C1", "C2", "C3", "C4", "C5", "F3", "F4", "F5", "perc", "none"]
UNPITCHED = ("perc", "none")
KEYS = list(range(-7, 8))

# the probabilities from which on a reading is used
CLEF_SURE = 0.98
KEY_SURE = 0.98

# the piece of the page the model gets, in staff spaces
PIXELS_PER_SPACE = 8
BEFORE = 1.5  # left of the start of the staff
WIDTH = 22
HALF_HEIGHT = 6  # above and below the middle line
LINES_PER_STAFF = 5


@dataclass
class LineReading:
    """What the model read at the start of one staff of a line."""

    clef: str
    clef_p: float
    key: int
    key_p: float

    def __str__(self) -> str:
        return f"{self.clef} {self.clef_p:.3f}, key {self.key} {self.key_p:.3f}"


def download_model() -> None:
    """Raises a ValueError if the file is not the expected one."""
    # A file per process, so that runs started together don't clash
    partial = f"{model_path}.{os.getpid()}.part"
    try:
        download_utils.download_file(MODEL_URL, partial)
        with open(partial, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != MODEL_SHA256:
            raise ValueError(f"{MODEL_URL} is not the expected file, its sha256 is {digest}")
        os.replace(partial, model_path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def _softmax(values: NDArray) -> NDArray:
    e = np.exp(values - values.max())
    return e / e.sum()


class ClefKeyModel:
    def __init__(self, path: str) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def read(self, piece: NDArray) -> LineReading:
        """piece: grey image as cut_line_start() returns it"""
        x = ((255 - piece.astype(np.float32)) / 255)[None, None]
        # The second output, the octave of the clef, is not reliable
        clef, _, key = (o[0] for o in self.session.run(None, {self.input: x}))
        pc, pk = _softmax(clef), _softmax(key)
        return LineReading(
            CLEFS[int(np.argmax(pc))], float(pc.max()), KEYS[int(np.argmax(pk))], float(pk.max())
        )


@functools.cache
def cached() -> ClefKeyModel:
    """One session for all pages of a run."""
    return ClefKeyModel(model_path)


def _staff_start(image: NDArray, lines: list[float], x: float, unit: float) -> float:
    """Where the staff lines begin near x: the leftmost column from which on at least four of
    the five lines are inked for a staff space. The grid may start somewhat off."""
    height, width = image.shape
    rows = [int(round(y)) for y in lines]
    if min(rows) < 1 or max(rows) >= height - 1:
        return x
    # per line the darkest of three rows
    ink = np.min(np.stack([image[r - 1 : r + 2] for r in rows]), axis=1) < 128
    lo = max(int(x - 3 * unit), 0)
    hi = min(int(x + 2 * unit), width - 1)
    run = max(int(unit), 1)
    for column in range(lo, hi):
        if column + run >= width:
            break
        here = ink[:, column].sum()
        lines_with_ink = (ink[:, column : column + run].mean(axis=1) > 0.8).sum()
        if here >= 4 and lines_with_ink >= 4:
            return float(column)
    return x


def cut_line_start(
    image: NDArray, staff: Staff, first_line: int, to_image: PointMapping
) -> NDArray | None:
    """The straightened start of a staff, cut from the image the user provided.
    first_line: 0, or 5 for the lower staff of a grand staff."""
    x_offset, y_offset = to_image((0.0, 0.0))
    x_scale = to_image((1.0, 0.0))[0] - x_offset
    y_scale = to_image((0.0, 1.0))[1] - y_offset
    points = [p for p in staff.grid if len(p.y) >= first_line + LINES_PER_STAFF]
    if len(points) < 2:
        return None
    xs = np.array([x_offset + x_scale * p.x for p in points])
    middles = np.array([y_offset + y_scale * p.y[first_line + 2] for p in points])
    first = [y_offset + y_scale * y for y in points[0].y[first_line : first_line + LINES_PER_STAFF]]
    unit = (first[4] - first[0]) / 4
    if unit <= 1:
        return None
    start = _staff_start(image, first, float(xs[0]), unit)
    # sample at the resolution of the page, then reduce by area like the training data
    columns = start - BEFORE * unit + np.arange(int(WIDTH * unit))
    rows = np.arange(-int(HALF_HEIGHT * unit), int(HALF_HEIGHT * unit))
    centre = np.interp(columns, xs, middles)
    map_x = np.broadcast_to(columns[None, :], (len(rows), len(columns))).astype(np.float32)
    map_y = (centre[None, :] + rows[:, None]).astype(np.float32)
    piece = cv2.remap(
        image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )
    size = (WIDTH * PIXELS_PER_SPACE, 2 * HALF_HEIGHT * PIXELS_PER_SPACE)
    return cv2.resize(piece, size, interpolation=cv2.INTER_AREA)


def read_line(
    model: ClefKeyModel, image: NDArray, staff: Staff, to_image: PointMapping
) -> list[LineReading]:
    """One reading for a single staff, two for a grand staff, none if it can't be cut."""
    firsts = (0, LINES_PER_STAFF) if staff.is_grandstaff else (0,)
    readings = []
    for first in firsts:
        piece = cut_line_start(image, staff, first, to_image)
        if piece is None:
            return []
        readings.append(model.read(piece))
    return readings


def prefix_of_reading(readings: list[LineReading]) -> StaffPrefix | None:
    """The clef and key the model is sure of. A grand staff starts with two clefs, it gets
    only the key, and only if both of its staffs show the same one."""
    if not readings or any(r.clef in UNPITCHED or r.clef_p < CLEF_SURE for r in readings):
        return None
    key_sure = all(r.key_p >= KEY_SURE for r in readings) and len({r.key for r in readings}) == 1
    key = f"keySignature_{readings[0].key}" if key_sure else None
    if len(readings) > 1:
        return StaffPrefix(key=key) if key else None
    return StaffPrefix("clef_" + readings[0].clef, key)


class ClefKeyReader:
    """Reads the lines of one page. It gets the image the user provided: the model was trained on
    pieces of original pages."""

    def __init__(self, image_path: str) -> None:
        self.model = cached()
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Failed to read " + image_path)
        self.image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def prefix(self, staff: Staff, to_image: PointMapping) -> StaffPrefix | None:
        """What the transformer has to start the line with."""
        readings = read_line(self.model, self.image, staff, to_image)
        force = prefix_of_reading(readings)
        eprint("Clef/key model:", " / ".join(map(str, readings)) or "not read", "->", force)
        return force

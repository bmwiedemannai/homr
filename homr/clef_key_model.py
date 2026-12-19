"""
Clefs and key signatures read by a small model before the transformer reads a line,
see --clef-key-model.

The transformer reads a line's clef and key signature along with its notes. When it
misreads them the notes of the line are mostly wrong too (in the Peters full score of
Haydn's Schöpfung every checked bar with a misread clef or key was wrong, 21 of 103
bars of staffs nothing else confirmed; 18 Dec 2026). Its notes do not simply follow the
clef it wrote, though: a line read with a tenor clef token can carry the pitches of the
printed bass clef. So the clef and key are not corrected afterwards; they are given to
the transformer as the start of the line (the forced prefix, see --prefix) and it reads
the notes after them.

The model (inkmap's clefkey reader, the variant which needs only the page image) reads
the start of each line: its clef (G2 G1 C1..C5 F3 F4 F5, percussion, or none printed)
and its key signature (-7..+7), each with its probability. It is given a straightened
piece of the page around the staff, from 1.5 staff spaces before its start to 20.5
after it, 6 spaces above and below its middle line, at 8 pixels per staff space.
Where it is sure (CLEF_SURE, KEY_SURE) and sees a clef, its clef and key are forced; a
line whose start shows no clef (later lines of some prints) is left to the transformer;
a grand staff gets the key only (its decoder prefix has no clef), where both of its
staffs show the same one. A prefix the user gave (--prefix) wins. The clef and key symbols of
the line carry what the model read in their check ("model").
"""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from homr.model import Staff
from homr.simple_logging import eprint
from homr.point_mapping import PointMapping
from homr.transformer.vocabulary import EncodedSymbol, is_lower_position
from homr.type_definitions import NDArray

CLEFS = ["G2", "G1", "C1", "C2", "C3", "C4", "C5", "F3", "F4", "F5", "perc", "none"]
OCTAVES = [-1, 0, 1]
KEYS = list(range(-7, 8))

CLEF_SURE = 0.98  # the model's probability needed to force its clef,
KEY_SURE = 0.98  # and its key signature

PX_SP = 8  # the model's resolution: pixels per staff space
BEFORE = 1.5  # staff spaces before the start of the staff,
WIDTH = 22  # wide in staff spaces,
HALF_HEIGHT = 6  # above and below the middle line
LINES_PER_STAFF = 5

# the clefs the transformer has tokens for (and the pitch on their middle line)
MIDDLE = {
    "G2": "B4",
    "G1": "D5",
    "C1": "G4",
    "C2": "E4",
    "C3": "C4",
    "C4": "A3",
    "C5": "F3",
    "F3": "F3",
    "F4": "D3",
    "F5": "B2",
}


@dataclass
class LineReading:
    """What the model read at the start of one staff of a line."""

    clef: str
    clef_p: float
    octave: int
    octave_p: float
    key: int
    key_p: float

    def describe(self) -> str:
        return (
            f"{self.clef} {self.clef_p:.3f}, key {self.key} {self.key_p:.3f}, "
            f"8 {self.octave} {self.octave_p:.3f}"
        )


def _softmax(values: NDArray) -> NDArray:
    e = np.exp(values - values.max())
    return e / e.sum()


class ClefKeyModel:
    def __init__(self, path: str) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def read(self, piece: NDArray) -> LineReading:
        """piece: grey (paper white) [96, 176] uint8, as cut_line_start() gives it"""
        x = ((255 - piece.astype(np.float32)) / 255)[None, None]
        clef, octave, key = (o[0] for o in self.session.run(None, {self.input: x}))
        pc, po, pk = _softmax(clef), _softmax(octave), _softmax(key)
        return LineReading(
            CLEFS[int(pc.argmax())],
            float(pc.max()),
            OCTAVES[int(po.argmax())],
            float(po.max()),
            KEYS[int(pk.argmax())],
            float(pk.max()),
        )


_MODELS: dict[str, ClefKeyModel] = {}


def cached(path: str) -> ClefKeyModel:
    """One session per model file for all the pages of a run."""
    if path not in _MODELS:
        _MODELS[path] = ClefKeyModel(path)
    return _MODELS[path]


def _staff_start(image: NDArray, lines: list[float], x: float, unit: float) -> float:
    """Where the staff lines begin near x: the leftmost column where at least four of the
    five lines carry ink, and go on carrying it for a staff space to the right (the
    grid's first point may be up to two spaces off)."""
    height, width = image.shape
    rows = [int(round(y)) for y in lines]
    if min(rows) < 1 or max(rows) >= height - 1:
        return x
    band = np.min(
        np.stack([image[r - 1 : r + 2] for r in rows]), axis=1
    )  # per line: darkest of three rows
    ink = band < 128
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
    """The start of one five-line staff of `staff` (first_line 0, or 5 for the lower
    staff of a grand staff), straightened, from the grey page image the user gave."""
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
    # sample at the page's own resolution, then reduce by area as the model's training strips were
    columns = start - BEFORE * unit + np.arange(int(WIDTH * unit))
    rows = np.arange(-int(HALF_HEIGHT * unit), int(HALF_HEIGHT * unit))
    centre = np.interp(columns, xs, middles)
    map_x = np.broadcast_to(columns[None, :], (len(rows), len(columns))).astype(np.float32)
    map_y = (centre[None, :] + rows[:, None]).astype(np.float32)
    piece = cv2.remap(
        image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )
    return cv2.resize(piece, (WIDTH * PX_SP, 2 * HALF_HEIGHT * PX_SP), interpolation=cv2.INTER_AREA)


def read_line(
    model: ClefKeyModel, image: NDArray, staff: Staff, to_image: PointMapping
) -> list[LineReading]:
    """The model's reading of the start of one line: [reading] for a single staff,
    [upper, lower] for a grand staff, [] where it cannot be cut."""
    if not staff.grid:
        return []
    firsts = (0, LINES_PER_STAFF) if len(staff.grid[0].y) >= 2 * LINES_PER_STAFF else (0,)
    readings = []
    for first in firsts:
        piece = cut_line_start(image, staff, first, to_image)
        if piece is None:
            return []
        readings.append(model.read(piece))
    return readings


def prefix_of_reading(readings: list[LineReading]) -> dict[str, str] | None:
    """The decoder prefix the model's reading of a line asks for, or None. A single staff
    gets its clef and key where the model is sure of them; a grand staff its key only
    (it starts with two clefs), where both of its staffs show the same one."""
    if not readings or any(r.clef not in MIDDLE or r.clef_p < CLEF_SURE for r in readings):
        return None
    sure_keys = {r.key for r in readings if r.key_p >= KEY_SURE}
    key_sure = len(sure_keys) == 1 and all(r.key_p >= KEY_SURE for r in readings)
    if len(readings) > 1:
        return {"key": f"keySignature_{readings[0].key}"} if key_sure else None
    prefix = {"clef": "clef_" + readings[0].clef}
    if key_sure:
        prefix["key"] = f"keySignature_{readings[0].key}"
    return prefix


VOICE_MIN = 2  # sure readings of a voice's other lines needed for its majority,
VOICE_SHARE = 0.75  # and the share of them that must agree


def _majority(values: list) -> object | None:
    if len(values) < VOICE_MIN:
        return None
    value, count = Counter(values).most_common(1)[0]
    return value if count >= VOICE_SHARE * len(values) else None


def voice_prefixes(lines: list[list[LineReading]]) -> list[dict[str, str] | None]:
    """The prefix of each line of one voice (its lines in reading order), with a guard: a
    line's clef or key is not forced where the model surely read the voice's other lines
    with another one (most of them agreeing). A part keeps its clef and key from line to
    line, so one line that stands out is more likely a misreading than a change; there
    the transformer's own reading stays. (BGA, BWV 248 Nr. 43: one printed bass clef read
    as C3 with 0.999 among bass clefs read as F4.)"""
    prefixes = [prefix_of_reading(readings) for readings in lines]
    for i, prefix in enumerate(prefixes):
        if not prefix:
            continue
        others = [p for j, p in enumerate(prefixes) if j != i and p]
        for field in ("clef", "key"):
            if field not in prefix:
                continue
            majority = _majority([p[field] for p in others if field in p])
            if majority is not None and majority != prefix[field]:
                eprint("Clef/key model: line", i, "of the voice reads", prefix[field],
                       "against", majority, "on its other lines: not forced")
                del prefix[field]
        if not prefix:
            prefixes[i] = None
    _inherit_on_lines_without_clef(lines, prefixes)
    return prefixes


def _inherit_on_lines_without_clef(lines: list[list[LineReading]], prefixes: list[dict[str, str] | None]) -> None:
    """A line the model surely reads as printing no clef continues its voice (voice stacks
    cut lines from the middle of a system; old prints leave clefs out on later systems):
    the clef and key in effect are those of the voice's previous line with a prefix. A key
    signature printed on that line (a sure one other than none) wins over the inherited key.
    Without such a previous line nothing is forced. Grand staffs are left alone. (BGA, BWV 248
    Nr. 28 B-01: a bass line starting mid-system was read G2 and lost 6 bars.)"""
    last: dict[str, str] | None = None
    for i, readings in enumerate(lines):
        no_clef = len(readings) == 1 and readings[0].clef == "none" and readings[0].clef_p >= CLEF_SURE
        if no_clef and last and "clef" in last and prefixes[i] is None:
            inherited = {"clef": last["clef"]}
            r = readings[0]
            if r.key != 0 and r.key_p >= KEY_SURE:
                inherited["key"] = f"keySignature_{r.key}"
            elif "key" in last:
                inherited["key"] = last["key"]
            eprint("Clef/key model: line", i, "of the voice prints no clef: continues with", inherited)
            prefixes[i] = inherited
        if prefixes[i] and "clef" in prefixes[i]:
            last = prefixes[i]


def merge_prefix(given: dict[str, str] | None, read: dict[str, str] | None) -> dict[str, str] | None:
    """What the user gave (--prefix) wins; the model's reading fills in the rest."""
    if not read:
        return given
    merged = dict(read)
    merged.update(given or {})
    return merged


def annotate(symbols: list[EncodedSymbol], readings: list[LineReading]) -> None:
    """Write what the model read into the check of the line's first clef and key."""
    if not readings:
        return
    reading = readings[0]
    for start in ("clef", "keySignature"):
        for s in symbols:
            if s.rhythm.startswith(("note", "rest")):
                break
            if s.rhythm.startswith(start) and not is_lower_position(s.position):
                s.check["model"] = reading.describe()
                break

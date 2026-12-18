"""
Clefs and key signatures read again by a small model, see --clef-key-model.

The transformer reads a line's clef and key signature along with its notes. When it
misreads them, every note of the line is wrong: a C clef read as an F clef moves every
note by a few steps, a sharp too many or too few changes the notes of that letter. In
the Peters full score of Haydn's Schöpfung that was 40 % of the wrong bars of staffs
nothing else confirmed (18 Dec 2026: the key in 17 of 103 checked bars, the clef in 9).

The model (inkmap's clefkey reader, the variant which needs only the page image) reads
the start of each line: its clef (G2 G1 C1..C5 F3 F4 F5, percussion, or none printed)
and its key signature (-7..+7), each with its probability. It is given a straightened
piece of the page around the staff, from 1.5 staff spaces before its start to 20.5
after it, 6 spaces above and below its middle line, at 8 pixels per staff space.

Where the model is sure (CLEF_SURE, KEY_SURE) and the transformer read something else,
the transformer's token is replaced and the notes it governs follow:
- a clef: every note moves by the steps between the two clefs' middle lines, so it
  stays where it is printed;
- a key, and a clef which changed a note's letter: a note whose alteration was the one
  the old key gives its old letter had no accidental of its own and gets the one the
  new key gives its new letter. Any other note had its own accidental (or one carried
  in the bar) and keeps it. A printed natural keeps its natural.
A line whose start shows no clef keeps what the transformer read, as does a line where
the model is not sure. What the model read is written into the check of the line's
clef and key symbols: "model" (what it read and how sure it was) and "replaced" (what
the transformer had read) where it was replaced.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from homr.model import Staff
from homr.point_mapping import PointMapping
from homr.simple_logging import eprint
from homr.transformer.vocabulary import EncodedSymbol, empty, is_lower_position, nonote
from homr.type_definitions import NDArray

CLEFS = ["G2", "G1", "C1", "C2", "C3", "C4", "C5", "F3", "F4", "F5", "perc", "none"]
OCTAVES = [-1, 0, 1]
KEYS = list(range(-7, 8))

CLEF_SURE = 0.98  # the model's probability needed to replace the transformer's clef,
KEY_SURE = 0.98  # and its key signature

PX_SP = 8  # the model's resolution: pixels per staff space
BEFORE = 1.5  # staff spaces before the start of the staff,
WIDTH = 22  # wide in staff spaces,
HALF_HEIGHT = 6  # above and below the middle line
LINES_PER_STAFF = 5

# the pitch on the middle line of each clef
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
STEPS = "CDEFGAB"
SHARP_ORDER = "FCGDAEB"
LIFT_ALTER = {empty: 0, "N": 0, "#": 1, "##": 2, "b": -1, "bb": -2}
ALTER_LIFT = {0: empty, 1: "#", 2: "##", -1: "b", -2: "bb"}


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
    """Where the staff lines begin near x: the leftmost column from which at least four
    of the five lines carry ink for a staff space to the right (the grid's first point
    may be up to two spaces off)."""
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
        lines_with_ink = (ink[:, column : column + run].mean(axis=1) > 0.8).sum()
        if lines_with_ink >= 4:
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
    model: ClefKeyModel,
    image: NDArray,
    staff: Staff,
    symbols: list[EncodedSymbol],
    to_image: PointMapping,
) -> dict[str, LineReading]:
    """The model's reading of every staff of one line: {"upper": ..., "lower": ...}"""
    readings = {}
    grand = any(is_lower_position(s.position) for s in symbols) or (
        len(staff.grid) > 0 and len(staff.grid[0].y) >= 2 * LINES_PER_STAFF
    )
    for name, first_line in (("upper", 0), ("lower", LINES_PER_STAFF)) if grand else (("upper", 0),):
        piece = cut_line_start(image, staff, first_line, to_image)
        if piece is not None:
            readings[name] = model.read(piece)
    return readings


def _step_index(pitch: str) -> int:
    return 7 * int(pitch[1:]) + STEPS.index(pitch[0])


def _pitch_of(index: int) -> str:
    return STEPS[index % 7] + str(index // 7)


def key_alter(key: int, letter: str) -> int:
    if key > 0 and letter in SHARP_ORDER[:key]:
        return 1
    if key < 0 and letter in SHARP_ORDER[::-1][:-key]:
        return -1
    return 0


def _is_pitch(pitch: str) -> bool:
    return len(pitch) >= 2 and pitch[0] in STEPS and pitch[1:].isdigit()


def move_note(
    symbol: EncodedSymbol, steps: int, old_key: int, new_key: int
) -> None:
    """Move a note by `steps` (a clef replaced) and give it the new key's alteration
    where its own was the old key's."""
    if not symbol.rhythm.startswith("note") or not _is_pitch(symbol.pitch):
        return
    old_letter = symbol.pitch[0]
    new_pitch = _pitch_of(_step_index(symbol.pitch) + steps) if steps else symbol.pitch
    symbol.pitch = new_pitch
    if symbol.lift in (nonote, "N") or symbol.lift not in LIFT_ALTER:
        return
    if LIFT_ALTER[symbol.lift] == key_alter(old_key, old_letter):
        symbol.lift = ALTER_LIFT[key_alter(new_key, new_pitch[0])]


def _clef_name(symbol: EncodedSymbol) -> str:
    return symbol.rhythm.split("_", 1)[1]


def _key_of(symbol: EncodedSymbol) -> int:
    return int(symbol.rhythm.split("_", 1)[1])


def correct_voice(lines: list[tuple[list[EncodedSymbol], dict[str, LineReading]]]) -> None:
    """Takes the lines of one voice in reading order, each with the model's reading of
    its start, and replaces the clefs and keys the model is sure the transformer misread,
    moving the notes they govern (see the module's description)."""
    for staff_name in ("upper", "lower"):
        key = 0  # the key in force, carried from line to line as the transformer read it
        corrected_key = 0
        for symbols, readings in lines:
            reading = readings.get(staff_name)
            mine = [
                s
                for s in symbols
                if (is_lower_position(s.position) if staff_name == "lower" else not is_lower_position(s.position))
            ]
            start = []
            for s in mine:
                if s.rhythm.startswith(("note", "rest")):
                    break
                start.append(s)
            clef = next((s for s in start if s.rhythm.startswith("clef")), None)
            key_symbol = next((s for s in start if s.rhythm.startswith("keySignature")), None)
            if key_symbol is not None:
                key = _key_of(key_symbol)
                corrected_key = key
            steps = 0
            if reading is not None:
                note = reading.describe()
                if clef is not None:
                    clef.check["model"] = note
                if key_symbol is not None:
                    key_symbol.check["model"] = note
                if (
                    clef is not None
                    and reading.clef in MIDDLE
                    and reading.clef_p >= CLEF_SURE
                    and _clef_name(clef) in MIDDLE
                    and _clef_name(clef) != reading.clef
                ):
                    steps = _step_index(MIDDLE[reading.clef]) - _step_index(MIDDLE[_clef_name(clef)])
                    eprint("Clef", clef.rhythm, "read as", reading.clef, "by the clef/key model:", note)
                    clef.check["replaced"] = clef.rhythm
                    clef.rhythm = "clef_" + reading.clef
                if (
                    key_symbol is not None
                    and reading.clef != "none"
                    and reading.key_p >= KEY_SURE
                    and reading.key != key
                ):
                    eprint("Key", key_symbol.rhythm, "read as", reading.key, "by the clef/key model:", note)
                    key_symbol.check["replaced"] = key_symbol.rhythm
                    key_symbol.rhythm = f"keySignature_{reading.key}"
                    corrected_key = reading.key
            if steps == 0 and corrected_key == key:
                continue
            governed = True
            for s in mine[len(start) :]:
                if s.rhythm.startswith("clef"):
                    governed = False  # a clef change within the line: the transformer's own reading from here
                if s.rhythm.startswith("keySignature"):
                    break
                move_note(s, steps if governed else 0, key, corrected_key)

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
line whose start surely shows no clef (later lines of some prints, voice stacks) continues
the clef and key of its voice's previous line: it is read freely and its notes are moved to
them afterwards (reclef_line); a grand staff gets the key only (its decoder prefix has no
clef), where both of its staffs show the same one. A prefix the user gave (--prefix) wins.
The clef and key symbols of the line carry what the model read in their check ("model").

A page is read alone, so the first lines of a page whose print leaves the clefs out have no
previous line. --carry-in gives them one: the clef and key the staffs of the page's first
system start with by the page before (whoever runs homr over the pages of a score takes
them from that page's layout, see --line-starts). They are continued like those of a line
of the page itself, and the clef says so in its check ("carried").
--line-starts writes into the layout what every line starts with (line_start): what the
model read, whether the clef is printed, continued from a line of the page, carried from the
page before or missing, and whether the reading has a clef or key signature within the line.

--clef-key-second gives a second model of the same kind a say (another training of the reader):
the first model's sure clef is forced, and its sure "no clef" continued, only where the second
model reads the same clef at that line start (at any probability). Where it reads another one
the clef is withheld: the transformer reads the line's clef itself, and the line start says so
("against_second", state "unsure"). Nothing is forced that the first model alone would not
force. The key signature stays the first model's: the second model's key is written down
beside it and decides nothing. (Novello vocal scores of Dvořák's Stabat mater and Mendelssohn's
Elijah: the first model read the old English F clef as C3 with 0.98 and more on 346 of 1,699
bass staffs and forced it on 178; a second training read F4 there. Where the two differed on
a forced clef the first was wrong on 164 of 164 line starts of the pages the rule was chosen
on; where they differed on a forced key the first was right on 48 of 50, so the key is left
alone. 27 Dec 2026.)
"""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from homr.model import Staff
from homr.simple_logging import eprint
from homr.point_mapping import PointMapping
from homr.transformer.vocabulary import EncodedSymbol, empty, is_lower_position
from homr.type_definitions import NDArray

CLEFS = ["G2", "G1", "C1", "C2", "C3", "C4", "C5", "F3", "F4", "F5", "perc", "none"]
OCTAVES = [-1, 0, 1]
KEYS = list(range(-7, 8))

CLEF_SURE = 0.98  # the model's probability needed to force its clef,
KEY_SURE = 0.98  # and its key signature
CONTINUED = "continued"  # marks the prefix a line without clef continues from its voice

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


def keys_against_system(system: list[list[LineReading]]) -> list[bool]:
    """For every line of one printed system (all its staffs, top to bottom): is its key one
    not to force, because at least as many staffs of the system surely read another one?
    The staffs of a system mostly share their key signature. One that stands out may be a
    transposing part, but also a misreading, and the model is sure of both; there the
    transformer's own reading stays. Only staffs with a sure clef and key count, a grand
    staff as two. (NBA, BWV 248 Nr. 28 and 46: the incipit in the old notation, printed
    before the continuo's staff, gave 0 and 1 sharps with 1.000 where 2 and 3 are printed;
    23 Dec 2026.)"""

    def sure_keys(readings: list[LineReading]) -> list[int]:
        return [
            r.key
            for r in readings
            if r.clef in MIDDLE and r.clef_p >= CLEF_SURE and r.key_p >= KEY_SURE
        ]

    votes = Counter(key for readings in system for key in sure_keys(readings))
    result = []
    for readings in system:
        own = {r.key for r in readings if r.key_p >= KEY_SURE}
        result.append(
            any(
                count >= votes[key]
                for key in own
                for other, count in votes.items()
                if other != key
            )
        )
    return result


def voice_prefixes(
    lines: list[list[LineReading]],
    key_blocked: list[bool] | None = None,
    carried: dict[str, str] | None = None,
    origins: list[int | None] | None = None,
    doubted: list[bool] | None = None,
    seconds: list[list[LineReading]] | None = None,
    withheld: list[bool] | None = None,
) -> list[dict[str, str] | None]:
    """The prefix of each line of one voice (its lines in reading order), with a guard: a
    line's clef or key is not forced where the model surely read the voice's other lines
    with another one (most of them agreeing). A part keeps its clef and key from line to
    line, so one line that stands out is more likely a misreading than a change; there
    the transformer's own reading stays. (BGA, BWV 248 Nr. 43: one printed bass clef read
    as C3 with 0.999 among bass clefs read as F4.)

    key_blocked: the lines whose key is not forced, nor continued on later lines, because it
    stands against their system (keys_against_system).
    carried: the clef and key the voice starts the page with by the page before (--carry-in):
    lines without clef continue them until a line prints its own.
    origins (filled in, one per line): for a line which continues a clef the index of the line
    it is from, CARRIED for the page before; None for a line which continues nothing.
    doubted (filled in, one per line): the line's sure clef was not forced because it stands
    against the voice's other lines.
    seconds: what a second model read on the same lines (--clef-key-second): a clef is forced
    or continued only where it reads the same one, see withhold_against_second.
    withheld (filled in, one per line): the line's clef, or its sure "no clef", was not used
    because the second model reads another one."""
    blocked = key_blocked or [False] * len(lines)
    prefixes = [prefix_of_reading(readings) for readings in lines]
    for i, prefix in enumerate(prefixes):
        if blocked[i] and prefix and "key" in prefix:
            eprint("Clef/key model: line", i, "of the voice reads", prefix["key"],
                   "against the other staffs of its system: not forced")
            del prefix["key"]
            if not prefix:
                prefixes[i] = None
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
                if field == "clef" and doubted is not None:
                    doubted[i] = True
        if not prefix:
            prefixes[i] = None
    unknown = None
    if seconds is not None:
        unknown = withhold_against_second(lines, seconds, prefixes)
        if withheld is not None:
            withheld[:] = unknown
    _inherit_on_lines_without_clef(lines, prefixes, blocked, carried, origins, unknown)
    return prefixes


def _second_reads_the_same_clef(first: list[LineReading], second: list[LineReading]) -> bool:
    return len(first) == len(second) and all(
        a.clef == b.clef for a, b in zip(first, second, strict=True)
    )


def withhold_against_second(
    lines: list[list[LineReading]],
    seconds: list[list[LineReading]],
    prefixes: list[dict[str, str] | None],
) -> list[bool]:
    """--clef-key-second, after the other guards: the clef of a line's prefix stays only where
    the second model reads the same clef at the line's start, at any probability; else it is
    taken out of the prefix (a key in it stays: the second opinion is for the clef only). A
    single staff whose start the first model surely reads without clef counts as withheld too
    where the second model sees a clef there: it continues nothing
    (_inherit_on_lines_without_clef). -> per line: withheld. A line without a reading of the
    second model has no second opinion and is withheld as well. Grand staffs have no clef in
    their prefix and are left alone. The rule only takes away: every clef forced or continued
    with a second model is one the first model alone forces or continues too."""
    withheld = [False] * len(lines)
    for i, (first, prefix) in enumerate(zip(lines, prefixes, strict=True)):
        second = seconds[i] if i < len(seconds) else []
        if _second_reads_the_same_clef(first, second):
            continue
        read = " / ".join(r.clef for r in second) or "nothing"
        if prefix and "clef" in prefix:
            eprint("Clef/key model: line", i, "of the voice reads", prefix["clef"],
                   "and the second model", read + ": not forced")
            del prefix["clef"]
            if not prefix:
                prefixes[i] = None
            withheld[i] = True
        elif len(first) == 1 and first[0].clef == "none" and first[0].clef_p >= CLEF_SURE:
            eprint("Clef/key model: line", i, "of the voice prints no clef, the second model",
                   "reads", read + ": continues nothing")
            withheld[i] = True
    return withheld


CARRIED = -1  # origin of a clef continued from the page before (--carry-in)


def _inherit_on_lines_without_clef(
    lines: list[list[LineReading]],
    prefixes: list[dict[str, str] | None],
    key_blocked: list[bool],
    carried: dict[str, str] | None = None,
    origins: list[int | None] | None = None,
    unknown: list[bool] | None = None,
) -> None:
    """A line the model surely reads as printing no clef continues its voice (voice stacks
    cut lines from the middle of a system; old prints leave clefs out on later systems):
    the clef and key in effect are those of the voice's previous line with a prefix. A key
    signature printed on that line (a sure one other than none) wins over the inherited key.
    Without such a previous line nothing is forced. Grand staffs are left alone. The prefix is
    marked CONTINUED: the line is read freely and moved to it afterwards (split_continued).
    (BGA, BWV 248 Nr. 28 B-01: a bass line starting mid-system was read G2 and lost 6 bars.)
    carried: what the page before left the voice with (--carry-in); it stands for a previous
    line with a prefix until a line of the page prints its own clef. (Breitkopf 1812, Mozart
    K. 626: clef and key on some systems only; 333 staffs read with key 0, 25 Dec 2026.)
    unknown: the lines whose clef a second model withheld (withhold_against_second). Such a line
    continues nothing, and the lines after it do not continue what was in effect before it:
    the two models differ on what it starts with, so the clef in effect from there on is not
    known until a line prints one both read alike."""
    last: dict[str, str] | None = dict(carried) if carried and "clef" in carried else None
    source: int | None = CARRIED if last else None
    for i, readings in enumerate(lines):
        if unknown is not None and unknown[i]:
            last = source = None
            continue
        no_clef = (
            len(readings) == 1 and readings[0].clef == "none" and readings[0].clef_p >= CLEF_SURE
        )
        if no_clef and last and "clef" in last and prefixes[i] is None:
            inherited = {"clef": last["clef"]}
            r = readings[0]
            if r.key != 0 and r.key_p >= KEY_SURE and not key_blocked[i]:
                inherited["key"] = f"keySignature_{r.key}"
            elif "key" in last:
                inherited["key"] = last["key"]
            eprint("Clef/key model: line", i, "of the voice prints no clef: continues with",
                   inherited, *(["from the page before"] if source == CARRIED else []))
            inherited[CONTINUED] = "yes"
            prefixes[i] = inherited
            if origins is not None:
                origins[i] = source
        if prefixes[i] and "clef" in prefixes[i]:
            if not prefixes[i].get(CONTINUED):
                source = i
            last = prefixes[i]


def split_continued(
    read: dict[str, str] | None,
) -> tuple[dict[str, str] | None, dict[str, str] | None]:
    """(prefix to force, clef and key to move the line to afterwards). A clef and key a line
    without clef continues are not given to the transformer: on such a line it takes the clef
    token but keeps reading the notes as with the clef it would have written (BGA, BWV 248
    Nr. 5 S: C1 forced, every note a third high, read as G2; 19 Dec 2026). The line is read
    freely and moved to the continued clef and key afterwards (reclef_line)."""
    if read and read.get(CONTINUED):
        return None, {k: v for k, v in read.items() if k != CONTINUED}
    return read, None


STEPS = "CDEFGAB"
SHARPS_ORDER = "FCGDAEB"  # flats in reverse
MAX_OCTAVE = 9  # the transformer's pitches: C0..B9


def _step_number(pitch: str) -> int | None:
    if len(pitch) < 2 or pitch[0] not in STEPS or not pitch[1:].isdigit():  # noqa: PLR2004
        return None
    return int(pitch[1:]) * 7 + STEPS.index(pitch[0])


def _key_lift(fifths: int, step: str) -> str:
    """The lift a key signature gives a note on this step."""
    if fifths > 0 and step in SHARPS_ORDER[:fifths]:
        return "#"
    if fifths < 0 and step in SHARPS_ORDER[::-1][:-fifths]:
        return "b"
    return empty


def reclef_line(symbols: list[EncodedSymbol], continued: dict[str, str]) -> None:
    """Moves a line the transformer read freely to the clef and key it continues: every note
    keeps its place on the staff and is read again with the continued clef; a note which only
    followed the key signature the transformer wrote follows the continued one, a note with an
    accidental of its own keeps it. Stops at a clef within the line (one printed there). A
    line whose start the transformer wrote without a clef is left alone. The clef gets
    "continued" (written -> continued clef and key) in its check."""
    start = key_at = None
    for i, s in enumerate(symbols):
        if s.rhythm.startswith(("note", "rest")):
            break
        if is_lower_position(s.position):
            continue
        if start is None and s.rhythm.startswith("clef_"):
            start = i
        elif start is not None and key_at is None and s.rhythm.startswith("keySignature_"):
            key_at = i
    old_clef = symbols[start].rhythm[len("clef_") :] if start is not None else ""
    new_clef = continued["clef"][len("clef_") :] if "clef" in continued else old_clef
    if old_clef not in MIDDLE or new_clef not in MIDDLE:
        eprint("Clef/key model: no clef at the line's start to move its notes from: left as read")
        return
    assert start is not None
    old_key = int(symbols[key_at].rhythm[len("keySignature_") :]) if key_at is not None else 0
    new_key = int(continued["key"][len("keySignature_") :]) if "key" in continued else old_key
    shift = _step_number(MIDDLE[new_clef]) - _step_number(MIDDLE[old_clef])  # type: ignore
    for s in symbols[start + 1 :]:
        if s.rhythm.startswith("clef"):
            break
        number = _step_number(s.pitch)
        if not s.rhythm.startswith("note") or is_lower_position(s.position) or number is None:
            continue
        if not 0 <= (number + shift) // 7 <= MAX_OCTAVE:
            continue
        pitch = STEPS[(number + shift) % 7] + str((number + shift) // 7)
        if s.lift == _key_lift(old_key, s.pitch[0]):
            s.lift = _key_lift(new_key, pitch[0])
        s.pitch = pitch
    symbols[start].rhythm = "clef_" + new_clef
    symbols[start].check["continued"] = f"{old_clef} {old_key} -> {new_clef} {new_key}"
    if "key" in continued:
        if key_at is not None:
            symbols[key_at].rhythm = continued["key"]
        else:
            key = EncodedSymbol(continued["key"], position=symbols[start].position)
            symbols.insert(start + 1, key)
    eprint("Clef/key model: line read freely as", old_clef, old_key, "moved to", new_clef, new_key)


def carried_prefix(entry: object) -> dict[str, str] | None:
    """One entry of a --carry-in file ({"clef": "C4", "key": -2, ...} or null) as the prefix
    the voice continues, or None where it names no clef the transformer can write."""
    if not isinstance(entry, dict) or entry.get("clef") not in MIDDLE:
        return None
    prefix = {"clef": "clef_" + str(entry["clef"])}
    key = entry.get("key")
    if isinstance(key, int) and not isinstance(key, bool) and key in KEYS:
        prefix["key"] = f"keySignature_{key}"
    return prefix


def line_start(
    readings: list[LineReading],
    prefix: dict[str, str] | None,
    origin: int | None,
    doubted: bool,
    key_blocked: bool,
    symbols: list[EncodedSymbol],
    clef_given: bool = False,
    seconds: list[LineReading] | None = None,
    withheld: bool = False,
) -> dict[str, object]:
    """What a line starts with, for the layout (--line-starts).
    "state": "printed" (the model surely sees a clef), "continued" (surely none: the clef and
    key of an earlier line of the page are used), "carried" (surely none: those of the page
    before, --carry-in), "none" (surely none and nothing to continue: the line is read as the
    transformer guessed), "unsure" (the model is not sure of the clef, or its sure clef stands
    against the voice's other lines: "against_voice", or the second model reads another clef
    or sees one where the model surely sees none: "against_second"), "given" (the user gave the
    line's clef, --prefix: the model's reading decides nothing), "not_read" (no reading of the
    model).
    "read": what the model read per five-line staff of the line (two for a grand staff); with
    a second model (--clef-key-second, seconds) each carries what that one read as "second".
    "clef", "key": what the line's reading starts with in the end (None: nothing written).
    "clefs_inside", "keys_inside": clefs and key signatures the transformer wrote after the
    line's first clef and key (a second clef at the start counts): a change within the line
    it claims, so what the line ends with is not what it starts with."""
    sure = [r.clef_p >= CLEF_SURE for r in readings]
    if clef_given:
        state = "given"
    elif not readings:
        state = "not_read"
    elif prefix and prefix.get(CONTINUED):
        state = "carried" if origin == CARRIED else "continued"
    elif not all(sure) or doubted or withheld:
        state = "unsure"
    elif all(r.clef == "none" for r in readings):
        state = "none"
    elif any(r.clef == "none" for r in readings):
        state = "unsure"  # a grand staff with a clef on one of its staffs only
    else:
        state = "printed"
    read: list[dict[str, object]] = [
        {
            "clef": r.clef,
            "clef_p": round(r.clef_p, 4),
            "key": r.key,
            "key_p": round(r.key_p, 4),
        }
        for r in readings
    ]
    if seconds is not None:
        for n, entry in enumerate(read):
            second = seconds[n] if n < len(seconds) else None
            entry["second"] = second and {
                "clef": second.clef,
                "clef_p": round(second.clef_p, 4),
                "key": second.key,
                "key_p": round(second.key_p, 4),
            }
    out: dict[str, object] = {"state": state, "read": read}
    if doubted:
        out["against_voice"] = True
    if withheld:
        out["against_second"] = True
    if key_blocked:
        out["key_against_system"] = True
    clef = key = None
    clefs_inside: list[str] = []
    keys_inside: list[int] = []
    seen_note = False
    for s in symbols:
        if s.rhythm.startswith(("note", "rest")):
            seen_note = True
        if is_lower_position(s.position):
            continue
        if s.rhythm.startswith("clef_"):
            name = s.rhythm[len("clef_") :]
            if clef is None and not seen_note:
                clef = name
            else:
                clefs_inside.append(name)
        elif s.rhythm.startswith("keySignature_"):
            try:
                number = int(s.rhythm[len("keySignature_") :])
            except ValueError:
                continue
            if key is None and not seen_note:
                key = number
            else:
                keys_inside.append(number)
    out["clef"] = clef
    out["key"] = key
    out["clefs_inside"] = clefs_inside
    out["keys_inside"] = keys_inside
    return out


def merge_prefix(
    given: dict[str, str] | None, read: dict[str, str] | None
) -> dict[str, str] | None:
    """What the user gave (--prefix) wins; the model's reading fills in the rest."""
    if not read:
        return given
    merged = dict(read)
    merged.update(given or {})
    return merged


def annotate(
    symbols: list[EncodedSymbol],
    readings: list[LineReading],
    seconds: list[LineReading] | None = None,
    withheld: bool = False,
) -> None:
    """Write what the model read into the check of the line's first clef and key; where a
    second model withheld the clef (--clef-key-second), the clef says what that one read
    ("second")."""
    if not readings:
        return
    reading = readings[0]
    for start in ("clef", "keySignature"):
        for s in symbols:
            if s.rhythm.startswith(("note", "rest")):
                break
            if s.rhythm.startswith(start) and not is_lower_position(s.position):
                s.check["model"] = reading.describe()
                if withheld and start == "clef":
                    s.check["second"] = seconds[0].describe() if seconds else "not read"
                break

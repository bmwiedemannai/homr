"""
The layout of a page as homr found it, for programs which work with the result:
which staffs form a system, where their lines and the barlines are, and which
MusicXML file holds which systems.

With the layout goes <name>.ink.png, a mask of what the segmentation marked as music
(see music_ink), so that someone who reads the text of the page can take the music out
first: stems and barlines reach into the lines of text between the staffs.

Two things are decided here, both only when the layout is asked for (--write-layout):

- Systems are taken from the print: the staffs of a system are joined by a line at
  their left end, staffs of different systems are not. homr otherwise guesses systems
  from braces, brackets and the spacing on the page.
- A page whose systems don't fit into one set of parts (three staffs in the first
  system, two in the others, and no way to tell which staff is hidden) is not forced
  into one part. It is read in sections of systems which do fit, one MusicXML file
  each, and whoever puts them together knows more about the piece than homr does.
"""

import json

import cv2
import numpy as np

from homr.bounding_boxes import RotatedBoundingBox
from homr.model import InputPredictions, MultiStaff, Staff
from homr.point_mapping import PointMapping
from homr.simple_logging import eprint
from homr.type_definitions import NDArray

MIN_INK_CONTRAST = 40
JOINED_SHARE_OF_ROWS = 0.95
STAFF_SAMPLE_UNITS = 8
LOOK_LEFT_UNITS = 4
LOOK_RIGHT_UNITS = 2
MAX_LINE_UNITS = 3.5
MAX_GAP_UNITS = 0.5
MIN_LINE_UNITS = 0.5


def _ink(region: NDArray) -> NDArray:
    """Mask (0/255) of what is printed in a piece of the page: the paper is its median,
    and the cut is nearer to the paper than to the darkest ink, so that thin strokes a
    scanner turned grey still count."""
    if region.size == 0:
        return np.zeros((1, 1), np.uint8)
    paper, darkest = float(np.median(region)), float(region.min())
    if paper - darkest < MIN_INK_CONTRAST:  # nothing printed here
        return np.zeros(region.shape, np.uint8)
    return (region < paper - 0.3 * (paper - darkest)).astype(np.uint8) * 255


def _dark(wide: NDArray, core: tuple[int, int], staff: NDArray) -> NDArray | None:
    """What is dark in the piece between two staffs where its median is dark, or None
    where the median is paper and _ink saw the piece right.

    Beside a thick bracket most of the piece is ink: its median is the ink, nothing is
    darker, and to _ink the piece looks empty (Peters full score of Haydn's Creation: 110
    of 428 printed systems fell apart there, 26 Dec 2026). staff is a piece of the staff
    next to it, which shows what paper and ink look like at this place of the page (its
    lines are the ink); the cut is the middle between the two. wide is the piece with
    LOOK_LEFT_UNITS more of the page to its left and LOOK_RIGHT_UNITS to its right; the
    piece itself is the columns core[0] to core[1]."""
    if staff.size == 0 or wide.shape[1] <= core[0]:
        return None
    staff_paper = float(np.percentile(staff, 95))
    staff_ink = float(np.percentile(staff, 5))
    if staff_paper - staff_ink < MIN_INK_CONTRAST:
        return None
    middle = (staff_paper + staff_ink) / 2
    if float(np.median(wide[:, core[0] : core[1]])) >= middle:  # the median is paper
        return None
    return np.asarray(wide < middle)


def _thick_line_rows(dark: NDArray, core: tuple[int, int], widest: float) -> NDArray:
    """Per row of the piece between two staffs: does a dark run cross it which is narrow
    and has paper on both sides?

    Dark alone is no line: a shadow at the margin, the black border of a scan, a grey
    block or an inverted page fill the piece too. A row counts only where a dark run
    which touches the piece starts and stops inside dark, with paper on either side, and
    is not wider than widest (bracket and line run together where a scan is coarse)."""
    rows = np.zeros(dark.shape[0], bool)
    padded = np.zeros((dark.shape[0], dark.shape[1] + 2), bool)
    padded[:, 1:-1] = dark
    for number, row in enumerate(padded):
        starts = np.flatnonzero(~row[:-1] & row[1:])  # first column of a run
        stops = np.flatnonzero(row[:-1] & ~row[1:])  # one past its last column
        inside = (starts > 0) & (stops < dark.shape[1])  # paper on either side
        touches = (starts < core[1]) & (stops > core[0])
        rows[number] = bool((inside & touches & (stops - starts <= widest)).any())
    return rows


def _thick_line_band(dark: NDArray, core: tuple[int, int], unit: float) -> bool:
    """Do the rows of the piece between two staffs show one line, the same columns dark
    from staff to staff?

    A run in every row is not yet a line (review of 27 Dec 2026): where the edge of a
    shadow crosses the cut, the grain of a photo leaves single dark pixels with a lighter
    one on either side in nearly every row, and so do a dithered margin, hatching and a
    halftone block. A line is upright: a column of it is dark in nearly all rows
    (JOINED_SHARE_OF_ROWS, as for the rows), a column of the paper beside it in nearly
    none. Columns of the line which lie no more than MAX_GAP_UNITS apart are one band:
    the strokes of a bracket and the line (Peters: two strokes of 0.7 units and the line
    of 0.25, with up to 0.3 units of white between them). The band is the line if

    - it touches the piece and has at least MIN_LINE_UNITS of such columns: we only ask
      because more than half of the piece is dark, and a bracket with its line has
      twice that or more (0.9 to 2.0 units at 276 places of three prints),
    - there is a column of paper on either side of it in what we see, and
    - from paper to paper it is not wider than MAX_LINE_UNITS (1.2 to 2.7 units at
      those places). A brace beside the bracket and the clefs of staffs which stand
      close are neither line nor paper, so the paper need not be next to the band.

    Grain, dither and halftone have no such columns, a shadow or a border has no paper to
    its left, hatching is one band as wide as the hatching."""
    share = dark.mean(axis=0)
    line = np.flatnonzero(share > JOINED_SHARE_OF_ROWS)
    paper = np.flatnonzero(share < 1 - JOINED_SHARE_OF_ROWS)
    if line.size == 0:
        return False
    # the bands, as places in line: they end where more white follows than a band has
    ends = np.flatnonzero(np.diff(line) > int(MAX_GAP_UNITS * unit) + 1)
    firsts = np.concatenate(([0], ends + 1))
    lasts = np.concatenate((ends, [line.size - 1]))
    for first, last in zip(firsts, lasts, strict=True):
        left, right = paper[paper < line[first]], paper[paper > line[last]]
        if line[first] >= core[1] or line[last] < core[0] or left.size == 0 or right.size == 0:
            continue
        thick_enough = last - first + 1 >= MIN_LINE_UNITS * unit
        if thick_enough and right[0] - left[-1] - 1 <= MAX_LINE_UNITS * unit:
            return True
    return False


def are_joined(image: NDArray, upper: Staff, lower: Staff) -> bool:
    """Do two staffs belong to one system? Then a line joins them at their left end."""
    a, b = upper.grid[0], lower.grid[0]
    unit = (a.y[4] - a.y[0]) / 4
    x = int(max(a.x, b.x))
    top, bottom = int(a.y[-1] + unit / 2), int(b.y[0] - unit / 2)
    left, right = max(int(x - 1.5 * unit), 0), int(x + 1.5 * unit)
    gap = image[top:bottom, left:right]
    if gap.ndim > 2:  # noqa: PLR2004
        gap = gap.min(axis=2)
    if gap.size == 0:
        return False
    if float(_ink(gap).any(axis=1).mean()) > JOINED_SHARE_OF_ROWS:
        return True
    # not by the median of the piece. A thick bracket beside the line?
    far_left = max(int(x - (1.5 + LOOK_LEFT_UNITS) * unit), 0)
    wide = image[top:bottom, far_left : int(x + (1.5 + LOOK_RIGHT_UNITS) * unit)]
    # the upper staff from its left end on: paper and the ink of its lines at this place
    staff = image[int(a.y[0]) : int(a.y[-1]) + 1, max(x, 0) : int(x + STAFF_SAMPLE_UNITS * unit)]
    if wide.ndim > 2:  # noqa: PLR2004
        wide, staff = wide.min(axis=2), staff.min(axis=2)
    core = (left - far_left, left - far_left + gap.shape[1])
    dark = _dark(wide, core, staff)
    if dark is None:
        return False
    rows = _thick_line_rows(dark, core, MAX_LINE_UNITS * unit)
    # when in doubt not joined, as before: a run in the rows and one band in the columns
    return float(rows.mean()) > JOINED_SHARE_OF_ROWS and _thick_line_band(dark, core, unit)


def regroup_by_system_line(image: NDArray, systems: list[MultiStaff]) -> list[MultiStaff]:
    """Systems as the line at the left end of the staffs shows them."""
    staffs = sorted((staff for row in systems for staff in row.staffs), key=lambda s: s.min_y)
    connections = {id(staff): row.connections for row in systems for staff in row.staffs}
    groups: list[list[Staff]] = []
    for staff in staffs:
        if groups and are_joined(image, groups[-1][-1], staff):
            groups[-1].append(staff)
        else:
            groups.append([staff])
    before = [len(row.staffs) for row in systems]
    after = [len(group) for group in groups]
    if before != after:
        eprint("Systems by the line which joins their staffs:", after, "instead of", before)
    result = []
    for group in groups:
        seen: list[RotatedBoundingBox] = []
        for staff in group:
            seen.extend(c for c in connections.get(id(staff), []) if c not in seen)
        result.append(MultiStaff(group, seen))
    return result


def split_into_sections(systems: list[MultiStaff]) -> list[list[MultiStaff]]:
    """Runs of systems which can be read as one set of parts."""
    from homr.staff_parsing import _assign_parts  # noqa: PLC0415

    def fits(run: list[MultiStaff]) -> bool:
        return len({len(row.staffs) for row in run}) == 1 or _assign_parts(run) is not None

    sections: list[list[MultiStaff]] = []
    for row in systems:
        if sections and fits([*sections[-1], row]):
            sections[-1].append(row)
        else:
            sections.append([row])
    if len(sections) > 1:
        eprint("The layout changes on the page, sections of", [len(s) for s in sections], "systems")
    return sections


def describe(  # type: ignore[no-untyped-def]
    sections: list[list[MultiStaff]],
    files: list[str],
    bar_lines: list[RotatedBoundingBox],
    to_input,
    line_starts: dict[int, dict[str, object]] | None = None,
    page_width: dict[str, object] | None = None,
) -> dict[str, object]:
    """The layout in pixels of the image which was given to homr.
    line_starts (--line-starts): what every line starts with, by the id of its Staff
    (clef_key_model.line_start); each staff of the layout then has it as "start", a grand
    staff's two staffs each with their own reading, "from" as {"system", "staff"} of the
    layout.
    page_width (--min-staff-space): for a page with tiny staffs, the width it was read at
    first and in the end, the staff space at first and what decided the width."""

    def point(x: float, y: float) -> list[int]:
        px, py = to_input((float(x), float(y)))
        return [round(px), round(py)]

    place: dict[int, dict[str, int]] = {}  # id of a Staff -> its first staff in the layout
    count = 0
    for section in sections:
        for row in section:
            index = 0
            for staff in row.staffs:
                place[id(staff)] = {"system": count, "staff": index}
                index += max(len(staff.grid[0].y) // 5, 1) if staff.grid else 1
            count += 1
    systems = []
    section_list = []
    for file, section in zip(files, sections, strict=True):
        section_list.append({"file": file, "systems": []})
        for row in section:
            staffs = []
            for unit, staff in enumerate(row.staffs):
                lines_per_staff = 5
                for first in range(0, len(staff.grid[0].y), lines_per_staff):
                    # the five lines of one staff, sampled along the staff
                    lines = [
                        [point(p.x, p.y[first + k]) for p in staff.grid]
                        for k in range(lines_per_staff)
                    ]
                    staffs.append(
                        {
                            "unit": unit,
                            "grand": bool(staff.is_grandstaff),
                            "space": round(
                                abs(lines[4][0][1] - lines[0][0][1]) / 4, 2
                            ),
                            "lines": lines,
                        }
                    )
                    start = (line_starts or {}).get(id(staff))
                    if start is not None:
                        mine = dict(start)
                        readings = mine.get("read")
                        if isinstance(readings, list):
                            mine["read"] = (
                                readings[first // lines_per_staff]
                                if first // lines_per_staff < len(readings)
                                else None
                            )
                        if "from" in mine:
                            mine["from"] = place.get(mine["from"])  # type: ignore[call-overload]
                        staffs[-1]["start"] = mine
            top = min(staff.min_y for staff in row.staffs)
            bottom = max(staff.max_y for staff in row.staffs)
            left = min(staff.min_x for staff in row.staffs)
            right = max(staff.max_x for staff in row.staffs)
            bars = []
            for bar in bar_lines:
                x, y = bar.center
                if top <= y <= bottom and left - 1 <= x <= right + 1:
                    half = max(bar.size) / 2
                    bars.append([*point(x, y - half), point(x, y + half)[1]])
            section_list[-1]["systems"].append(len(systems))  # type: ignore[attr-defined]
            systems.append({"staffs": staffs, "barlines": sorted(bars)})
    result: dict[str, object] = {"version": 1, "sections": section_list, "systems": systems}
    if page_width is not None:
        result["page_width"] = page_width
    return result


def music_ink(predictions: InputPredictions) -> NDArray:
    """
    What the segmentation marked as music, 0 or 255, in the size of the page homr works
    on. These are its five classes: staff lines, noteheads, stems and barlines, clefs
    with key signatures and accidentals, braces and brackets with the lines which join
    staffs.

    The segmentation has no class for beams, flags, rests, dots, time signatures,
    ledger lines, slurs, ties, dynamics or any text: they are not in the mask.
    """
    marked = (
        predictions.staff
        | predictions.notehead
        | predictions.stems_rest
        | predictions.clefs_keys
        | predictions.symbols
    )
    return (marked > 0).astype(np.uint8) * 255


def write_ink(
    path: str, ink: NDArray, to_input: PointMapping, input_shape: tuple[int, int]
) -> None:
    """
    Writes the mask as an 8 bit PNG which has the size of the image that was given to
    homr and lies on it. `to_input` maps the mask to that image, by a scale and an offset.
    """
    height, width = ink.shape[:2]
    left, top = (round(v) for v in to_input((0.0, 0.0)))
    right, bottom = (round(v) for v in to_input((float(width), float(height))))
    result = np.zeros(input_shape, np.uint8)
    if right > left and bottom > top:
        scaled = cv2.resize(ink, (right - left, bottom - top), interpolation=cv2.INTER_NEAREST)
        # the part of it which lies on the image
        x0, y0 = max(left, 0), max(top, 0)
        x1, y1 = min(right, input_shape[1]), min(bottom, input_shape[0])
        if x1 > x0 and y1 > y0:
            result[y0:y1, x0:x1] = scaled[y0 - top : y1 - top, x0 - left : x1 - left]
    if not cv2.imwrite(path, result):
        raise OSError("Failed to write " + path)


def write(path: str, layout: dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(layout, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")

import itertools
import math
from typing import Any

import cv2
import numpy as np

from homr import clef_key_model, constants, octave_clefs
from homr.debug import Debug
from homr.image_utils import crop_image_and_return_new_top
from homr.model import MultiStaff, Staff
from homr.point_mapping import PointMapping, chain, identity, undo_crop, undo_resize
from homr.position_snap import snap_to_noteheads
from homr.self_check import check_against_noteheads
from homr.staff_of_head import move_notes_to_the_staff_of_their_head, staff_of_heads
from homr.simple_logging import eprint
from homr.staff_dewarping import StaffDewarping, dewarp_staff_image
from homr.staff_parsing_tromr import parse_staff_tromr
from homr.staff_regions import StaffRegions
from homr.system_repair import _layout
from homr.transformer.configs import Config, default_config
from homr.transformer.vocabulary import EncodedSymbol, remove_duplicated_symbols
from homr.triplet_restoration import restore_unmarked_triplets
from homr.tuplet_repair import repair_tuplets as repair_tuplets_by_measure_length
from homr.type_definitions import NDArray

tr_omr_max_height = default_config.max_height
tr_omr_max_width = default_config.max_width


def get_tr_omr_canvas_size(
    image_shape: tuple[int, ...], margin_top: int = 0, margin_bottom: int = 0
) -> NDArray:
    tr_omr_max_height_with_margin = tr_omr_max_height - margin_top - margin_bottom
    tr_omr_ratio = float(tr_omr_max_height_with_margin) / tr_omr_max_width
    height, width = image_shape[:2]

    # Calculate the new size such that it fits exactly into the
    # tr_omr_max_height and tr_omr_max_width
    # while maintaining the aspect ratio of height and width.

    if height / width > tr_omr_ratio:
        # The height is the limiting factor.
        new_shape = [
            int(width / height * tr_omr_max_height_with_margin),
            tr_omr_max_height_with_margin,
        ]
    else:
        # The width is the limiting factor.
        new_shape = [tr_omr_max_width, int(height / width * tr_omr_max_width)]
    return np.array(new_shape)


def _canvas_y_offset(resized_height: int, margin_top: int = 0, margin_bottom: int = 0) -> int:
    tr_omr_max_height_with_margin = tr_omr_max_height - margin_top - margin_bottom
    return (tr_omr_max_height_with_margin - resized_height) // 2 + margin_top


def center_image_on_canvas(
    image: NDArray, canvas_size: NDArray, margin_top: int = 0, margin_bottom: int = 0
) -> NDArray:
    is_grayscale = image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1)

    resized = cv2.resize(image, canvas_size)  # type: ignore

    if is_grayscale:
        new_image = np.full(
            (tr_omr_max_height, tr_omr_max_width),
            255,
            dtype=np.uint8,
        )
    else:
        new_image = np.full(
            (tr_omr_max_height, tr_omr_max_width, 3),
            255,
            dtype=np.uint8,
        )

    x_offset = 0
    y_offset = _canvas_y_offset(resized.shape[0], margin_top, margin_bottom)

    new_image[
        y_offset : y_offset + resized.shape[0],
        x_offset : x_offset + resized.shape[1],
    ] = resized

    return new_image


def add_image_into_tr_omr_canvas(image: NDArray) -> NDArray:
    new_shape = get_tr_omr_canvas_size(image.shape)
    new_image = center_image_on_canvas(image, new_shape)
    return new_image


def remove_black_contours_at_edges_of_image(gray: NDArray, unit_size: float) -> NDArray:
    _, thresh = cv2.threshold(gray, 97, 255, cv2.THRESH_BINARY)
    thresh = 255 - thresh
    contours, _hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    threshold = constants.black_spot_removal_threshold(unit_size)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < threshold or h < threshold:
            continue
        is_at_edge_of_image = x == 0 or y == 0 or x + w == gray.shape[1] or y + h == gray.shape[0]
        if not is_at_edge_of_image:
            continue
        average_gray_intensity = 127
        is_mostly_dark = np.mean(thresh[y : y + h, x : x + w]) < average_gray_intensity
        if is_mostly_dark:
            continue
        gray[y : y + h, x : x + w] = 255
    return gray


def _calculate_region(staff: Staff, regions: StaffRegions) -> NDArray:
    x_min = staff.min_x - 2 * staff.average_unit_size
    x_max = staff.max_x + 2 * staff.average_unit_size
    y_min = max(
        staff.min_y - 4 * staff.average_unit_size,
        regions.get_start_of_closest_staff_above(staff.min_y),
    )
    y_max = min(
        staff.max_y + 4 * staff.average_unit_size,
        regions.get_start_of_closest_staff_below(staff.max_y),
    )
    return np.array([int(x_min), int(y_min), int(x_max), int(y_max)])


def prepare_staff_image(
    debug: Debug,
    index: int,
    staff: Staff,
    staff_image: NDArray,
    regions: StaffRegions,
    reduce_by_area: bool = False,
) -> tuple[NDArray, Staff, PointMapping]:
    """
    Returns the staff image for the transformer, the staff in the coordinates of that image
    and a mapping from the coordinates of that image back to the coordinates of the page.
    reduce_by_area: average the pixels when the page gets smaller, for a page wider than
    usual (linear interpolation leaves out pixels below half the size).
    """
    region = _calculate_region(staff, regions)
    image_dimensions = get_tr_omr_canvas_size(
        (int(region[3] - region[1]), int(region[2] - region[0]))
    )
    scaling_factor = image_dimensions[1] / (region[3] - region[1])
    page_shape = staff_image.shape
    staff_image = cv2.resize(
        staff_image,
        (int(staff_image.shape[1] * scaling_factor), int(staff_image.shape[0] * scaling_factor)),
        interpolation=cv2.INTER_AREA if reduce_by_area and scaling_factor < 1 else cv2.INTER_LINEAR,
    )
    undo_scaling = undo_resize(page_shape, staff_image.shape)
    region = np.round(region * scaling_factor)
    eprint("Dewarping staff", index)
    region_step1 = np.array(region) + np.array([-10, -50, 10, 50])
    staff_image, top_left = crop_image_and_return_new_top(staff_image, *region_step1)
    undo_crop1 = undo_crop(*top_left)
    region_step2 = np.array(region) - np.array([*top_left, *top_left])
    top_left = top_left / scaling_factor
    staff = _dewarp_staff(staff, None, top_left, scaling_factor)
    dewarp = dewarp_staff_image(staff_image, staff, index, debug)
    staff_image = dewarp.dewarp(staff_image)
    staff_image, top_left = crop_image_and_return_new_top(staff_image, *region_step2)
    undo_crop2 = undo_crop(*top_left)
    scaling_factor = 1

    eprint("Dewarping staff", index, "done")

    staff_image = remove_black_contours_at_edges_of_image(staff_image, staff.average_unit_size)
    before_canvas_shape = staff_image.shape
    staff_image = center_image_on_canvas(staff_image, image_dimensions)
    canvas_content_shape = (int(image_dimensions[1]), int(image_dimensions[0]))
    to_page = chain(
        undo_crop(0, -_canvas_y_offset(canvas_content_shape[0])),
        undo_resize(before_canvas_shape, canvas_content_shape),
        undo_crop2,
        dewarp.undewarp_point,
        undo_crop1,
        undo_scaling,
    )
    debug.write_image_with_fixed_suffix(f"_staff-{index}_input.jpg", staff_image)
    if debug.debug:
        transformed_staff = _dewarp_staff(staff, dewarp, top_left, scaling_factor)
        transformed_staff_image = staff_image.copy()
        for symbol in transformed_staff.symbols:
            center = symbol.center
            cv2.circle(transformed_staff_image, (int(center[0]), int(center[1])), 5, (0, 0, 255))
            cv2.putText(
                transformed_staff_image,
                type(symbol).__name__,
                (int(center[0]), int(center[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (0, 0, 255),
                1,
            )
        debug.write_image_with_fixed_suffix(
            f"_staff-{index}_debug_annotated.jpg", transformed_staff_image
        )
    return staff_image, staff, to_page


def _dewarp_staff(
    staff: Staff, dewarp: StaffDewarping | None, region: NDArray, scaling: float
) -> Staff:
    """
    Applies the same transformation on the staff coordinates as we did on the image.
    """

    def transform_coordinates(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        x -= region[0]
        y -= region[1]
        if dewarp is not None:
            x, y = dewarp.dewarp_point((x, y))
        x = x * scaling
        y = y * scaling
        return x, y

    return staff.transform_coordinates(transform_coordinates)


def _get_symbol_center(symbol: EncodedSymbol) -> tuple[float, float] | None:
    if symbol.coordinates is None or symbol.rhythm.startswith("chord"):
        return None
    center = np.asarray(symbol.coordinates, dtype=np.float64).reshape(-1)
    if len(center) < 2 or math.isnan(center[0]) or math.isnan(center[1]):  # noqa: PLR2004
        return None
    return float(center[0]), float(center[1])


def parse_staff_image(
    debug: Debug,
    index: int,
    staff: Staff,
    image: NDArray,
    regions: StaffRegions,
    config: Config,
    page_to_input_image: PointMapping = identity,
    prefix: dict[str, str] | None = None,
) -> list[EncodedSymbol]:
    if not getattr(config, "legacy_staffs", False):
        region = _calculate_region(staff, regions)
        empty = region[3] <= region[1] or region[2] <= region[0]
        size = (region[3] - region[1], region[2] - region[0])
        if empty or min(get_tr_omr_canvas_size(size)) < 1:
            # squeezed to nothing between its neighbors (a staff found twice, or lines of
            # text taken for a staff): there is no image to read, the staff stays empty
            eprint("No image for staff", index, "region", [int(v) for v in region])
            return []
    staff_image, transformed_staff, staff_to_page = prepare_staff_image(
        debug,
        index,
        staff,
        image,
        regions=regions,
        reduce_by_area=getattr(config, "reduce_by_area", False),
    )
    eprint("Running TrOmr inference on staff image", index)
    result = parse_staff_tromr(
        staff_image=staff_image, staff=transformed_staff, config=config, prefix=prefix
    )
    for symbol in result:
        center = _get_symbol_center(symbol)
        if center is not None:
            symbol.image_coordinates = page_to_input_image(staff_to_page(center))
    # the attention point is rough: move notes onto the detected noteheads
    heads = [page_to_input_image(note.center) for note in staff.get_notes()]
    a = page_to_input_image((0.0, 0.0))
    b = page_to_input_image((0.0, float(staff.average_unit_size)))
    unit = math.hypot(b[0] - a[0], b[1] - a[1])
    moved = snap_to_noteheads(result, heads, unit)
    eprint("Snapped", moved, "note positions to noteheads on staff", index)
    restaffed = move_notes_to_the_staff_of_their_head(
        result, heads, staff.get_notes(), staff_of_heads(staff)
    )
    if restaffed:
        eprint("Moved", restaffed, "notes to the staff their notehead lies in on staff", index)
    check_against_noteheads(result, heads, staff.get_notes())
    if debug.debug:
        result_image = staff_image.copy()
        for i, symbol in enumerate(result):
            center = _get_symbol_center(symbol)
            if center is None:
                continue
            center_int = (int(center[0]), int(center[1]))
            cv2.circle(result_image, center_int, 5, color=(0, 0, 255), thickness=2)
            cv2.putText(
                result_image,
                str(i) + ": " + symbol.rhythm,
                (center_int[0], center_int[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (0, 0, 255),
                1,
            )

        debug.write_image_with_fixed_suffix(f"_staff-{index}_output.jpg", result_image)
    return result


def _slots_in_layout(row: tuple[bool, ...], layout: tuple[bool, ...]) -> tuple[int, ...] | None:
    """
    The staffs of the layout which the staffs of a system are, None if that isn't
    unique, e.g. a system shows only the piano as the voice is hidden.
    """
    matches = [
        slots
        for slots in itertools.combinations(range(len(layout)), len(row))
        if all(
            layout[slot] == is_grandstaff for slot, is_grandstaff in zip(slots, row, strict=True)
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _assign_parts(staffs: list[MultiStaff]) -> list[tuple[int, ...]] | None:
    """
    For every system the parts which its staffs belong to, the parts are the staffs
    of the largest system. None if a system doesn't fit into it unambiguously.
    """
    layouts = {_layout(row) for row in staffs}
    largest = max(layouts, key=len)
    if any(len(layout) == len(largest) and layout != largest for layout in layouts):
        return None
    result = []
    for row in staffs:
        slots = _slots_in_layout(_layout(row), largest)
        if slots is None:
            return None
        result.append(slots)
    return result


def _measure_rests_like(symbols: list[EncodedSymbol], is_grandstaff: bool) -> list[EncodedSymbol]:
    """
    Rests for a staff which is hidden in a system: one per measure of the symbols
    another staff of the system has, with the same barlines.
    """
    positions = ["upper", "lower"] if is_grandstaff else ["upper"]
    result: list[EncodedSymbol] = []
    in_measure = False
    for symbol in symbols:
        if symbol.rhythm.startswith(("note", "rest")) and not in_measure:
            for i, position in enumerate(positions):
                if i > 0:
                    result.append(EncodedSymbol("chord"))
                result.append(EncodedSymbol("measureRest", position=position))
            in_measure = True
        elif "barline" in symbol.rhythm or "repeat" in symbol.rhythm:
            result.append(EncodedSymbol(symbol.rhythm))
            in_measure = False
    return result


def _clean_up_voice(
    symbols: list[EncodedSymbol], repair_tuplets: bool = False
) -> list[EncodedSymbol]:
    fix_tuplets = repair_tuplets_by_measure_length if repair_tuplets else None
    return restore_unmarked_triplets(remove_duplicated_symbols(symbols, fix_tuplets=fix_tuplets))


def _prefix_tokens(entry: dict[str, Any]) -> dict[str, str]:
    """{"clef": "C1", "key": 2, "time": "3/4"} -> decoder tokens. A clef with an 8 below
    it (G2-8) is forced as its plain clef; the octave is a matter of --octave-clefs."""
    out = {}
    if entry.get("clef"):
        out["clef"] = "clef_" + str(entry["clef"]).split("-")[0].split("+")[0]
    if entry.get("key") is not None:
        out["key"] = f"keySignature_{int(entry['key'])}"
    if entry.get("time"):
        out["time"] = "timeSignature/" + str(entry["time"]).split("/")[-1]
    if out and entry.get("put_in") is False:
        out["put_in"] = "no"
    return out


def prefix_of_voice(
    spec: dict[str, Any] | None, voice: int, voices: int, lines_belong_together: bool
) -> dict[str, str] | None:
    """The prefix for staff `voice` of a system (see --prefix). spec is {"clef", "key",
    "time"} for every staff or {"parts": [{...}, ...]} with one entry per staff of a
    system. If the parts do not fit the page (another number of staffs per system, or
    a layout that changes), only what all parts share is forced."""
    if not spec:
        return None
    parts = spec.get("parts")
    if not parts:
        return _prefix_tokens(spec)
    if len(parts) == voices and lines_belong_together:
        return _prefix_tokens(dict(parts[voice], **({"put_in": False} if spec.get("put_in") is False else {})))
    common = {}
    for field in ("key", "time"):
        values = {str(p.get(field)) for p in parts}
        if len(values) == 1 and parts[0].get(field) is not None:
            common[field] = parts[0][field]
    if spec.get("put_in") is False:
        common["put_in"] = False
    return _prefix_tokens(common) or None


def _bar_count(symbols: list[EncodedSymbol]) -> int:
    ends = ("barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd",
            "repeatEndStart")
    bars, open_bar = 0, False
    for s in symbols:
        if s.rhythm in ends:
            if open_bar:
                bars += 1
            open_bar = False
        elif s.rhythm.startswith(("note", "rest")):
            open_bar = True
    return bars + (1 if open_bar else 0)


def _tokens(symbols: list[EncodedSymbol]) -> list[str]:
    return [f"{s.rhythm} {s.pitch} {s.lift} {s.position}" for s in symbols]


def record_candidates(
    config: Config, index: int, row: int, voice: int, result: list[EncodedSymbol]
) -> None:
    """With --alternatives: what the sidecar <name>.candidates.json gets of this staff."""
    if getattr(config, "alternatives", 0) <= 0:
        return
    alts = getattr(config, "last_alternatives", [])
    staff: dict[str, Any] = {
        "staff": index,
        "row": row,
        "voice": voice,
        "bars": _bar_count(result),
        "tokens": _tokens(result),
        "alternatives": [],
    }
    for alt in alts:
        before = result[: alt["index"]]
        staff["alternatives"].append(
            {
                "bar": _bar_count(before),
                "first": alt["index"],
                "step": alt["step"],
                "head": alt["head"],
                "margin": alt["margin"],
                "logp": alt["logp"],
                "logp_greedy": alt["logp_greedy"],
                "tokens": _tokens(alt["symbols"]),
            }
        )
    config.candidates.append(staff)  # type: ignore[attr-defined]
    config.last_alternatives = []  # type: ignore[attr-defined]


def parse_staffs(
    debug: Debug,
    staffs: list[MultiStaff],
    image: NDArray,
    config: Config,
    selected_staff: int = -1,
    page_to_input_image: PointMapping = identity,
    all_staffs: list[MultiStaff] | None = None,
    octave_clef_image: NDArray | None = None,
    repair_tuplets: bool = False,
    clef_key: "tuple[clef_key_model.ClefKeyModel, NDArray] | None" = None,
    carry_in: list[object] | None = None,
    line_starts: dict[int, dict[str, object]] | None = None,
    clef_key_second: "clef_key_model.ClefKeyModel | None" = None,
) -> list[list[EncodedSymbol]]:
    """
    Dewarps each staff and then runs it through an algorithm which extracts
    the rhythm and pitch information.

    page_to_input_image maps the coordinates of image back to the image the user provided,
    it's used to fill EncodedSymbol.image_coordinates.

    octave_clef_image is the image the user provided in grayscale. If it's given, then
    clefs with an 8 below them are looked for in it, see homr/octave_clefs.py.

    repair_tuplets: see homr/tuplet_repair.py.

    clef_key: a model which reads every line's clef and key signature before the
    transformer does, with the grayscale image the user provided; where it is sure, they
    are the line's forced prefix, see homr/clef_key_model.py.

    carry_in: per staff of the first of these systems the clef and key the page before left
    it with (--carry-in; an entry is {"clef": "C4", "key": -2, ...} or None), used where the
    first system has as many staffs as there are entries.

    line_starts: filled with what every line starts with (clef_key_model.line_start), by
    the id of its Staff; "from" there is the id of the Staff a continued clef is from.

    clef_key_second: with clef_key, a second model which reads the same line starts; a clef
    is forced or continued only where both read the same one (--clef-key-second).
    """
    parts = [tuple(range(len(row.staffs))) for row in staffs]
    systems = list(range(len(staffs)))  # the printed system each row of staffs is from
    lines_belong_together = True
    if len({len(staff.staffs) for staff in staffs}) > 1:
        # The voices are read across systems, a system with fewer staffs hides some
        assigned = _assign_parts(staffs)
        if assigned is None:
            eprint("The layout changes on the page, reading every staff on its own")
            systems = [k for k, row in enumerate(staffs) for _ in row.break_apart()]
            staffs = [single for staff in staffs for single in staff.break_apart()]
            parts = [(0,)] * len(staffs)
            lines_belong_together = False
        else:
            eprint("Staffs are hidden in some systems, parts of the systems:", assigned)
            parts = assigned
    # For simplicity we call every staff in a multi staff a voice,
    # even if it's part of a grand staff.
    number_of_voices = max(len(staff.staffs) for staff in staffs)
    layout = next(_layout(row) for row in staffs if len(row.staffs) == number_of_voices)
    i = 0
    results: dict[tuple[int, int], list[EncodedSymbol]] = {}
    clefs: dict[tuple[int, int], list[octave_clefs.ClefFinding]] = {}
    # staffs of the page which are not read here still limit how far a staff image reaches
    regions = StaffRegions(all_staffs if all_staffs is not None else staffs)
    # the model reads every line's start first: the lines of a voice check each other, and
    # the staffs of a system each other's key
    model_prefix: dict[tuple[int, int], dict[str, str] | None] = {}
    model_readings: dict[tuple[int, int], list[clef_key_model.LineReading]] = {}
    model_origin: dict[tuple[int, int], tuple[int, int] | int | None] = {}
    model_doubted: dict[tuple[int, int], bool] = {}
    second_readings: dict[tuple[int, int], list[clef_key_model.LineReading]] = {}
    second_withheld: dict[tuple[int, int], bool] = {}
    key_blocked: dict[tuple[int, int], bool] = {}
    carried_of_voice: dict[int, dict[str, str]] = {}
    if carry_in is not None and staffs:
        if not lines_belong_together or len(parts[0]) != len(carry_in):
            eprint("Carry-in:", len(carry_in), "staffs before this page,",
                   len(parts[0]) if lines_belong_together else "single",
                   "staffs in its first system: nothing carried")
        else:
            for slot, voice in enumerate(parts[0]):
                carried = clef_key_model.carried_prefix(carry_in[slot])
                if carried:
                    carried_of_voice[voice] = carried
    if clef_key is not None:
        for voice in range(number_of_voices):
            keys = [k for k, row in enumerate(staffs) if voice in parts[k]]
            for k in keys:
                staff = staffs[k].staffs[parts[k].index(voice)]
                model_readings[(k, voice)] = clef_key_model.read_line(
                    clef_key[0], clef_key[1], staff, page_to_input_image
                )
                if clef_key_second is not None:
                    second_readings[(k, voice)] = clef_key_model.read_line(
                        clef_key_second, clef_key[1], staff, page_to_input_image
                    )
        for system in sorted(set(systems)):
            in_system = [line for line in sorted(model_readings) if systems[line[0]] == system]
            against = clef_key_model.keys_against_system([model_readings[x] for x in in_system])
            key_blocked.update(zip(in_system, against, strict=True))
        for voice in range(number_of_voices):
            keys = [k for k, row in enumerate(staffs) if voice in parts[k]]
            groups = [keys] if lines_belong_together else [[k] for k in keys]
            for group in groups:
                origins: list[int | None] = [None] * len(group)
                doubted = [False] * len(group)
                withheld = [False] * len(group)
                found = clef_key_model.voice_prefixes(
                    [model_readings[(k, voice)] for k in group],
                    [key_blocked[(k, voice)] for k in group],
                    # the page before speaks for the voice only where its first line is in
                    # the page's first system
                    carried_of_voice.get(voice) if group and group[0] == 0 else None,
                    origins,
                    doubted,
                    [second_readings[(k, voice)] for k in group]
                    if clef_key_second is not None
                    else None,
                    withheld,
                )
                for n, (k, prefix) in enumerate(zip(group, found, strict=True)):
                    model_prefix[(k, voice)] = prefix
                    origin = origins[n]
                    model_origin[(k, voice)] = (
                        (group[origin], voice) if origin is not None and origin >= 0 else origin
                    )
                    model_doubted[(k, voice)] = doubted[n]
                    second_withheld[(k, voice)] = withheld[n]
    for voice in range(number_of_voices):
        for staff_index, row in enumerate(staffs):
            if voice not in parts[staff_index]:
                continue
            if selected_staff >= 0 and staff_index != selected_staff:
                eprint("Ignoring staff due to selected_staff argument", i)
                i += 1
                continue
            staff = row.staffs[parts[staff_index].index(voice)]
            prefix = prefix_of_voice(
                getattr(config, "prefix", None), voice, number_of_voices, lines_belong_together
            )
            readings: list[clef_key_model.LineReading] = []
            seconds: list[clef_key_model.LineReading] | None = None
            withheld_here = False
            continued = None
            clef_given = bool(prefix and "clef" in prefix)  # by --prefix: the user knows the clef
            if clef_key is not None:
                readings = model_readings[(staff_index, voice)]
                if clef_key_second is not None:
                    seconds = second_readings[(staff_index, voice)]
                    withheld_here = second_withheld.get((staff_index, voice), False)
                    eprint("Clef/key model, staff", i, ", second model:",
                           " / ".join(r.describe() for r in seconds) or "not read",
                           *(["-> clef withheld"] if withheld_here else []))
                read, continued = clef_key_model.split_continued(model_prefix[(staff_index, voice)])
                if continued and prefix:
                    continued = {k: v for k, v in continued.items() if k not in prefix} or None
                prefix = clef_key_model.merge_prefix(prefix, read)
                eprint("Clef/key model, staff", i, ":",
                       " / ".join(r.describe() for r in readings) or "not read", "-> prefix", prefix)
            result_staff = parse_staff_image(
                debug,
                i,
                staff,
                image,
                regions,
                config,
                page_to_input_image,
                prefix=prefix,
            )
            clef_key_model.annotate(result_staff, readings, seconds, withheld_here)
            record_candidates(config, i, staff_index, voice, result_staff)
            if continued:
                clef_key_model.reclef_line(result_staff, continued)
            if clef_key is not None:
                origin = model_origin.get((staff_index, voice))
                if line_starts is not None:
                    start = clef_key_model.line_start(
                        readings,
                        model_prefix[(staff_index, voice)],
                        origin if isinstance(origin, int) else None,
                        model_doubted.get((staff_index, voice), False),
                        key_blocked.get((staff_index, voice), False),
                        result_staff,
                        clef_given,
                        seconds,
                        withheld_here,
                    )
                    if isinstance(origin, tuple):
                        source = staffs[origin[0]]
                        start["from"] = id(source.staffs[parts[origin[0]].index(voice)])
                    line_starts[id(staff)] = start
            i += 1
            if len(result_staff) == 0:
                eprint("Skipping empty staff", i - 1)
                continue
            results[(staff_index, voice)] = result_staff
            if octave_clef_image is not None:
                clefs[(staff_index, voice)] = octave_clefs.examine_line(
                    octave_clef_image, staff, result_staff, page_to_input_image, debug.clefs_keys
                )

    if octave_clef_image is not None:
        lines = [(key[1], (results[key], clefs[key])) for key in sorted(results)]
        if lines_belong_together:
            for voice in range(number_of_voices):
                octave_clefs.decide_voice([line for v, line in lines if v == voice])
        else:
            for _, line in lines:
                octave_clefs.decide_voice([line])

    voices = []
    for voice in range(number_of_voices):
        result_for_voice = []
        for staff_index, slots in enumerate(parts):
            symbols = results.get((staff_index, voice))
            shown = [results[(staff_index, v)] for v in slots if (staff_index, v) in results]
            if voice not in slots and len(shown) > 0:
                symbols = _measure_rests_like(shown[0], layout[voice])
            if symbols is None:
                continue
            result_for_voice.extend(symbols)
            result_for_voice.append(EncodedSymbol("newline"))

        voices.append(_clean_up_voice(result_for_voice, repair_tuplets))
    return voices

"""
Snap the image positions of notes to the detected noteheads.

The transformer has no explicit positional output; homr estimates a note's
position from the center of attention (EncodedSymbol.image_coordinates).
That point is near the symbol, but it can be off by a few staff spaces and,
on dense or indented systems, compressed or even out of order. The
segmentation found the noteheads of the staff (Staff.get_notes()) at exact
positions, and the order of the notes in the transformer output is reliable,
so each note (or chord) is paired with a notehead column:

- as many columns as note groups: pair them in order;
- otherwise: a monotone alignment by x that pairs a group only with a column
  within MAX_DX staff spaces and leaves the rest unpaired (they keep the
  attention position).

The notes of a chord take the heads of their column in the order of the print: the
upper staff's notes above the lower staff's, within a staff the higher pitch above the
lower one. Among the placements in that order the one nearest to the attention points
wins, so they decide which heads stay free where the column has more heads than the
chord has notes, and which notes share a head where it has fewer. An attention point
can be off by several staff spaces for one note of a chord, and two notes of a chord
often have theirs at nearly one place: a note that took the head nearest to it took
another note's, which took the next one's (a photo of a song book: A4 on the head of
the tenor's A3, the tenor on the bass's, the bass on the soprano's).

The order of the print is what the transformer read, and that can be wrong: a pitch
an octave off, a note given to the other staff. Then the attention points lie in
another order than the pitches, and the order of the pitches would take the wrongly
read note's neighbours off their heads too. So the placement in the order of the
attention points is tried as well, and it wins where the attention points are
clearly nearer to it: by more than half of what the two placements differ by.

Two voices on one pitch of one staff (a unison) are printed as one head and share it.
"""

from homr.self_check import _diatonic
from homr.transformer.vocabulary import EncodedSymbol, is_lower_position

COLUMN_DX = 0.8  # heads closer than this (staff spaces) in x form one column
MAX_DX = 3.0  # farthest pairing in the alignment (staff spaces)
SKIP_COST = 3.0  # cost of leaving a group or a column unpaired
SHARE_COST = 1e9  # two notes of different pitch on one head: only where heads are missing
# the order of the attention points wins over the order of the print where it brings the
# notes nearer to their attention points by more than this share of the distance between
# the two placements (0: always, 1: never)
ATTENTION_WINS = 0.5


def _note_groups(symbols: list[EncodedSymbol]) -> list[list[EncodedSymbol]]:
    groups: list[list[EncodedSymbol]] = []
    join_next = False
    for symbol in symbols:
        if symbol.rhythm.startswith("chord"):
            join_next = True
            continue
        if symbol.rhythm.startswith("note"):
            if join_next and groups:
                groups[-1].append(symbol)
            else:
                groups.append([symbol])
        join_next = False
    return [g for g in groups if all(s.image_coordinates is not None for s in g)]


def _columns(heads: list[tuple[float, float]], unit: float) -> list[list[tuple[float, float]]]:
    columns: list[list[tuple[float, float]]] = []
    for head in sorted(heads):
        if columns and head[0] - columns[-1][-1][0] < COLUMN_DX * unit:
            columns[-1].append(head)
        else:
            columns.append([head])
    return columns


def _align(xs: list[float], cx: list[float], unit: float) -> dict[int, int]:
    """Monotone alignment of xs to cx minimizing sum |dx| / unit."""
    n, m = len(xs), len(cx)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == inf:
                continue
            if i < n and c + SKIP_COST < cost[i + 1][j]:
                cost[i + 1][j] = c + SKIP_COST
                back[i + 1][j] = (i, j)
            if j < m and c + SKIP_COST < cost[i][j + 1]:
                cost[i][j + 1] = c + SKIP_COST
                back[i][j + 1] = (i, j)
            if i < n and j < m:
                d = abs(xs[i] - cx[j]) / unit
                if d <= MAX_DX and c + d < cost[i + 1][j + 1]:
                    cost[i + 1][j + 1] = c + d
                    back[i + 1][j + 1] = (i, j)
    pairs: dict[int, int] = {}
    i, j = n, m
    while (i, j) != (0, 0):
        prev = back[i][j]
        if prev is None:
            break
        if prev == (i - 1, j - 1):
            pairs[i - 1] = j - 1
        i, j = prev
    return pairs


def snap_to_noteheads(
    symbols: list[EncodedSymbol], heads: list[tuple[float, float]], unit: float
) -> int:
    """
    Moves the image_coordinates of the notes in `symbols` onto the noteheads
    `heads` (same coordinate system, `unit` = staff space there). Returns the
    number of notes that were moved.
    """
    groups = _note_groups(symbols)
    if not groups or not heads or unit <= 0:
        return 0
    columns = _columns(heads, unit)
    xs = [sum(s.image_coordinates[0] for s in g) / len(g) for g in groups]  # type: ignore[index]
    cx = [sum(h[0] for h in col) / len(col) for col in columns]
    if len(groups) == len(columns):
        pairs = dict(enumerate(range(len(columns))))
    else:
        pairs = _align(xs, cx, unit)
    moved = 0
    for gi, ci in pairs.items():
        for symbol, head in zip(groups[gi], _heads_of_chord(groups[gi], columns[ci]), strict=True):
            symbol.image_coordinates = (float(head[0]), float(head[1]))
            moved += 1
    return moved


Head = tuple[float, float]


def _heads_of_chord(group: list[EncodedSymbol], column: list[Head]) -> list[Head]:
    """The head of every note of a chord, from the heads of its column."""
    voices: dict[tuple[bool, str], list[int]] = {}  # the notes of a voice, as places in group
    for n, symbol in enumerate(group):
        voices.setdefault((is_lower_position(symbol.position), symbol.pitch), []).append(n)
    steps = {voice: _diatonic(voice[1]) for voice in voices}
    if any(step is None for step in steps.values()):
        order = list(voices)
        places = _nearest_heads([_attention_y(group, voices[voice]) for voice in order], column)
    else:
        # top to bottom, as printed: the upper staff first, the higher pitch first
        order = sorted(voices, key=lambda voice: (voice[0], -(steps[voice] or 0)))
        ys = [_attention_y(group, voices[voice]) for voice in order]
        places = _heads_in_order(ys, column)
        # top to bottom as the attention points lie (on a line the nearest placement keeps
        # their order); voices at one height stay in the order of the print
        by_y = sorted(range(len(ys)), key=lambda i: (ys[i], i))
        if by_y != list(range(len(ys))):
            other = [column[0]] * len(ys)
            for i, head in zip(by_y, _heads_in_order([ys[i] for i in by_y], column), strict=True):
                other[i] = head
            nearer = sum(
                abs(a[1] - y) - abs(b[1] - y) for a, b, y in zip(places, other, ys, strict=True)
            )
            apart = sum(abs(a[1] - b[1]) for a, b in zip(places, other, strict=True))
            if nearer > ATTENTION_WINS * apart:
                places = other
    result = [column[0]] * len(group)
    for voice, head in zip(order, places, strict=True):
        for n in voices[voice]:
            result[n] = head
    return result


def _attention_y(group: list[EncodedSymbol], notes: list[int]) -> float:
    return sum(group[n].image_coordinates[1] for n in notes) / len(notes)  # type: ignore[index]


def _heads_in_order(ys: list[float], column: list[Head]) -> list[Head]:
    """A head for each of the voices at ys (attention points, in the order of the print
    from top to bottom): no voice above the one before it, as near to the attention
    points as that allows, and two voices on one head only where heads are missing."""
    heads = sorted(column, key=lambda head: (head[1], head[0]))
    inf = float("inf")
    # cost[i][j]: the voices up to i placed, voice i on head j
    cost = [[inf] * len(heads) for _ in ys]
    back = [[0] * len(heads) for _ in ys]
    for i, y in enumerate(ys):
        best, best_at = inf, 0  # the cheapest place of the voice before, on a head above j
        for j, head in enumerate(heads):
            here = abs(head[1] - y)
            if i == 0:
                cost[i][j] = here
                continue
            before, at = best, best_at
            if cost[i - 1][j] + SHARE_COST < before:
                before, at = cost[i - 1][j] + SHARE_COST, j
            cost[i][j], back[i][j] = here + before, at
            if cost[i - 1][j] < best:
                best, best_at = cost[i - 1][j], j
    j = min(range(len(heads)), key=lambda j: (cost[-1][j], j))
    result = []
    for i in range(len(ys) - 1, -1, -1):
        result.append(heads[j])
        j = back[i][j]
    return result[::-1]


def _nearest_heads(ys: list[float], column: list[Head]) -> list[Head]:
    """Where a pitch has no place in the order: every voice takes the free head nearest
    to its attention point, in the order of the output."""
    free = list(column)
    result = []
    for y in ys:
        head = min(free, key=lambda h: abs(h[1] - y))
        if len(free) > 1:
            free.remove(head)
        result.append(head)
    return result

"""
Tuplets by the length of the measure.

The transformer reads a tuplet as note values of their own (an eighth in a triplet is
note_12). It adds tuplets which are not printed and misses some which are, and
vocabulary._fix_over_eager_tuplets answers the first by taking every tuplet out of any
measure which is shorter than the usual one. In music which is full of tuplets one
misread note in a measure takes all of them out (triplet_restoration.py, which runs
afterwards, brings back those which it can), and a measure which is too long because
a member of a tuplet was read as a plain note stays so.

With --repair-tuplets a measure which does not have the usual length is brought to it
by the fewest changes between plain and tuplet note values which fit exactly:

- too short: some of its tuplets are none;
- too long: a plain value next to tuplets is part of the tuplet, e.g. a quarter under
  a triplet bracket.

Where a few changes don't do it, all of them together are tried: a measure of sixteenths
with fingering numbers is read as tuplets from end to end.

If nothing fits, the page decides. Where a measure of the usual length has tuplets, they
belong to the music, and the measure is left as it was read. Where none has, a measure
which is too short loses its tuplets as before.

A note which was changed says so in its check: "tuplet" is "made" or "taken".

(Also demanding that tuplet groups fill whole beats was tried and read worse.)
"""

import itertools
from fractions import Fraction

from homr.simple_logging import eprint
from homr.transformer.vocabulary import (
    EncodedSymbol,
    _flatten_measures,
    _get_duration_of_measure,
    _get_typical_duration_of_measures,
    _group_into_measures,
)
from homr.triplet_restoration import _as_triplet

Chord = list[EncodedSymbol]

# A change is looked for among this many places of a measure, and at most this many are
# changed, or all places of the measure at once
MAX_CANDIDATES = 12
MAX_CHANGES = 6
# A plain value this many chords from a tuplet can be part of it
NEXT_TO_TUPLET = 2


def _step(chord: Chord) -> tuple[Chord, Fraction]:
    """The notes and rests which decide how long a chord lasts (its shortest), and that length."""
    timed = [
        s
        for s in chord
        if s.rhythm.startswith(("note", "rest")) and s.get_duration().fraction > 0
    ]
    if not timed:
        return [], Fraction(0)
    shortest = min(s.get_duration().fraction for s in timed)
    return [s for s in timed if s.get_duration().fraction == shortest], shortest


def _without_tuplet(symbol: EncodedSymbol) -> EncodedSymbol:
    return symbol.remove_tuplet()


def _has_tuplets(measure: list[Chord]) -> bool:
    return any(symbol.is_tuplet() for chord in measure for symbol in chord)


def _take_tuplets_out(measure: list[Chord]) -> list[Chord]:
    result = []
    for chord in measure:
        result.append([])
        for before in chord:
            after = before.remove_tuplet()
            if after is not before:
                after.check = {**before.check, "tuplet": "taken"}
            result[-1].append(after)
    return result


def fit_measure(measure: list[Chord], typical: Fraction) -> list[Chord]:
    """
    Brings a measure to the usual length by the fewest changes between plain and tuplet
    note values. If no change fits exactly, it is returned as it is.
    """
    total = _get_duration_of_measure(measure)
    if not typical or total == typical:
        return measure
    steps = [shortest for shortest, length in map(_step, measure) if length]
    tuplets = [n for n, shortest in enumerate(steps) if any(s.is_tuplet() for s in shortest)]
    if total > typical:
        change, sign = _as_triplet, "made"
        candidates = [
            n
            for n, shortest in enumerate(steps)
            if n not in tuplets
            and any(abs(n - t) <= NEXT_TO_TUPLET for t in tuplets)
            and all(change(s) is not s for s in shortest)
        ]
    else:
        change, sign = _without_tuplet, "taken"
        candidates = tuplets
    few = (
        chosen
        for size in range(1, min(len(candidates), MAX_CHANGES) + 1)
        for chosen in itertools.combinations(candidates[:MAX_CANDIDATES], size)
    )
    for chosen in itertools.chain(few, [tuple(candidates)]):
        swap = {id(s): change(s) for n in chosen for s in steps[n]}
        trial = [[swap.get(id(s), s) for s in chord] for chord in measure]
        if _get_duration_of_measure(trial) == typical:
            for before, after in ((s, swap[id(s)]) for n in chosen for s in steps[n]):
                if after is not before:
                    after.check = {**before.check, "tuplet": sign}
            return trial
    return measure


def repair_tuplets(chords: list[Chord]) -> list[Chord]:
    """Stands in for vocabulary._fix_over_eager_tuplets."""
    measures = _group_into_measures(chords)
    typical = _get_typical_duration_of_measures(measures)
    tuplets_hold = any(
        _has_tuplets(measure) and _get_duration_of_measure(measure) == typical
        for measure in measures
    )
    result = []
    for i, measure in enumerate(measures):
        fitted = fit_measure(measure, typical)
        if (
            fitted is measure
            and not tuplets_hold
            and _has_tuplets(measure)
            and _get_duration_of_measure(measure) < typical
        ):
            fitted = _take_tuplets_out(measure)
        if fitted is not measure:
            eprint("Changed tuplets in measure #", i + 1)
        result.append(fitted)
    return _flatten_measures(result)

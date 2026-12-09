"""Round 2 labels from omrpipe jobs of other prints (Gloria born-digital editions outside the
evaluation movements, Requiem AMA): homr's own tokens where the bar is trusted, no loss elsewhere.

For a job: its page images were read by extract.py (EX/NAME/staffs.json); the job's manifest
(out/manifest.json, bars with note positions, rest bars under "empty") places every bar of the
job's reading on a homr staff of the page (by the notes' height inside the staff box), in order of
x; a staff whose bar count differs from homr's barline groups is left out. A bar is trusted when
it is in TRUST (part id, bar number) and homr's bar here gives the same notes (onset:pitch/dur,
octave fitted per staff) as the job's reading of it (work-bars.json): its tokens keep the full loss
(aux 1). Every other token gets aux 2 (no loss in any branch; still the decoder's input). Staffs
without a trusted bar are left out.

usage: build_jobs.py EX OUT --jobs JOBS.json
JOBS.json: [{"name": prefix of the EX page names, "manifest": path, "work_bars": path,
             "parts": [part ids in score order], "trust": [[part, bar], ...],
             "pages": {"p001-t1": "EX page name", ...}, "source": "gloria-ly" ...}]
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict
from fractions import Fraction

from training.ft.build_set import BARLINES, LETTERS, SEMI, LIFT_ALTER, kern_dur, split_bars

NAME_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def wb_events(notes):
    """work-bars notes ["0:D5/1", ...] -> sorted [(onset, midi, dur)] (rests are not listed)."""
    out = []
    for n in notes:
        m = re.match(r"([\d./]+):([A-G])(#{0,2}|b{0,2})(-?\d+)/([\d./]+)$", n)
        if not m:
            return None
        alt = m[3].count("#") - m[3].count("b")
        midi = 12 * (int(m[4]) + 1) + NAME_SEMI[m[2]] + alt
        out.append((Fraction(m[1]), midi, Fraction(m[5])))
    return sorted(out)


def homr_events(bar_lines, shift=0):
    """homr bar -> sorted [(onset, midi, dur)] of its notes (chords at one onset), None if unknown."""
    out, t = [], Fraction(0)
    for ln in bar_lines:
        mems = [m.split() for m in ln.split("&")]
        if not mems or len(mems[0]) != 6:
            r = ln.split()[0]
            if r.startswith(("clef", "keySignature", "timeSignature", "volta", "dynamic")):
                continue
            return None
        step = None
        for f in mems:
            r = f[0]
            if r.startswith(("clef", "dynamic")):
                continue
            d = kern_dur(r)
            if d is None:
                continue
            if d == -1:
                return None
            if r.startswith("note"):
                m = re.match(r"([A-G])(\d)$", f[1])
                if not m:
                    return None
                midi = 12 * (int(m[2]) + 1) + SEMI[LETTERS.index(m[1])] + LIFT_ALTER.get(f[2], 0) + shift
                out.append((t, midi, d))
            step = d if step is None else step
        if step is not None:
            t += step
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ex")
    ap.add_argument("out")
    ap.add_argument("--jobs", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tok"), exist_ok=True)
    stats = Counter()
    index = defaultdict(list)
    for job in json.load(open(a.jobs)):
        man = json.load(open(job["manifest"]))
        wb = json.load(open(job["work_bars"]))
        wb = wb.get("parts", wb)
        trust = {(p, int(b)) for p, b in job["trust"]}
        bars_by_page = defaultdict(list)
        for pg in man["pages"] + man.get("empty", []):
            stem = os.path.basename(pg["image"])[:-4]
            for b in pg["bars"]:
                pts = [(n["x"], n["y"]) for n in b["notes"] if n.get("x") is not None]
                if pts:
                    bars_by_page[stem].append((b["id"], pts))
        for stem, exname in sorted(job["pages"].items()):
            sj = os.path.join(a.ex, exname, "staffs.json")
            if not os.path.exists(sj):
                stats["page_not_extracted"] += 1
                continue
            res = json.load(open(sj))
            if "error" in res:
                stats["page_error"] += 1
                continue
            mbars = bars_by_page.get(stem, [])
            for st in res["staffs"]:
                stats["staff"] += 1
                x0, y0, x1, y1 = st["box"]
                h = y1 - y0
                mine = []
                for bid, pts in mbars:
                    ys = sorted(p[1] for p in pts)
                    ym = ys[len(ys) // 2]
                    xs = [p[0] for p in pts]
                    if y0 - 0.6 * h <= ym <= y1 + 0.6 * h and x0 - 50 <= min(xs) <= x1 + 50:
                        mine.append((min(xs), bid))
                mine.sort()
                # several manifest bars at one x (two parts on one staff): ambiguous, leave out
                ids = [bid for _x, bid in mine]
                parts_here = {bid.split("/")[0] for bid in ids}
                prefix, bars, ends = split_bars(st["tokens"])
                if bars and not bars[-1] and ends[-1] is None:
                    bars, ends = bars[:-1], ends[:-1]
                if len(parts_here) != 1 or len(ids) != len(bars) or not bars:
                    stats["staff_unmatched"] += 1
                    continue
                pi = int(next(iter(parts_here))[1:]) - 1
                part = job["parts"][pi]
                got = wb.get(part, [])
                # octave fit per staff on the bars both have notes in
                best = None
                for sh in (0, -12, 12):
                    n = 0
                    for bid, bl in zip(ids, bars):
                        num = int(bid.rsplit("/b", 1)[1])
                        ref = got[num - 1] if 0 < num <= len(got) else None
                        e1 = homr_events(bl, sh)
                        e2 = wb_events(ref["notes"]) if ref else None
                        n += bool(e1 and e2 and e1 == e2)
                    if best is None or n > best[0]:
                        best = (n, sh)
                shift = best[1]
                lines, aux, ntr = list(prefix), [2] * len(prefix), 0
                for bid, bl, end in zip(ids, bars, ends):
                    num = int(bid.rsplit("/b", 1)[1])
                    ref = got[num - 1] if 0 < num <= len(got) else None
                    ok = (part, num) in trust and ref is not None and \
                        homr_events(bl, shift) == wb_events(ref["notes"]) and homr_events(bl, shift)
                    lines += bl
                    aux += [1 if ok else 2] * len(bl)
                    if end is not None:
                        lines.append(end)
                        aux.append(1 if ok else 2)
                    ntr += bool(ok)
                    stats["bars_trusted" if ok else "bars_untrusted"] += 1
                    if (part, num) in trust and not ok:
                        stats["bars_trusted_but_reading_differs"] += 1
                if ntr == 0:
                    stats["staff_no_trusted_bar"] += 1
                    continue
                # the clef/key/time of a staff with trusted bars: homr read them as the job did
                aux[:len(prefix)] = [1] * len(prefix)
                name = f"{exname}-{st['index']}"
                tk = os.path.join(a.out, "tok", name + ".tokens")
                ax = os.path.join(a.out, "tok", name + ".aux")
                open(tk, "w").write("\n".join(lines) + "\n")
                open(ax, "w").write("".join(str(x) for x in aux) + "\n")
                index[job["source"]].append(
                    f"{os.path.realpath(os.path.join(a.ex, exname, 'staff-%d.png' % st['index']))},"
                    f"{os.path.realpath(tk)},{os.path.realpath(ax)}")
                stats["staff_used"] += 1
                stats[f"staff_used_{job['source']}"] += 1
    for src, lst in index.items():
        open(os.path.join(a.out, f"index-{src}.txt"), "w").write("\n".join(sorted(lst)) + "\n")
    json.dump(dict(sorted(stats.items())), open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()

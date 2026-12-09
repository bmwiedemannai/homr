"""N9 step 3c: LilyPond-rendered single staffs of real (non-BWV-248) music for the homr
fine-tune, so the decoder does not only see BWV 248's music.

Music: the music21 corpus (Palestrina, Bach chorales, Monteverdi, Haydn, Mozart, Beethoven,
folk tunes ...), every file whose name starts with bwv248 left out. One staff line = 4-7
consecutive bars of one part; only lines whose bars are monophonic (no chords, no second
voice), with printable durations (no tuplets) and a bar length that matches the time
signature (pickups allowed in the first bar of a piece).

Look: random engraving weights (the synth_style ranges: staff line, beam, stem, slur
thickness, head size), random staff size, and optional scan filters on the image (blur,
noise, salt-and-pepper, threshold to 1 bit, slight rotation, JPEG). Seeded: the same seed
gives the same pages (LilyPond itself is deterministic).

Output: OUT/pages/s<NNNNN>.png (one staff line per page) and OUT/labels.jsonl with the
source bars per page: {"page", "source", "part", "clef", "key", "time", "bars": [[[onset,
midi, dur], ...], ...]} (sounding pitches, written for the clef as printed). Then run
extract.py on OUT/pages and build_n9.py --synth OUT/labels.jsonl.

usage: synth_m21.py OUT [--n 3000] [--seed 1209] [--shard K/N]
"""
import argparse
import json
import os
import random
import subprocess
import tempfile
from collections import Counter
from fractions import Fraction

import cv2
import numpy as np

CLEFS = {"treble": "treble", "bass": "bass", "alto": "alto", "tenor": "tenor",
         "soprano": "soprano", "treble8vb": "treble_8"}
LY_NAMES = "c cis d ees e f fis g aes a bes b".split()
DUR = {Fraction(4): "1", Fraction(3): "2.", Fraction(2): "2", Fraction(3, 2): "4.",
       Fraction(1): "4", Fraction(3, 4): "8.", Fraction(1, 2): "8", Fraction(3, 8): "16.",
       Fraction(1, 4): "16", Fraction(1, 8): "32", Fraction(7, 4): "4..", Fraction(7, 2): "2..",
       Fraction(6): "1.", Fraction(8): "\\breve"}


def corpus_files():
    from music21 import corpus
    out = []
    for p in corpus.getPaths():
        b = os.path.basename(str(p)).lower()
        if b.startswith("bwv248"):
            continue
        out.append(str(p))
    return sorted(out)


def ly_pitch(step, alter, octave):
    names = {"C": "c", "D": "d", "E": "e", "F": "f", "G": "g", "A": "a", "B": "b"}
    acc = {0: "", 1: "is", -1: "es", 2: "isis", -2: "eses"}.get(alter)
    if acc is None:
        return None
    n = names[step] + acc
    if n in ("eeses",):
        return None
    marks = octave - 3
    return n + ("'" * marks if marks > 0 else "," * (-marks))


def part_lines(score, rnd, src):
    """[(meta, [bar events], ly body)] candidate lines of one score."""
    from music21 import clef as m21clef, key as m21key, meter, note, stream
    out = []
    for pi, part in enumerate(score.parts):
        meas = list(part.getElementsByClass(stream.Measure))
        if len(meas) < 4:
            continue
        cur_clef, cur_key, cur_time = "treble", 0, None
        info = []
        for mi, m in enumerate(meas):
            for c in m.getElementsByClass(m21clef.Clef):
                cur_clef = CLEFS.get(type(c).__name__.replace("Clef", "").lower(), None) or \
                    {"G": "treble", "F": "bass", "C": "alto"}.get(c.sign, "treble")
                if c.sign == "C" and c.line == 4:
                    cur_clef = "tenor"
                if c.sign == "C" and c.line == 1:
                    cur_clef = "soprano"
                if c.sign == "G" and c.octaveChange == -1:
                    cur_clef = "treble_8"
            for k in m.getElementsByClass(m21key.KeySignature):
                cur_key = k.sharps
            for ts in m.getElementsByClass(meter.TimeSignature):
                cur_time = ts.ratioString
            ok = len(m.voices) == 0 and cur_time is not None
            ev, ly, t = [], [], Fraction(0)
            for n in (m.notesAndRests if ok else []):
                d = Fraction(n.duration.quarterLength).limit_denominator(64)
                if n.duration.isGrace or d not in DUR or n.duration.tuplets:
                    ok = False
                    break
                if isinstance(n, note.Rest):
                    ly.append("r" + DUR[d])
                elif isinstance(n, note.Note):
                    p = n.pitch
                    lp = ly_pitch(p.step, int(p.accidental.alter) if p.accidental else 0, p.octave)
                    if lp is None:
                        ok = False
                        break
                    tie = "~" if n.tie is not None and n.tie.type in ("start", "continue") else ""
                    ly.append(lp + DUR[d] + tie)
                    ev.append([str(t), p.midi, str(d)])
                else:
                    ok = False
                    break
                t += d
            if ok:
                num, den = (int(x) for x in cur_time.split("/"))
                full = Fraction(4 * num, den)
                if t != full and not (mi == 0 and 0 < t < full):
                    ok = False
            info.append((ok, cur_clef, cur_key, cur_time, ev, " ".join(ly), t))
        i = 0
        while i < len(info):
            n = rnd.randint(4, 7)
            chunk = info[i:i + n]
            i += n
            if len(chunk) < 4 or not all(c[0] for c in chunk):
                continue
            if len({(c[1], c[2], c[3]) for c in chunk}) != 1:
                continue
            ok, clf, key, tim, _e, _l, t0 = chunk[0]
            if not any(c[4] for c in chunk):
                continue
            out.append(({"source": src, "part": pi, "clef": clf, "key": key, "time": tim,
                         "partial": str(t0) if t0 != Fraction(4 * int(tim.split('/')[0]), int(tim.split('/')[1])) else None},
                        [c[4] for c in chunk], " | ".join(c[5] for c in chunk)))
    return out


KEYS = {k: n for k, n in zip(range(-7, 8), ["ces", "ges", "des", "aes", "ees", "bes", "f", "c",
                                             "g", "d", "a", "e", "b", "fis", "cis"])}


def ly_doc(meta, body, rnd):
    w = {"staff": round(rnd.uniform(1.0, 2.6), 2), "beam": round(rnd.uniform(0.48, 0.70), 2),
         "beamlen": round(rnd.uniform(0.8, 1.0), 2), "stem": round(rnd.uniform(1.3, 2.0), 2),
         "slur": round(rnd.uniform(1.2, 2.6), 2), "head": round(rnd.uniform(0, 0.6), 2),
         "size": rnd.choice([16, 18, 20, 22, 24])}
    partial = f"\\partial {DUR[Fraction(meta['partial'])]}" if meta["partial"] and Fraction(meta["partial"]) in DUR else ""
    if meta["partial"] and not partial:
        return None, w
    ly = f"""\\version "2.24.0"
#(set-global-staff-size {w['size']})
\\paper {{ indent = 0 paper-width = 21\\cm paper-height = 8\\cm ragged-right = ##f
  oddHeaderMarkup = "" evenHeaderMarkup = "" oddFooterMarkup = "" evenFooterMarkup = "" }}
\\header {{ tagline = ##f }}
\\layout {{ \\context {{ \\Score \\remove "Bar_number_engraver" }} }}
{{
  \\override Staff.StaffSymbol.thickness = #{w['staff']}
  \\override Beam.beam-thickness = #{w['beam']}
  \\override Beam.length-fraction = #{w['beamlen']}
  \\override Stem.thickness = #{w['stem']}
  \\override Slur.thickness = #{w['slur']}
  \\override Tie.thickness = #{w['slur']}
  \\override NoteHead.font-size = #{w['head']}
  \\clef "{meta['clef']}" \\key {KEYS[meta['key']]} \\major \\time {meta['time']} {partial}
  {body} \\bar "|"
}}
"""
    return ly, w


def scan_filters(img, rnd):
    """Optional degradations: each applied with some probability."""
    g = img.astype(np.float32)
    used = []
    if rnd.random() < 0.5:
        k = rnd.choice([3, 5])
        g = cv2.GaussianBlur(g, (k, k), 0)
        used.append("blur")
    if rnd.random() < 0.3:
        a = rnd.uniform(-0.6, 0.6)
        h, w = g.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        g = cv2.warpAffine(g, M, (w, h), borderValue=255)
        used.append("rot")
    if rnd.random() < 0.5:
        nrng = np.random.default_rng(rnd.randrange(1 << 30))
        g = g + nrng.normal(0, rnd.uniform(4, 18), g.shape)
        used.append("noise")
    if rnd.random() < 0.3:
        nrng = np.random.default_rng(rnd.randrange(1 << 30))
        m = nrng.random(g.shape)
        g[m < 0.002] = 0
        g[m > 0.998] = 255
        used.append("speckle")
    g = np.clip(g, 0, 255).astype(np.uint8)
    if rnd.random() < 0.4:
        _, g = cv2.threshold(g, rnd.randint(110, 190), 255, cv2.THRESH_BINARY)
        used.append("1bit")
    elif rnd.random() < 0.3:
        q = rnd.randint(35, 80)
        _, b = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, q])
        g = cv2.imdecode(b, cv2.IMREAD_GRAYSCALE)
        used.append("jpeg")
    return g, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1209)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    from music21 import converter
    k, nsh = (int(x) for x in a.shard.split("/"))
    rnd = random.Random(a.seed)
    files = corpus_files()
    rnd.shuffle(files)
    os.makedirs(os.path.join(a.out, "pages"), exist_ok=True)
    lab = open(os.path.join(a.out, f"labels-{k}.jsonl"), "w")
    made = 0
    per_file = max(1, a.n // 600)
    per_coll = Counter()
    cap = max(1, int(0.25 * a.n / nsh))          # no collection over a quarter of the lines
    idx = 0
    for fi, f in enumerate(files):
        if made >= a.n // nsh + 1:
            break
        if fi % nsh != k:
            continue
        coll = os.path.basename(os.path.dirname(f))
        if per_coll[coll] >= cap:
            continue
        frnd = random.Random(f"{a.seed}-{os.path.basename(f)}")
        try:
            sc = converter.parse(f)
            if not hasattr(sc, "parts") or not sc.parts:
                continue
            lines = part_lines(sc, frnd, os.path.relpath(f, os.path.dirname(os.path.dirname(f))))
        except Exception:
            continue
        frnd.shuffle(lines)
        for li, (meta, bars, body) in enumerate(lines[:per_file]):
            ly, w = ly_doc(meta, body, frnd)
            if ly is None:
                continue
            name = f"s{k:02d}{fi:04d}{li:02d}"
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "x")
                open(p + ".ly", "w").write(ly)
                r = subprocess.run(["lilypond", "-dno-point-and-click", "-o", p, p + ".ly"],
                                   capture_output=True, text=True)
                if r.returncode or not os.path.exists(p + ".pdf"):
                    continue
                subprocess.run(["pdftoppm", "-png", "-gray", "-r", str(a.dpi), "-singlefile", p + ".pdf", p],
                               check=True, capture_output=True)
                img = cv2.imread(p + ".png", cv2.IMREAD_GRAYSCALE)
            ys, xs = np.where(img < 200)
            if not len(ys):
                continue
            img = img[max(0, ys.min() - 60):ys.max() + 60, :]
            img, used = scan_filters(img, frnd)
            cv2.imwrite(os.path.join(a.out, "pages", name + ".png"), img)
            lab.write(json.dumps({"page": name + ".png", **meta, "weights": w, "filters": used,
                                  "bars": bars}, sort_keys=True) + "\n")
            made += 1
            per_coll[coll] += 1
    print(made, "pages", dict(per_coll))


if __name__ == "__main__":
    main()

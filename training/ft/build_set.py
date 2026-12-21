"""Build the real-print + synthetic training set for the homr fine-tune from extract.py output.

real   BWV 248 voice-stack pages (reader-v4 real data: which bars stand on which staff, the
       truth of every bar, merge.fmt strings). For every homr staff of a page matched to a
       label staff (by height) whose bar count equals the label's: bars where homr's reading
       equals the truth keep homr's own tokens (incl. its slurs and articulations); wrong bars
       are corrected from the truth: if notes/rests and durations agree only the pitches are
       replaced (spelled after the key), otherwise the bar is written from the truth with the
       articulation/slur loss switched off (aux = 0) for its tokens. Staffs with bars of
       unknown truth, chords in corrected bars or unaligned bars are left out.
synth  e11c synthetic pages (labels jsonl: printed tokens per staff, top to bottom): staffs
       matched in order when homr finds as many staffs as the label has; e11c tokens are
       converted to homr tokens; chords/two voices left out; aux = 0 everywhere (the e11c
       labels hold no slurs/articulations except ties and fermatas).
Output: OUT/tok/NAME.tokens (homr token lines), NAME.aux (one 0/1 per line), index files
"image,tokens,aux" (index-real-SRC.txt, index-syn.txt, index-val.txt) and stats.json.

usage: build_set.py EX_DIR OUT --labels GLOB --pages-jsonl GLOB --synth-labels GLOB
                    [--exclude-mvts 1,5,12,23,...] [--val-frac 0.05]
"""
import argparse
import difflib
import glob
import json
import os
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction

LETTERS = "CDEFGAB"
SEMI = [0, 2, 4, 5, 7, 9, 11]
SHARP_ORDER = "FCGDAEB"
LIFT_ALTER = {"#": 1, "b": -1, "##": 2, "bb": -2, "N": 0, "_": 0, ".": 0}
ALTER_LIFT = {1: "#", -1: "b", 2: "##", -2: "bb"}
BARLINES = {"barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd", "repeatEndStart"}
NAMES = "C C# D D# E F F# G G# A A# B".split()


def key_alter(sig):
    alt = {c: 0 for c in LETTERS}
    if sig > 0:
        for c in SHARP_ORDER[:sig]:
            alt[c] = 1
    elif sig < 0:
        for c in reversed(SHARP_ORDER[sig:]):
            alt[c] = -1
    return alt


def kern_dur(rhythm):
    """Duration in quarters of a note_/rest_ token, None for grace notes, -1 if unknown."""
    m = re.match(r"(note|rest)_(\d+)(G?)(\.*)$", rhythm)
    if not m:
        return -1
    if m[3]:
        return None
    base = int(m[2])
    if base == 0:
        d = Fraction(8)  # breve (rest_0 is also the whole-measure rest, handled by the caller)
    elif base & (base - 1) == 0:
        d = Fraction(4, base)
    else:
        n = 1 << (base.bit_length() - 1)
        d = Fraction(4, n) * Fraction(n, base)
    add = d / 2
    for _ in m[4]:
        d += add
        add /= 2
    return d


def parse_line(line):
    out = []
    for e in line.split("&"):
        f = e.split()
        if len(f) == 6:
            out.append(dict(zip(("rhythm", "pitch", "lift", "articulation", "slur", "position"), f)))
    return out


def split_bars(lines):
    """homr token lines -> (prefix lines, [bar lines], [barline line or None])."""
    prefix, bars, ends, cur = [], [], [], []
    started = False
    for ln in lines:
        r = ln.split()[0]
        if not started and (r.startswith(("clef", "keySignature", "timeSignature")) or r.startswith("volta")):
            prefix.append(ln)
            continue
        started = True
        if r in BARLINES:
            bars.append(cur)
            ends.append(ln)
            cur = []
        else:
            cur.append(ln)
    if cur:
        bars.append(cur)
        ends.append(None)
    return prefix, bars, ends


def bar_events(bar_lines):
    """[(midi or None, quarters)] of a homr bar; None if it has chords/unknown symbols."""
    ev = []
    for ln in bar_lines:
        syms = parse_line(ln)
        if not syms:
            r = ln.split()[0]
            if r.startswith(("clef", "keySignature", "timeSignature", "volta", "dynamic")):
                continue
            return None
        if len(syms) > 1:
            return None
        s = syms[0]
        r = s["rhythm"]
        if r.startswith("rest_") and r.endswith("m"):
            return None
        if r.startswith("clef") or r.startswith("dynamic"):
            continue
        d = kern_dur(r)
        if d is None:
            continue
        if d == -1:
            return None
        if r.startswith("rest"):
            ev.append((None, d))
        else:
            m = re.match(r"([A-G])(\d)$", s["pitch"])
            if not m:
                return None
            midi = 12 * (int(m[2]) + 1) + SEMI[LETTERS.index(m[1])] + LIFT_ALTER.get(s["lift"], 0)
            ev.append((midi, d))
    return ev


def fmt_events(ev, shift=0):
    out = []
    for p, d in ev:
        if p is None and out and out[-1][0] is None:
            out[-1] = (None, out[-1][1] + d)
        else:
            out.append((p, d))
    if all(p is None for p, _ in out):
        return "R"
    return " ".join(("r" if p is None else f"{NAMES[(p + shift) % 12]}{(p + shift) // 12 - 1}") + f"/{d}"
                    for p, d in out)


def parse_truth(s):
    if s == "R":
        return "R"
    ev = []
    for x in s.split():
        m = re.match(r"(r|[A-G]#?-?\d+)/(\d+(?:/\d+)?)$", x)
        if not m:
            return None
        d = Fraction(m[2])
        if m[1] == "r":
            ev.append((None, d))
        else:
            mm = re.match(r"([A-G]#?)(-?\d+)$", m[1])
            ev.append((12 * (int(mm[2]) + 1) + NAMES.index(mm[1]), d))
    return ev


def spell(midi, key):
    """(letter, octave, alter) for a sounding midi pitch in a key (fifths)."""
    ka = key_alter(key)
    pc = midi % 12
    cands = []
    for i, c in enumerate(LETTERS):
        for alt in (0, 1, -1, 2, -2):
            if (SEMI[i] + alt) % 12 == pc:
                octv = (midi - alt - SEMI[i]) // 12 - 1
                pref = (0 if alt == ka[c] else 1, abs(alt), 0 if (alt > 0) == (key >= 0) else 1)
                cands.append((pref, c, octv, alt))
    cands.sort()
    _, c, o, a = cands[0]
    return c, o, a


def dur_tokens(d):
    """quarters -> list of kern rhythm suffixes (one token if representable)."""
    table = {}
    for base in (1, 2, 4, 8, 16, 32, 64):
        q = Fraction(4, base)
        table[q] = str(base)
        table[q * Fraction(3, 2)] = f"{base}."
        table[q * Fraction(7, 4)] = f"{base}.."
    table[Fraction(8)] = "0"
    table[Fraction(12)] = "0."
    for base, kern in ((2, 3), (4, 6), (8, 12), (16, 24), (32, 48)):
        table[Fraction(4, base) * Fraction(2, 3)] = str(kern)
    if d in table:
        return [table[d]]
    out = []
    rest = d
    for q in sorted(table, reverse=True):
        while rest >= q and q > 0 and not table[q].endswith(".") and table[q] not in ("3", "6", "12", "24", "48"):
            out.append(table[q])
            rest -= q
    return out if rest == 0 else None


def measure_rest(quarters):
    lookup = {4: "1", 3: "2.", 2: "2", Fraction(3, 2): "4.", 1: "4", Fraction(3, 4): "8.", Fraction(1, 2): "8"}
    return "rest_" + lookup.get(quarters, "1")


def written_pitch(midi, key, shift, carry):
    """homr pitch/lift of a sounding midi (written = sounding - shift) given the bar's carry."""
    c, o, a = spell(midi - shift, key)
    ka = key_alter(key)
    k = (c, o)
    prev = carry.get(k, ka[c])
    if a != 0:
        lift = ALTER_LIFT[a]
    else:
        lift = "N" if prev != 0 else "_"
    carry[k] = a
    return f"{c}{o}", lift


def correct_bar(bar_lines, truth_ev, key, shift, bar_len):
    """(new lines, aux flags, kind) for a wrong bar; None if not possible."""
    homr_ev = bar_events(bar_lines)
    carry = {}
    if truth_ev == "R":
        if homr_ev is not None and homr_ev and all(p is None for p, _ in homr_ev):
            return None  # homr already reads a rest bar; nothing to correct (should not happen)
        return [f"{measure_rest(bar_len) if bar_len else 'rest_1'} _ _ _ _ upper"], [0], "rest"
    # pitch-only correction: same rhythm skeleton
    if homr_ev is not None and len(homr_ev) == len(truth_ev) and all(
            (a[0] is None) == (b[0] is None) and a[1] == b[1] for a, b in zip(homr_ev, truth_ev)):
        out, aux, i = [], [], 0
        for ln in bar_lines:
            syms = parse_line(ln)
            if not syms or syms[0]["rhythm"].startswith(("clef", "dynamic")) or kern_dur(syms[0]["rhythm"]) is None:
                out.append(ln)
                aux.append(1)
                continue
            s = syms[0]
            p, _ = truth_ev[i]
            i += 1
            if p is not None:
                s["pitch"], s["lift"] = written_pitch(p, key, shift, carry)
            out.append(" ".join(s[k] for k in ("rhythm", "pitch", "lift", "articulation", "slur", "position")))
            aux.append(1)
        return out, aux, "pitch"
    out, aux = [], []
    for p, d in truth_ev:
        toks = dur_tokens(d)
        if toks is None:
            return None
        if p is None:
            for t in toks:
                out.append(f"rest_{t} _ _ _ _ upper")
                aux.append(0)
        else:
            if len(toks) != 1:
                return None  # a note of unprintable length (tied in print): leave the staff out
            pitch, lift = written_pitch(p, key, shift, carry)
            out.append(f"note_{toks[0]} {pitch} {lift} _ _ upper")
            aux.append(0)
    return out, aux, "full"


def page_staff_rows(path_glob):
    rows = {}
    for f in sorted(glob.glob(path_glob)):
        for ln in open(f):
            d = json.loads(ln)
            rows[d["id"]] = d
    return rows


def build_real(ex, out, labels_glob, pages_glob, excl, stats, rng, val_frac):
    pages = page_staff_rows(pages_glob)
    labels = defaultdict(dict)
    for f in sorted(glob.glob(labels_glob)):
        for ln in open(f):
            d = json.loads(ln)
            labels[d["id"]][d["j"]] = d
    index = defaultdict(list)
    val = []
    ids = sorted(labels)
    val_pages = set(rng.sample(ids, max(1, int(len(ids) * val_frac))))
    for pid in ids:
        mvt = int(pid.split("-")[0])
        if mvt in excl:
            stats["real_page_excluded"] += 1
            continue
        src = pid.split("-")[1]
        sj = os.path.join(ex, "real-" + pid, "staffs.json")
        if not os.path.exists(sj):
            stats["real_page_not_extracted"] += 1
            continue
        res = json.load(open(sj))
        if "error" in res:
            stats["real_page_homr_error"] += 1
            continue
        ystaff = pages.get(pid, {}).get("staves", [])
        for st in res["staffs"]:
            stats["real_staff"] += 1
            y = (st["box"][1] + st["box"][3]) / 2
            h = st["box"][3] - st["box"][1]
            js = [j for j, s in enumerate(ystaff) if abs(s[2] - y) < max(20, h * 0.6)]
            if len(js) != 1 or js[0] not in labels[pid]:
                stats["real_staff_unmatched"] += 1
                continue
            lab = labels[pid][js[0]]
            prefix, bars, ends = split_bars(st["tokens"])
            # a staff ends with a barline: drop an empty trailing group
            if bars and not bars[-1] and ends[-1] is None:
                bars, ends = bars[:-1], ends[:-1]
            lbars = lab["bars"]
            if len(bars) != len(lbars):
                stats["real_staff_barcount"] += 1
                continue
            if any(b.get("truth") is None for b in lbars):
                stats["real_staff_truth_unknown"] += 1
                continue
            truths = [parse_truth(b["truth"]) for b in lbars]
            if any(t is None for t in truths):
                stats["real_staff_truth_unparsed"] += 1
                continue
            evs = [bar_events(b) for b in bars]
            best = None
            for shift in (0, -12, 12):
                n = sum(1 for e, b in zip(evs, lbars) if e is not None and fmt_events(e, shift) == b["truth"])
                if best is None or n > best[0]:
                    best = (n, shift)
            right, shift = best
            if right < 0.5 * len(bars):
                stats["real_staff_misaligned"] += 1
                continue
            key = lab.get("key", 0)
            # bar length from the right bars
            lens = Counter(sum(d for _, d in e) for e, b in zip(evs, lbars)
                           if e is not None and fmt_events(e, shift) == b["truth"] and b["truth"] != "R")
            bar_len = lens.most_common(1)[0][0] if lens else None
            lines, aux = list(prefix), [1] * len(prefix)
            ok = True
            kinds = Counter()
            for e, b, bl, t, end in zip(evs, lbars, bars, truths, ends):
                if e is not None and fmt_events(e, shift) == b["truth"]:
                    lines += bl
                    aux += [1] * len(bl)
                    kinds["right"] += 1
                else:
                    c = correct_bar(bl, t, key, -shift, bar_len)
                    if c is None:
                        ok = False
                        break
                    lines += c[0]
                    aux += c[1]
                    kinds[c[2]] += 1
                if end is not None:
                    lines.append(end)
                    aux.append(1)
            if not ok:
                stats["real_staff_uncorrectable"] += 1
                continue
            name = f"real-{pid}-{st['index']}"
            write_sample(out, name, os.path.join(ex, "real-" + pid, f"staff-{st['index']}.png"), lines, aux,
                         val if pid in val_pages else index[src])
            stats["real_staff_used"] += 1
            stats[f"real_staff_used_{src}"] += 1
            for k, v in kinds.items():
                stats[f"real_bars_{k}"] += v
    return index, val


E11C_CLEF = {"treble": ("clef_G2", 30, 0), "bass": ("clef_F4", 18, 0), "soprano": ("clef_C1", 28, 0),
             "alto": ("clef_C3", 24, 0), "tenor": ("clef_C4", 22, 0), "treble_8": ("clef_G2", 23, 7)}


def e11c_to_homr(tokens, homr_prefix, homr_ends):
    """e11c printed tokens of one staff -> (homr lines, aux) or None (chords, voices, unknown)."""
    clef = key = None
    lines, aux = [], []
    carry = {}
    bar_i = 0
    pending_tie = False
    metre = None
    bar_start = len(lines)
    i = 0
    toks = [t for t in tokens if t not in ("<bos>", "<eos>")]
    if any(t in ("v1", "v2", "+") for t in toks):
        return None
    has_key_token = any(x.startswith("keySignature") for x in homr_prefix)

    def note_line(rhythm, pitch, lift, slur):
        return f"{rhythm} {pitch} {lift} _ {slur} upper"

    while i < len(toks):
        t = toks[i]
        if t.startswith("ctx:"):
            metre = t[4:]
        elif t.startswith("clef:"):
            clef = E11C_CLEF[t[5:]]
            lines.append(f"{clef[0]} _ _ _ _ upper")
            aux.append(0)
        elif t.startswith("key:"):
            key = int(t[4:])
            if key != 0 or has_key_token:
                lines.append(f"keySignature_{key} . . . . .")
                aux.append(0)
        elif t.startswith("time:"):
            lines.append(f"timeSignature/{t.split('/')[1]} . . . . .")
            aux.append(0)
        elif t == "|":
            end = homr_ends[bar_i] if bar_i < len(homr_ends) and homr_ends[bar_i] else "barline . . . . ."
            # a single whole rest filling a bar of another metre is a measure rest in homr's data
            body = lines[bar_start:]
            if len(body) == 1 and body[0].startswith("rest_1 ") and metre and metre != "4/4" and metre != "2/2":
                a, b = metre.split("/")
                lines[bar_start] = measure_rest(Fraction(int(a) * 4, int(b))) + " _ _ _ _ upper"
            lines.append(end)
            aux.append(0)
            bar_i += 1
            carry = {}
            bar_start = len(lines)
        elif t == "r" or t.startswith("acc:") or re.match(r"p-?\d+$", t):
            acc = None
            if t.startswith("acc:"):
                acc = {"acc:#": 1, "acc:b": -1, "acc:n": 0, "acc:##": 2, "acc:bb": -2}[t]
                i += 1
                t = toks[i]
            rest = t == "r"
            pos = None if rest else int(t[1:])
            i += 1
            d = toks[i]
            if not d.startswith("d"):
                return None
            val = int(d[1:])
            dots = ""
            trip = False
            tie = fermata = False
            while i + 1 < len(toks) and toks[i + 1] in (".", "..", "t3", "~", "^"):
                i += 1
                x = toks[i]
                if x in (".", ".."):
                    dots = x
                elif x == "t3":
                    trip = True
                elif x == "~":
                    tie = True
                else:
                    fermata = True
            del fermata
            kern = val
            if trip:
                kern = {1: 0, 2: 3, 4: 6, 8: 12, 16: 24, 32: 48}.get(val)
                if not kern:
                    return None
            if val == 0 and not trip:
                kern = 0
            rhythm = f"{'rest' if rest else 'note'}_{kern}{dots}"
            if rest:
                lines.append(f"{rhythm} _ _ _ _ upper")
                aux.append(0)
            else:
                if clef is None or key is None:
                    return None
                dia = clef[1] + pos + clef[2]
                letter, octv = LETTERS[dia % 7], dia // 7
                ka = key_alter(key)
                k = (letter, octv)
                if acc is not None:
                    alter = acc
                    carry[k] = acc
                    lift = "N" if acc == 0 else ALTER_LIFT[acc]
                else:
                    alter = carry.get(k, ka[letter])
                    lift = ALTER_LIFT.get(alter, "_")
                slur = "_"
                if pending_tie and tie:
                    slur = "slurStart_slurStop"
                elif pending_tie:
                    slur = "slurStop"
                elif tie:
                    slur = "slurStart"
                pending_tie = tie
                lines.append(note_line(rhythm, f"{letter}{octv}", lift, slur))
                aux.append(0)
        else:
            return None
        i += 1
    return lines, aux


def build_synth(ex, out, synth_glob, excl_src, stats):
    index = []
    for f in sorted(glob.glob(synth_glob)):
        pre = "o19-" if "old19" in f else "syn-"
        for ln in open(f):
            d = json.loads(ln)
            name = f"{pre}p{d['page']:05d}"
            sj = os.path.join(ex, name, "staffs.json")
            if not os.path.exists(sj):
                continue
            res = json.load(open(sj))
            if "error" in res:
                stats["syn_page_homr_error"] += 1
                continue
            # match homr's staffs to the label's by content (homr may merge, split or miss a staff)
            convs = []
            for lab in d["staves"]:
                if re.match(r"bwv(\d+)", lab.get("src", "")) and int(re.match(r"bwv(\d+)", lab["src"])[1]) in excl_src:
                    convs.append("excluded")
                    continue
                convs.append(lab)
            cand = []
            for st in res["staffs"]:
                stats["syn_staff"] += 1
                prefix, bars, ends = split_bars(st["tokens"])
                hs = [" ".join(t.split()[:3]) for t in st["tokens"]]
                for li, lab in enumerate(convs):
                    if lab == "excluded":
                        continue
                    conv = e11c_to_homr(lab["tokens"], prefix, ends)
                    if conv is None:
                        continue
                    ls = [" ".join(t.split()[:3]) for t in conv[0]]
                    r = difflib.SequenceMatcher(None, hs, ls, autojunk=False).ratio()
                    cand.append((r, st["index"], li, conv))
            cand.sort(key=lambda x: -x[0])
            used_h, used_l = set(), set()
            for r, hi, li, conv in cand:
                if hi in used_h or li in used_l:
                    continue
                used_h.add(hi)
                used_l.add(li)
                if r < 0.6:
                    stats["syn_staff_low_match"] += 1
                    continue
                img = os.path.join(ex, name, f"staff-{hi}.png")
                if not os.path.exists(img):
                    continue
                write_sample(out, f"{name}-{hi}", img, conv[0], conv[1], index)
                stats["syn_staff_used"] += 1
                stats["syn_staff_match_ge_0.9"] += r >= 0.9
            stats["syn_label_staff_excluded_src"] += sum(1 for c in convs if c == "excluded")
    return index


def write_sample(out, name, img, lines, aux, index):
    tk = os.path.join(out, "tok", name + ".tokens")
    ax = os.path.join(out, "tok", name + ".aux")
    with open(tk, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(ax, "w") as f:
        f.write("".join(str(a) for a in aux) + "\n")
    index.append(f"{os.path.realpath(img)},{tk},{ax}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ex")
    ap.add_argument("out")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pages-jsonl", required=True)
    ap.add_argument("--synth-labels", nargs="+", default=[])
    ap.add_argument("--exclude-mvts", default="1,5,12,23,14,21,28,46")
    ap.add_argument("--val-frac", type=float, default=0.05)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tok"), exist_ok=True)
    excl = {int(x) for x in a.exclude_mvts.split(",") if x}
    stats = Counter()
    rng = random.Random(1202)
    real, val = build_real(a.ex, a.out, a.labels, a.pages_jsonl, excl, stats, rng, a.val_frac)
    for src, lst in real.items():
        open(os.path.join(a.out, f"index-real-{src}.txt"), "w").write("\n".join(sorted(lst)) + "\n")
    open(os.path.join(a.out, "index-val.txt"), "w").write("\n".join(sorted(val)) + "\n")
    syn = []
    for g in a.synth_labels:
        syn += build_synth(a.ex, a.out, g, excl, stats)
    open(os.path.join(a.out, "index-syn.txt"), "w").write("\n".join(sorted(syn)) + "\n")
    json.dump(dict(sorted(stats.items())), open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()

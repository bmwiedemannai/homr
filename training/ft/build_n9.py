"""N9 labels: homr staffs of many real BWV 248 prints, registered to the checked data.

Inputs per print KEY:
  EX/KEY/<page>/staffs.json   extract.py output (staff canvases + homr tokens)
  REG/KEY/bars.jsonl          partitur print_register.py (+ optional verdict files of the
                              Opus A/B check, differ_brief.py score -> verdicts.jsonl)

A registered unit (one staff line of the farm reading) is matched to an extracted staff by
the median height of its notes and the x range; the staff's homr bars must be as many as the
unit's, and at least half of the unit's 'match' bars must reproduce the truth from the
extracted tokens (otherwise the two homr runs differ and the staff is left out).

Labels per bar (aux as in build_jobs: 1 full loss, 0 no articulation/slur loss, 2 no loss):
  match              homr's own tokens, aux 1, where the extracted tokens reproduce the truth
                     (tied heads joined, as the registration compares); where the extraction
                     read the bar differently: no loss if only a tie differs or with
                     --differs-no-loss, else as omr_error (--trust-match: round-A behaviour)
  variant (Opus)     homr's tokens, aux 2: three checkers saying "the print shows homr's
                     reading" were wrong where neither candidate was right (pilot, Nr. 1 B 51),
                     and homr's own output teaches homr nothing
  omr_error (length rule or Opus)
                     corrected from the truth (build_set.correct_bar: pitch-only when the
                     rhythm skeleton agrees, else rewritten with aux 0); bars it cannot write
                     (chords, two voices, unprintable lengths) get aux 2
  anything else      homr's tokens, aux 2 (decoder input only)
Movements in --exclude-mvts (held-out 1/5/12/23, bench 14/21/28/46) are never used.
A staff needs >= --min-bars bars with loss.

Output: OUT/tok/NAME.tokens, NAME.aux, index-n9-KEY.txt ("image,tokens,aux"), stats.json.

usage: build_n9.py EX REG OUT --prints k1,k2 [--verdicts FILE ...] [--exclude-mvts ...]
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction

from training.ft.build_set import bar_events, correct_bar, kern_dur, parse_line, split_bars

PARTITUR = "/home/tester/git/music/partitur-n9/BWV248/gemeinfrei"
sys.path.insert(0, os.path.join(PARTITUR, "scripts"))
import print_register as PR  # noqa: E402

MOVEMENTS = json.load(open(os.environ.get("N9_MOVEMENTS") or os.path.join(PARTITUR, "movements.json")))


def seq_events(truth_bar, bar_len):
    """Sorted (onset, midi, dur) -> [(midi|None, dur)] with rests filling the gaps; None
    for chords / overlapping notes (one voice only)."""
    out, t = [], Fraction(0)
    for o, m, d in sorted(truth_bar):
        if o < t:
            return None
        if o > t:
            out.append((None, o - t))
        out.append((m, d))
        t = o + d
    if bar_len is not None and t < bar_len:
        out.append((None, bar_len - t))
    if not out:
        return "R"
    return out


def written_key(mvt, t, prefix):
    """Key (fifths) of the written staff: the movement's key moved by the transposition
    (written = sounding - t); homr's own key token where the movement has no single key."""
    k = MOVEMENTS.get(str(mvt), {}).get("key")
    if isinstance(k, int):
        d = (-t * 7) % 12
        d = d - 12 if d > 6 else d
        w = k + d
        if w > 7:
            w -= 12
        if w < -7:
            w += 12
        return w
    for ln in prefix:
        if ln.startswith("keySignature_"):
            try:
                return int(ln.split()[0].split("_")[1])
            except ValueError:
                pass
    return 0


def events_key(ev):
    """bar_events list -> comparable sounding tuple (onset, midi, dur) of the notes."""
    out, t = [], Fraction(0)
    for p, d in ev:
        if p is not None:
            out.append((t, p, d))
        t += d
    return tuple(out)


def slur_flags(bars):
    """Per bar, one flag per event of bar_events: the note starts a slur or stands inside one
    (homr writes a tie as a slur; a slur open at a barline carries into the next bar)."""
    out, open_ = [], False
    for bl in bars:
        fl = []
        for ln in bl:
            syms = parse_line(ln)
            if len(syms) != 1:
                continue
            r = syms[0]["rhythm"]
            if r.startswith(("clef", "dynamic")) or kern_dur(r) in (None, -1):
                continue
            sl = syms[0]["slur"]
            if "slurStop" in sl:
                open_ = False
            if "slurStart" in sl:
                open_ = True
            fl.append(open_ and not r.startswith("rest"))
        out.append(fl)
    return out


def reproduces(e, flags, t, tt):
    """Does the extracted bar hold the truth's notes? Compared as the registration compares:
    heads of one pitch joined by a tie (to homr a slur) count as one note."""
    if e is None:
        return False
    got = tuple((o, m + t, d) for o, m, d in events_key(e))
    if got == tt:
        return True
    notes = [f for (p, _d), f in zip(e, flags) if p is not None] if len(flags) == len(e) else None
    if notes is None or len(notes) != len(got):
        return False
    return PR.merge_ties([(o, m, d, f) for (o, m, d), f in zip(got, notes)]) == tt


def build_synth(a):
    """LilyPond staffs of music21-corpus music: the source bars are the truth (one staff
    per page). homr's bar where it equals the source (octave fitted per staff), else
    corrected from the source; uncorrectable bars no loss."""
    import glob
    stats = Counter()
    index = []
    for lf in sorted(glob.glob(os.path.join(a.synth, "labels-*.jsonl"))):
        for lab in map(json.loads, open(lf)):
            stem = lab["page"][:-4]
            sj = os.path.join(a.ex, "synth", stem, "staffs.json")
            if not os.path.exists(sj):
                stats["synth_not_extracted"] += 1
                continue
            res = json.load(open(sj))
            if "error" in res or len(res.get("staffs", [])) != 1:
                stats["synth_staffs_not_one"] += 1
                continue
            st = res["staffs"][0]
            prefix, bars, ends = split_bars(st["tokens"])
            if bars and not bars[-1] and ends[-1] is None:
                bars, ends = bars[:-1], ends[:-1]
            src = [tuple(sorted((Fraction(o), m, Fraction(d)) for o, m, d in b)) for b in lab["bars"]]
            if len(bars) != len(src):
                stats["synth_barcount"] += 1
                continue
            evs = [bar_events(bl) for bl in bars]
            best = None
            for sh in (0, -12, 12):
                n = sum(1 for e, t in zip(evs, src) if e is not None
                        and tuple((o, m + sh, d) for o, m, d in events_key(e)) == t)
                if best is None or n > best[0]:
                    best = (n, sh)
            sh = best[1]
            num, den = (int(x) for x in lab["time"].split("/"))
            full = Fraction(4 * num, den)
            lines, aux = list(prefix), [1] * len(prefix)
            nloss = 0
            for i, (e, t, bl, end) in enumerate(zip(evs, src, bars, ends)):
                blen = Fraction(lab["partial"]) if i == 0 and lab.get("partial") else full
                if e is not None and tuple((o, m + sh, d) for o, m, d in events_key(e)) == t:
                    lines += bl
                    aux += [1] * len(bl)
                    nloss += 1
                    stats["synth_bars_match"] += 1
                else:
                    tev = seq_events(t, blen)
                    c = correct_bar(bl, tev, lab["key"], sh, blen) if tev is not None else None
                    if c is None:
                        lines += bl
                        aux += [2] * len(bl)
                        stats["synth_bars_uncorrectable"] += 1
                    else:
                        lines += c[0]
                        aux += c[1]
                        nloss += 1
                        stats["synth_bars_corrected_" + c[2]] += 1
                if end is not None:
                    lines.append(end)
                    aux.append(1)
            if nloss < a.min_bars:
                stats["synth_too_few_bars"] += 1
                continue
            name = f"n9-synth-{stem}"
            tk = os.path.join(a.out, "tok", name + ".tokens")
            ax = os.path.join(a.out, "tok", name + ".aux")
            open(tk, "w").write("\n".join(lines) + "\n")
            open(ax, "w").write("".join(str(x) for x in aux) + "\n")
            img = os.path.realpath(os.path.join(a.ex, "synth", stem, "staff-0.png"))
            index.append(f"{img},{os.path.realpath(tk)},{os.path.realpath(ax)}")
            stats["synth_staff_used"] += 1
    open(os.path.join(a.out, "index-n9-synth.txt"), "w").write("\n".join(sorted(index)) + "\n")
    json.dump(dict(sorted(stats.items())), open(os.path.join(a.out, "stats-synth.json"), "w"), indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ex")
    ap.add_argument("reg")
    ap.add_argument("out")
    ap.add_argument("--prints", required=True)
    ap.add_argument("--verdicts", nargs="*", default=[])
    ap.add_argument("--exclude-mvts", default="1,5,12,23,14,21,28,46")
    ap.add_argument("--min-bars", type=int, default=2)
    ap.add_argument("--text-prints", default="nba,nba2", help="prints whose text IS the truth (the "
                    "NBA): a 'differ' bar there is homr's error, corrected when homr has no more "
                    "simultaneous notes than the truth (else a voice the registration did not map)")
    ap.add_argument("--trust-match", action="store_true", help="round-A behaviour: a 'match' bar keeps the "
                    "extracted tokens with full loss even where they do not reproduce the truth")
    ap.add_argument("--differs-no-loss", action="store_true", help="a 'match' bar the extraction read differently gets "
                    "no loss instead of a correction (prints whose truth is another print's text)")
    ap.add_argument("--dump-differs", default="", help="append the bars the per-bar check turns into errors (jsonl)")
    ap.add_argument("--synth", default="", help="synth_m21 output dir (labels-*.jsonl); staffs read "
                    "by extract.py into EX/synth/<page>")
    a = ap.parse_args()
    excl = {int(x) for x in a.exclude_mvts.split(",") if x}
    text_prints = set(a.text_prints.split(","))
    os.makedirs(os.path.join(a.out, "tok"), exist_ok=True)
    if a.synth:
        build_synth(a)
    truth = PR.load_truth()
    verdict = {}
    for f in a.verdicts:
        for r in map(json.loads, open(f)):
            if r["status"] in ("omr_error", "variant"):
                verdict[(r["print"], r["page"], r["unit"], r["read_bar"])] = r["status"]
    os.makedirs(os.path.join(a.out, "tok"), exist_ok=True)
    stats = Counter()
    for key in [k for k in a.prints.split(",") if k]:
        units = defaultdict(list)
        for r in map(json.loads, open(os.path.join(a.reg, key, "bars.jsonl"))):
            if r["unit_status"] == "placed":
                units[(r["page"], r["unit"])].append(r)
        by_page = defaultdict(list)
        for (page, uid), rows in units.items():
            by_page[page].append(sorted(rows, key=lambda r: r["read_bar"]))
        index = []
        for page, ulist in sorted(by_page.items()):
            sj = os.path.join(a.ex, key, page[:-4], "staffs.json")
            if not os.path.exists(sj):
                stats["page_not_extracted"] += 1
                continue
            res = json.load(open(sj))
            if "error" in res:
                stats["page_error"] += 1
                continue
            for rows in ulist:
                stats["unit"] += 1
                mvt = next((r["mvt"] for r in rows if "mvt" in r), None)
                if mvt is None or mvt in excl:
                    stats["unit_excluded_mvt" if mvt in excl else "unit_no_mvt"] += 1
                    continue
                boxes = [r["box"] for r in rows if r.get("box")]
                if not boxes:
                    stats["unit_no_positions"] += 1
                    continue
                ys = sorted((b[1] + b[3]) / 2 for b in boxes)
                ym = ys[len(ys) // 2]
                xa, xb = min(b[0] for b in boxes), max(b[2] for b in boxes)
                cands = [st for st in res["staffs"]
                         if st["box"][1] - 0.3 * (st["box"][3] - st["box"][1]) <= ym
                         <= st["box"][3] + 0.3 * (st["box"][3] - st["box"][1])
                         and st["box"][0] - 50 <= xa and xb <= st["box"][2] + 50]
                if len(cands) != 1:
                    stats["unit_staff_unmatched"] += 1
                    continue
                st = cands[0]
                prefix, bars, ends = split_bars(st["tokens"])
                if bars and not bars[-1] and ends[-1] is None:
                    bars, ends = bars[:-1], ends[:-1]
                # the unit covers one system of this staff: its bars are the staff's bars
                if len(bars) != len(rows):
                    stats["unit_barcount"] += 1
                    continue
                t = next(r["transpose"] for r in rows if "transpose" in r)
                part = next(r["part"] for r in rows if "part" in r)
                tb = truth[(mvt, part)]
                fills = PR.FILL.get((mvt, part))
                evs = [bar_events(bl) for bl in bars]
                # alignment check on the match bars (homr + t = truth)
                mt = [(e, r) for e, r in zip(evs, rows) if r["status"] == "match"]
                good = sum(1 for e, r in mt if e is not None and
                           tuple((o, m + t, d) for o, m, d in events_key(e)) == tuple(sorted(tb[r["truth_bar"]])))
                if mt and good < 0.5 * len(mt):
                    stats["unit_runs_differ"] += 1
                    continue
                wkey = written_key(mvt, t, prefix)
                lines, aux = list(prefix), [1] * len(prefix)
                nloss, kinds = 0, Counter()
                for e, r, bl, end, fl in zip(evs, rows, bars, ends, slur_flags(bars)):
                    st_ = r["status"]
                    if st_ == "differ":    # an Opus verdict only decides a bar still in doubt
                        st_ = verdict.get((key, r["page"], r["unit"], r["read_bar"]), st_)
                    # versionen.md "Bewusste Abweichungen": our text deliberately departs from
                    # the NBA print at Nr. 10 T. 22 Bc (bar index 20-22 covers a pickup offset)
                    nba_fix = mvt == 10 and part == "Bc" and 20 <= r.get("truth_bar", -1) <= 22
                    if st_ == "differ" and key in text_prints and e is not None and "truth_bar" in r \
                            and not nba_fix:
                        poly = lambda ev: max(Counter(o for o, _m, _d in ev).values(), default=0)
                        if poly(events_key(e)) <= poly(tb[r["truth_bar"]]):
                            st_ = "omr_error"
                    if st_ == "match" and "truth_bar" in r and not a.trust_match and e is not None \
                            and not reproduces(e, fl, t, tuple(sorted(tb[r["truth_bar"]]))):
                        # the registered reading had this bar right, the extracted one has not
                        # (two homr runs): its tokens are not the truth, so treat it as an error
                        got_ = tuple((o, m + t, d) for o, m, d in events_key(e))
                        if PR.merge_all(got_) == PR.merge_all(tb[r["truth_bar"]]):
                            st_ = "tie_only"       # same notes but for a tie the extraction did not read: no loss
                            kinds["match_reread_tie"] += 1
                        elif a.differs_no_loss:
                            st_ = "differ"         # the truth is another print's text: do not write it into this one
                            kinds["match_reread_noloss"] += 1
                        else:
                            st_ = "omr_error"
                        kinds["match_reread_differs"] += 1
                        if a.dump_differs:
                            with open(a.dump_differs, "a") as df:
                                df.write(json.dumps({"print": key, "page": page, "staff": st["index"], "mvt": mvt, "part": part,
                                                     "truth_bar": r["truth_bar"], "read": [[str(o), m + t, str(d)] for o, m, d in events_key(e)],
                                                     "truth": [[str(o), m, str(d)] for o, m, d in sorted(tb[r["truth_bar"]])],
                                                     "tokens": bl}) + "\n")
                    if st_ == "match":
                        lines += bl
                        aux += [1] * len(bl)
                        nloss += 1
                        kinds[st_] += 1
                    elif st_ == "omr_error" and "truth_bar" in r:
                        ti = r["truth_bar"]
                        bl_len = fills[ti] if fills else None
                        tev = seq_events(tb[ti], bl_len)
                        c = correct_bar(bl, tev, wkey, t, bl_len) if tev is not None else None
                        if c is None:
                            lines += bl
                            aux += [2] * len(bl)
                            kinds["uncorrectable"] += 1
                        else:
                            lines += c[0]
                            aux += c[1]
                            nloss += 1
                            kinds["corrected_" + c[2]] += 1
                    else:
                        lines += bl
                        aux += [2] * len(bl)
                        kinds["no_loss"] += 1
                    if end is not None:
                        lines.append(end)
                        aux.append(1)
                if nloss < a.min_bars:
                    stats["unit_too_few_bars"] += 1
                    continue
                name = f"n9-{key}-{page[:-4]}-{st['index']}"
                tk = os.path.join(a.out, "tok", name + ".tokens")
                ax = os.path.join(a.out, "tok", name + ".aux")
                open(tk, "w").write("\n".join(lines) + "\n")
                open(ax, "w").write("".join(str(x) for x in aux) + "\n")
                img = os.path.realpath(os.path.join(a.ex, key, page[:-4], f"staff-{st['index']}.png"))
                index.append(f"{img},{os.path.realpath(tk)},{os.path.realpath(ax)}")
                stats["staff_used"] += 1
                stats[f"staff_used_{key}"] += 1
                for k, v in kinds.items():
                    stats[f"bars_{k}"] += v
        open(os.path.join(a.out, f"index-n9-{key}.txt"), "w").write("\n".join(sorted(index)) + "\n")
    json.dump(dict(sorted(stats.items())), open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()

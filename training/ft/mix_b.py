"""Round B: one training index of a fixed size with a share of photo variants.

Groups of staffs (index files of build_n9, lines "image,tokens,aux"):
  --bwv DIR            BWV 248 prints (index-n9-<print>.txt), spread evenly over print families
  --real NAME=FILE     real staffs of other works (may repeat; "NAME=FILE:plain" = no photo variants,
                       e.g. when the page images are not at hand)
  --synth FILE         LilyPond staffs (index-n9-synth.txt)
Rules: synthetic staffs are --synth-frac of the set; the BWV staffs never outnumber the other
real staffs (what is missing is filled with synthetic staffs, and reported); --photo-frac of
the set are photo variants (training/ft/photo_filter.py on the WHOLE page the staff comes from;
a staff is in the set either plain or as a photo, never both). Photo staffs are chosen page by
page, so that one filtered page gives several staffs.

  mix_b.py plan OUT ...           -> OUT/plan.json, OUT/val.txt, OUT/photo-pages.txt ("NAME PATH" for
                                     photo_filter.py --list), OUT/train-nophoto.txt (the same staffs, all plain)
  mix_b.py finish OUT PHOTO_PAGES PHOTO_EX
                                  -> OUT/train.txt, OUT/mix.json: the photo staff of extract.py on the filtered
                                     page that lies where the page's geometry puts the original staff; a staff
                                     homr does not find again (or cuts differently) stays plain.
Deterministic for a seed.
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FAMILY = {"nba": "nba", "nba2": "nba", "bga": "bga", "bga2": "bga"}


def family(key):
    return "bhparts" if key.startswith("bhp-") else FAMILY.get(key, key)


def read_index(path):
    return sorted(x.strip() for x in open(path) if x.strip())


def page_of(line):
    """(key, page stem, staff index) of an index line .../ex/KEY/PAGE/staff-K.png,..."""
    img = line.split(",")[0]
    d = os.path.dirname(img)
    return os.path.basename(os.path.dirname(d)), os.path.basename(d), int(os.path.basename(img)[6:-4])


def pick_photo(lines, quota, rng):
    """Whole pages (in a shuffled order) until `quota` staffs: (photo lines, plain candidates)."""
    by = defaultdict(list)
    for ln in lines:
        by[page_of(ln)[:2]].append(ln)
    pages = sorted(by)
    rng.shuffle(pages)
    photo = []
    used = set()
    for pg in pages:
        if len(photo) >= quota:
            break
        photo += by[pg]            # the whole page: its last staffs may go a little over the quota
        used.add(pg)
    rest = [ln for ln in lines if page_of(ln)[:2] not in used]
    return photo, rest


def plan(a):
    rng = random.Random(a.seed)
    pools = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.bwv, "index-n9-*.txt"))):
        key = os.path.basename(f)[len("index-n9-"):-4]
        pools[family(key)] += read_index(f)
    fams = sorted(pools)
    for f in fams:
        pools[f].sort()
        rng.shuffle(pools[f])
    val = []
    for i, f in enumerate(fams):
        n = a.val // len(fams) + (1 if i < a.val % len(fams) else 0)
        val += pools[f][:n]
        pools[f] = pools[f][n:]
    real = {}
    plain_only = set()
    for spec in a.real:
        name, path = spec.split("=", 1)
        if path.endswith(":plain"):
            path = path[:-6]
            plain_only.add(name)
        real.setdefault(name, [])
        real[name] += read_index(path)
    for name in real:
        real[name] = sorted(set(real[name]))
        rng.shuffle(real[name])
    syn = read_index(a.synth)
    rng.shuffle(syn)
    nsyn = int(round(a.size * a.synth_frac))
    nreal = a.size - nsyn
    # the other real staffs: half the real share, or all of them if they are fewer
    nother = min(sum(len(v) for v in real.values()), nreal - nreal // 2)
    nbwv = min(nreal - nother, nother)
    nsyn = a.size - nother - nbwv
    if nsyn > len(syn):
        raise SystemExit(f"only {len(syn)} synthetic staffs for {nsyn}")
    # other real groups: proportional to their size when they are more than needed
    tot = sum(len(v) for v in real.values())
    take_real = {}
    left = nother
    for i, name in enumerate(sorted(real)):
        n = len(real[name]) if tot <= nother else int(round(nother * len(real[name]) / tot))
        n = min(n, left) if i < len(real) - 1 else min(len(real[name]), left)
        take_real[name] = n
        left -= n
    # BWV: water-filling, even per family
    take = {f: 0 for f in fams}
    left = nbwv
    open_ = [f for f in fams if pools[f]]
    while left > 0 and open_:
        share = max(1, left // len(open_))
        for f in list(open_):
            t = min(share, len(pools[f]) - take[f], left)
            take[f] += t
            left -= t
            if take[f] >= len(pools[f]):
                open_.remove(f)
            if left <= 0:
                break
    # photo quota per group, in proportion to the group's size among the groups that can have photos
    can = {("bwv", f): take[f] for f in fams}
    can.update({("real", n): take_real[n] for n in real if n not in plain_only})
    can[("synth", "synth")] = nsyn
    nphoto = int(round(a.size * a.photo_frac))
    tot_can = sum(can.values())
    quota = {k: int(round(nphoto * v / tot_can)) for k, v in can.items()}
    groups = {}
    for f in fams:
        ph, rest = pick_photo(pools[f], quota[("bwv", f)], rng)
        groups[f"bwv:{f}"] = {"photo": ph, "plain": rest[:max(0, take[f] - len(ph))]}
    for n in sorted(real):
        if n in plain_only:
            groups[f"real:{n}"] = {"photo": [], "plain": real[n][:take_real[n]]}
        else:
            ph, rest = pick_photo(real[n][:take_real[n]] if take_real[n] < len(real[n]) else real[n], quota[("real", n)], rng)
            groups[f"real:{n}"] = {"photo": ph, "plain": rest[:max(0, take_real[n] - len(ph))]}
    q = quota[("synth", "synth")]
    groups["synth"] = {"photo": syn[:q], "plain": syn[q:nsyn]}
    os.makedirs(a.out, exist_ok=True)
    pages = {}
    for g in groups.values():
        for ln in g["photo"]:
            key, page, _k = page_of(ln)
            sj = json.load(open(os.path.join(os.path.dirname(ln.split(",")[0]), "staffs.json")))
            pg = sj["page"]
            for m in a.page_map:       # pages read on another machine: OLD=NEW path prefix
                old, new = m.split("=", 1)
                if pg.startswith(old):
                    pg = new + pg[len(old):]
            if not os.path.exists(pg):
                raise SystemExit(f"page image not found: {pg}")
            pages[f"{key}__{page}"] = pg
    with open(os.path.join(a.out, "photo-pages.txt"), "w") as f:
        f.write("".join(f"{n} {p}\n" for n, p in sorted(pages.items())))
    open(os.path.join(a.out, "val.txt"), "w").write("\n".join(val) + "\n")
    allp = [ln for g in groups.values() for ln in g["photo"] + g["plain"]]
    if len(set(allp)) != len(allp) or set(allp) & set(val):
        raise SystemExit("a staff is in the set twice")
    open(os.path.join(a.out, "train-nophoto.txt"), "w").write("\n".join(allp) + "\n")
    json.dump({"seed": a.seed, "size": a.size, "groups": groups}, open(os.path.join(a.out, "plan.json"), "w"), indent=0)
    print(json.dumps({"size": len(allp), "val": len(val), "photo_pages": len(pages),
                      "groups": {k: {"photo": len(v["photo"]), "plain": len(v["plain"])} for k, v in groups.items()}}, indent=1))


def finish(a):
    import numpy as np
    from photo_filter import Geometry
    pl = json.load(open(os.path.join(a.out, "plan.json")))
    stats = Counter()
    per = {}
    train = []
    for gname, g in pl["groups"].items():
        c = Counter()
        train += g["plain"]
        for ln in g["photo"]:
            img, tok, aux = ln.split(",")
            key, page, k = page_of(ln)
            name = f"{key}__{page}"
            geo_f = os.path.join(a.photo_pages, name + ".geom.json")
            sj_f = os.path.join(a.photo_ex, name, "staffs.json")
            why = None
            if not os.path.exists(geo_f) or not os.path.exists(sj_f):
                why = "page_missing"
            else:
                res = json.load(open(sj_f))
                orig = json.load(open(os.path.join(os.path.dirname(img), "staffs.json")))
                st = next((s for s in orig["staffs"] if s["index"] == k), None)
                if "error" in res:
                    why = "page_error"
                elif st is None:
                    why = "orig_missing"
                else:
                    geo = Geometry.load(geo_f)
                    x0, y0, x1, y1 = st["box"]
                    pts = geo.forward([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, (y0 + y1) / 2], [x1, (y0 + y1) / 2]])
                    hgt = float(np.hypot(*(pts[3] - pts[0])) + np.hypot(*(pts[2] - pts[1]))) / 2
                    cy = float(pts[:, 1].mean())
                    lx, rx = float(pts[4, 0]), float(pts[5, 0])
                    tol = a.tol * hgt
                    cands = [s for s in res["staffs"]
                             if abs((s["box"][1] + s["box"][3]) / 2 - cy) <= 0.35 * hgt
                             and abs(s["box"][0] - lx) <= tol and abs(s["box"][2] - rx) <= tol
                             and os.path.exists(os.path.join(a.photo_ex, name, f"staff-{s['index']}.png"))]
                    if len(cands) != 1:
                        near = [s for s in res["staffs"] if abs((s["box"][1] + s["box"][3]) / 2 - cy) <= 0.35 * hgt]
                        why = "staff_not_found" if not near else ("staff_cut_differently" if not cands else "staff_ambiguous")
                    else:
                        pimg = os.path.realpath(os.path.join(a.photo_ex, name, f"staff-{cands[0]['index']}.png"))
                        train.append(f"{pimg},{tok},{aux}")
                        c["photo"] += 1
                        # how the reading of the photo compares with the label (bars with full loss)
                        lab = [x.split()[:3] for x in open(tok).read().split("\n") if x.strip()]
                        got = [x.split()[:3] for x in cands[0]["tokens"]]
                        c["photo_read_as_label"] += int(lab == got)
            if why:
                train.append(ln)
                c["photo_fallback_plain"] += 1
                c["fallback_" + why] += 1
        c["plain"] = len(g["plain"])
        per[gname] = dict(sorted(c.items()))
        stats.update(c)
    if len(set(x.split(",")[1] for x in train)) != len(train):
        raise SystemExit("a staff is in the set twice")
    open(os.path.join(a.out, "train.txt"), "w").write("\n".join(train) + "\n")
    out = {"seed": pl["seed"], "size": len(train), "total": dict(sorted(stats.items())), "groups": per}
    json.dump(out, open(os.path.join(a.out, "mix.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("out")
    p.add_argument("--bwv", required=True)
    p.add_argument("--real", action="append", default=[])
    p.add_argument("--synth", required=True)
    p.add_argument("--size", type=int, default=5000)
    p.add_argument("--synth-frac", type=float, default=0.3)
    p.add_argument("--photo-frac", type=float, default=0.25)
    p.add_argument("--val", type=int, default=200)
    p.add_argument("--page-map", action="append", default=[], help="OLD=NEW prefix of page paths recorded by extract.py")
    p.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("finish")
    f.add_argument("out")
    f.add_argument("photo_pages")
    f.add_argument("photo_ex")
    f.add_argument("--tol", type=float, default=0.375, help="x tolerance of a staff end, in staff heights (0.375 = 1.5 staff spaces)")
    a = ap.parse_args()
    (plan if a.cmd == "plan" else finish)(a)


if __name__ == "__main__":
    main()

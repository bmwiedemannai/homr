"""N9 round A: one training index of a fixed size from build_n9 output.

BWV real staffs (index-n9-<print>.txt) make up --bwv-frac of the set, spread evenly over print
families (no family above its even share unless others run short; NBA/NBA2 and BGA/bga2 are one
family each, the Breitkopf parts one family); the rest are synthetic staffs (index-n9-synth.txt).
A validation set of --val staffs is drawn from the BWV pool first (same families, never in
training). Deterministic for a seed.

usage: mix_n9.py SET_DIR SYNTH_DIR OUT_DIR [--size 5000] [--bwv-frac 0.5] [--val 200] [--seed 0]
                 [--leave-out FAMILY | --only FAMILY]   (unseen-print runs: nba, bga, bhvs, frvs, bhparts, rosler, sibley, franz)
Output: OUT_DIR/train.txt, OUT_DIR/val.txt, OUT_DIR/mix.json (counts per family).
"""
import argparse
import glob
import json
import os
import random

FAMILY = {"nba": "nba", "nba2": "nba", "bga": "bga", "bga2": "bga"}


def family(key):
    if key.startswith("bhp-"):
        return "bhparts"
    return FAMILY.get(key, key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("synth_dir")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=5000)
    ap.add_argument("--bwv-frac", type=float, default=0.5)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--leave-out", default="", help="print family left out entirely (unseen-print run)")
    ap.add_argument("--only", default="", help="this print family only (per-print specialisation run)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pools = {}
    for f in sorted(glob.glob(os.path.join(a.set_dir, "index-n9-*.txt"))):
        key = os.path.basename(f)[len("index-n9-"):-4]
        lines = sorted(x.strip() for x in open(f) if x.strip())
        if family(key) == a.leave_out or (a.only and family(key) != a.only):
            continue
        pools.setdefault(family(key), []).extend(lines)
    for v in pools.values():
        v.sort()
        rng.shuffle(v)
    fams = sorted(pools)
    # validation: even share per family, taken off the pools
    val = []
    for i, fam in enumerate(fams):
        n = a.val // len(fams) + (1 if i < a.val % len(fams) else 0)
        val += pools[fam][:n]
        pools[fam] = pools[fam][n:]
    # training BWV share: water-filling, even per family
    want = int(round(a.size * a.bwv_frac))
    take = {f: 0 for f in fams}
    left = want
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
    train = [x for f in fams for x in pools[f][:take[f]]]
    syn = sorted(x.strip() for x in open(os.path.join(a.synth_dir, "index-n9-synth.txt")) if x.strip())
    rng.shuffle(syn)
    nsyn = a.size - len(train)
    if nsyn > len(syn):
        raise SystemExit(f"only {len(syn)} synthetic staffs for {nsyn}")
    train += syn[:nsyn]
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "train.txt"), "w").write("\n".join(sorted(train)) + "\n")
    open(os.path.join(a.out, "val.txt"), "w").write("\n".join(sorted(val)) + "\n")
    info = {"size": len(train), "bwv": sum(take.values()), "synth": nsyn, "val": len(val),
            "per_family": take, "pool_left": {f: len(pools[f]) - take[f] for f in fams},
            "seed": a.seed, "leave_out": a.leave_out, "only": a.only}
    json.dump(info, open(os.path.join(a.out, "mix.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps(info, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()

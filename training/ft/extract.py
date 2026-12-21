"""Run homr on page images and keep, for every staff, the image the transformer reads and
homr's own tokens: the raw material of the real-print training set.

For each page PAGE.png: OUT/PAGE/staff-K.png (the 256x1280 canvas as homr hands it to the
encoder) and OUT/PAGE/staffs.json [{index, box (page pixels of the input image: x0 y0 x1 y1),
tokens: [token line, ...] in homr's training format "rhythm pitch lift articulation slur
position" ("&" joins chord members)}]. Pages already done are skipped (resumable); a page
that fails gets staffs.json {"error": ...}.

usage: extract.py OUT PAGE... [--list FILE] [--shard K/N]
"""
import argparse
import json
import os
import shlex
import sys
import traceback

import cv2

# HOMR_TREE: the homr checkout (code + ONNX weights) that read the pages, so the extracted tokens are
# that reading; default: this checkout. HOMR_ARGS: more homr options for that reading, e.g.
# "--transformer ha0" (the weights of the farm engine homr-n9a)
ROOT = os.environ.get("HOMR_TREE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import onnxruntime as _ort  # noqa: E402

_Session = _ort.InferenceSession


def _one_thread_session(*a, **k):
    """ORT takes every core by default; one process per core runs faster without that."""
    so = k.get("sess_options") or _ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))
    so.inter_op_num_threads = 1
    k["sess_options"] = so
    return _Session(*a, **k)


_ort.InferenceSession = _one_thread_session

import homr.staff_parsing as sp  # noqa: E402
from homr import main as hm  # noqa: E402

CAPTURE = []


def symbols_to_lines(symbols):
    lines = []
    join = False
    for s in symbols:
        if s.rhythm == "chord":
            join = True
            continue
        t = f"{s.rhythm} {s.pitch} {s.lift} {s.articulation} {s.slur} {s.position}"
        if join and lines:
            lines[-1] += " & " + t
        else:
            lines.append(t)
        join = False
    return lines


_orig_parse = sp.parse_staff_image
_orig_tromr = sp.parse_staff_tromr


def parse_staff_image(debug, index, staff, image, regions, config, page_to_input_image=sp.identity,
                      prefix=None):
    seen = {}

    def tromr(staff_image, staff, config, prefix=None):
        seen["image"] = staff_image.copy()
        return _orig_tromr(staff_image=staff_image, staff=staff, config=config, prefix=prefix)

    sp.parse_staff_tromr = tromr
    try:
        result = _orig_parse(debug, index, staff, image, regions, config, page_to_input_image,
                             prefix=prefix)
    finally:
        sp.parse_staff_tromr = _orig_tromr
    a = page_to_input_image((float(staff.min_x), float(staff.min_y)))
    b = page_to_input_image((float(staff.max_x), float(staff.max_y)))
    CAPTURE.append({"index": index, "box": [round(a[0], 1), round(a[1], 1), round(b[0], 1), round(b[1], 1)],
                    "image": seen.get("image"), "tokens": symbols_to_lines(result),
                    # note/rest positions in the input image (snapped to noteheads), in symbol order
                    "notes": [[s.rhythm, s.pitch, s.lift,
                               None if s.image_coordinates is None else round(float(s.image_coordinates[0]), 1),
                               None if s.image_coordinates is None else round(float(s.image_coordinates[1]), 1)]
                              for s in result if s.rhythm.startswith(("note", "rest"))]})
    return result


sp.parse_staff_image = parse_staff_image


def one(page, out, config, xml_args, name=None):
    name = name or os.path.splitext(os.path.basename(page))[0]
    d = os.path.join(out, name)
    if os.path.exists(os.path.join(d, "staffs.json")):
        return
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, name + ".png")
    if not os.path.exists(tmp):
        os.symlink(os.path.realpath(page), tmp)
    CAPTURE.clear()
    try:
        hm.process_image(tmp, config, xml_args)
        rows = []
        for c in CAPTURE:
            if c["image"] is not None:
                cv2.imwrite(os.path.join(d, f"staff-{c['index']}.png"), c["image"])
            rows.append({k: v for k, v in c.items() if k != "image"})
        res = {"page": os.path.realpath(page), "staffs": rows}
    except Exception as e:  # noqa: BLE001
        res = {"page": os.path.realpath(page), "error": repr(e), "trace": traceback.format_exc()[-2000:]}
    for f in os.listdir(d):
        if f.endswith((".musicxml", ".layout.json", "_teaser.png")) or f == name + ".png":
            os.remove(os.path.join(d, f))
    with open(os.path.join(d, "staffs.json.tmp"), "w") as f:
        json.dump(res, f, indent=0)
    os.replace(os.path.join(d, "staffs.json.tmp"), os.path.join(d, "staffs.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("pages", nargs="*")
    ap.add_argument("--list")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    pages = [(None, p) for p in a.pages]
    if a.list:  # lines "PATH" or "NAME PATH"
        for x in open(a.list):
            f = x.split()
            if f:
                pages.append((f[0], f[1]) if len(f) == 2 else (None, f[0]))
    k, n = map(int, a.shard.split("/"))
    pages = pages[k::n]
    if not pages:
        return
    config, xml_args = build_config(pages[0][1])
    for i, (name, p) in enumerate(pages):
        one(p, a.out, config, xml_args, name)
        print(f"{i + 1}/{len(pages)} {p}", flush=True)


def build_config(any_image):
    """homr.main's ProcessingConfig and XmlGeneratorArguments for `homr --gpu no --no-title $HOMR_ARGS`."""
    captured = {}
    orig = hm.run_homr

    def fake(images, config, xml_args):
        captured["c"] = (config, xml_args)

    hm.run_homr = fake
    try:
        sys.argv = ["homr", "--gpu", "no", "--no-title", *shlex.split(os.environ.get("HOMR_ARGS", "")),
                    any_image]
        try:
            hm.main()
        except SystemExit:
            pass
    finally:
        hm.run_homr = orig
    if "c" not in captured:
        raise SystemExit("could not build homr's config from main()")
    return captured["c"]


if __name__ == "__main__":
    main()

"""A whole page as a phone would photograph it: the page is never cut, only seen differently.

The page (a real scan or a rendered staff) lies on a desk and is photographed by hand:
smaller (a 12 MP phone gives a full-score page a staff space of 14-28 px), slightly turned,
seen at an angle (perspective), not flat (in two of three pictures the page curls into the
binding beside the music: the staff lines bend away there, up to a slope of 0.3, the page is
foreshortened and shaded; plus a shallow curl and wave over the whole page), on tinted paper with grey ink, lit unevenly with a soft shadow, a little out of
focus, sharpened and denoised by the phone, and stored as JPEG. The ranges are set from
measurements on real phone photos (work/round4/photo/REPORT.md; photostats.py).

Everything is drawn from one seed, so a page and a seed give the same bytes every time.
The geometry is kept: `Geometry(p).forward(points)` maps page pixels to photo pixels,
`.inverse(points)` maps back, and `warp(array, p)` sends any image or label map of the page
through the same geometry (no light, blur, noise), so the truth (staff boxes, note
positions, pixel labels) follows the picture through the warp.

usage (one page):   photo_filter.py IN.png OUT.png [--seed N] [--space PX]
usage (many pages): photo_filter.py --list FILE OUTDIR   (lines "NAME PATH [SPACE]"; seed = crc32(NAME))
Writes OUT.png and OUT.geom.json (the parameters; Geometry.load reads them back).
"""
import argparse
import json
import os
import sys
import zlib

import cv2
import numpy as np

DESKS = ((96, 112, 128), (60, 70, 82), (150, 160, 168), (45, 48, 52), (170, 185, 200), (110, 135, 160))  # BGR


def estimate_space(gray):
    """Staff space in px: the most common white vertical run longer than a line (run-length estimate)."""
    h, w = gray.shape
    thr = min(200, int(np.percentile(gray, 50)) - 40) if gray.dtype == np.uint8 else 128
    binary = gray < max(thr, 60)
    black = np.zeros(161, np.int64)
    white = np.zeros(161, np.int64)
    for x in np.linspace(w * 0.15, w * 0.85, 80).astype(int):
        c = binary[:, x].astype(np.int8)
        d = np.flatnonzero(np.diff(c))
        if len(d) < 2:
            continue
        runs = np.diff(d)
        vals = c[d[:-1] + 1]
        ok = runs <= 160
        np.add.at(black, runs[ok & (vals == 1)], 1)
        np.add.at(white, runs[ok & (vals == 0)], 1)
    if black[1:].sum() == 0:
        return None
    line = int(np.argmax(black[1:]) + 1)
    lo = max(line + 2, 4)
    if white[lo:].sum() == 0:
        return None
    return int(np.argmax(white[lo:]) + lo) + line


class Geometry:
    """page px -> photo px: scale, curl (defined on the photo side, so the inverse is exact
    and the forward map is a short fixed-point iteration), then a homography."""

    def __init__(self, p):
        self.p = p
        self.H = np.array(p["homography"], np.float64)
        self.Hi = np.linalg.inv(self.H)

    @staticmethod
    def load(path):
        return Geometry(json.load(open(path)))

    def _gutter(self, x):
        """exp(-distance from the binding / length) at scaled-page x; 0 without a binding curl."""
        p = self.p
        if not p.get("gut"):
            return None
        d = (p["gut_x"] - x) * p["gut_side"]          # > 0 on the page, 0 at the binding
        return np.exp(-np.clip(d, -1.5 * p["gut_len"], None) / p["gut_len"])

    def _curl(self, x, y):
        """Displacement (dx, dy) of the flat-page sample position for a point of the curled
        page, both in scaled-page px (before the desk pad).
        Two parts: a shallow curl and wave over the whole page, and the curl into the binding:
        within a few staff spaces of the binding the lines bend away (slope gut_slope at the
        binding, fanning out with gut_fan above and below the middle) and the page is seen
        foreshortened (gut_squeeze)."""
        p = self.p
        w, h = p["scaled_w"], p["scaled_h"]
        u = x / w
        if p["curl_side"] < 0:
            u = 1 - u
        v = y / h - 0.5
        u = np.clip(u, -0.2, 1.2)
        dy = p["curl_y"] * u * u + p["curl_fan"] * u * u * v * 2 + p["wave"] * np.sin(2 * np.pi * (p["wave_f"] * x / w + p["wave_ph"]))
        dx = p["curl_x"] * u * u * u * (-p["curl_side"])
        e = self._gutter(x)
        if e is not None:
            dy = dy + (p["gut_slope"] + p["gut_fan"] * np.clip(2 * v, -1.2, 1.2)) * p["gut_len"] * e
            dx = dx + p["gut_side"] * p["gut_squeeze"] * p["gut_len"] * e
        return dx, dy

    def inverse(self, pts):
        """photo px -> page px."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        q = np.c_[pts, np.ones(len(pts))] @ self.Hi.T
        x, y = q[:, 0] / q[:, 2] - self.p["pad"], q[:, 1] / q[:, 2] - self.p["pad"]
        dx, dy = self._curl(x, y)
        s = self.p["scale"]
        return np.c_[(x + dx) / s, (y + dy) / s]

    def forward(self, pts):
        """page px -> photo px."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        s = self.p["scale"]
        tx, ty = pts[:, 0] * s, pts[:, 1] * s
        x, y = tx.copy(), ty.copy()
        for _ in range(40):
            dx, dy = self._curl(x, y)
            x, y = tx - dx, ty - dy
        q = np.c_[x + self.p["pad"], y + self.p["pad"], np.ones(len(x))] @ self.H.T
        return np.c_[q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]]


def draw_params(rng, w, h, space, want_space=None, ink_x=None):
    """All random choices of one photo, as plain numbers."""
    if want_space is None:
        want_space = rng.uniform(16, 32)      # line pitch (space + line); real photos: 26-31, a full-score page at 12 MP: ~17
    scale = min(1.6, want_space / space) if space else min(1.0, 3600 / max(w, h))   # a small rendered staff may grow
    # the page share of the picture: a whole full-score page at 12 MP has a line pitch near 17 px,
    # a half-page shot or a small book twice that; 30 MP of page is the upper end of both
    scale = min(scale, (30e6 / (w * h)) ** 0.5)
    sw, sh = int(round(w * scale)), int(round(h * scale))
    sp = (space or 30) * scale
    pad = int(round(rng.uniform(0.03, 0.08) * max(sw, sh)))
    W, H = sw + 2 * pad, sh + 2 * pad
    corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    jit = rng.uniform(0.012, 0.055)
    moved = corners + rng.uniform(-jit, jit, (4, 2)) * [W, H]
    ang = rng.uniform(-1.2, 1.2)
    zoom = rng.uniform(0.95, 0.99)
    R = np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), ang, zoom), [0, 0, 1]])
    Hm = R @ cv2.getPerspectiveTransform(corners, moved.astype(np.float32)).astype(np.float64)
    # the binding: on one side of the page, a little outside the music (small books have narrow
    # inner margins). Real photos of a songbook: 11 % of staffs start in a curl of slope ~0.19,
    # 40 % have an end of slope ~0.09, the rest 0.02-0.04 (work/round4/photo-diag/REPORT.md).
    gut = bool(rng.random() < 0.65)
    gside = int(rng.choice([-1, 1]))                 # -1: binding on the left (staff starts curl)
    x0, x1 = (ink_x[0] * scale, ink_x[1] * scale) if ink_x else (0.06 * sw, 0.94 * sw)
    gdist = rng.uniform(-1.0, 5.0) * sp              # binding outside the music by this much (inside if < 0)
    gx = x0 - gdist if gside < 0 else x1 + gdist
    gslope = float(rng.choice([-1, 1]) * rng.uniform(0.04, 0.30))
    paper = rng.uniform(172, 216)
    cast = rng.uniform(10, 34)
    warm = rng.uniform(0.3, 1.0)       # share of the cast that is "warm" (blue low); else a mild other tint
    ink = rng.uniform(40, 112)
    return {
        "scale": float(scale), "scaled_w": sw, "scaled_h": sh, "pad": pad, "out_w": W, "out_h": H,
        "space": float(sp), "homography": Hm.tolist(), "rotation": float(ang),
        "curl_side": int(rng.choice([-1, 1])), "curl_y": float(rng.uniform(-1.0, 1.0) * rng.uniform(0.1, 1.5) * sp),
        "curl_fan": float(rng.uniform(-1.0, 1.0) * 1.2 * sp), "curl_x": float(rng.uniform(0, 1.5) * sp),
        "wave": float(rng.uniform(0, 0.15) * sp), "wave_f": float(rng.uniform(0.6, 2.2)), "wave_ph": float(rng.uniform(0, 1)),
        "gut": gut, "gut_side": gside, "gut_x": float(gx), "gut_len": float(rng.uniform(4.0, 12.0) * sp),
        "gut_slope": gslope, "gut_fan": float(rng.uniform(-0.12, 0.12)), "gut_squeeze": float(rng.uniform(0.0, 0.45)),
        "gut_shade": float(rng.uniform(0.05, 0.40)), "gut_shade_len": float(rng.uniform(1.0, 2.5)),
        "desk": [int(c) for c in DESKS[int(rng.integers(len(DESKS)))]],
        "paper_bgr": [float(paper - cast * warm), float(paper - cast * warm * 0.45), float(paper)],
        "ink_bgr": [float(ink + rng.uniform(-8, 8)) for _ in range(3)],
        "light_angle": float(rng.uniform(0, 2 * np.pi)), "light_amp": float(rng.uniform(0.02, 0.14)),
        "shadow": bool(rng.random() < 0.35), "shadow_xy": [float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.1, 0.9))],
        "shadow_size": [float(rng.uniform(0.2, 0.6)), float(rng.uniform(0.12, 0.4))], "shadow_depth": float(rng.uniform(0.03, 0.15)),
        "blur": float(max(0.25, rng.uniform(0.005, 0.04) * sp)), "motion": float(rng.uniform(1.5, 4.0)) if rng.random() < 0.2 else 0.0,
        "motion_angle": float(rng.uniform(0, 180)), "sharpen": float(rng.uniform(0.2, 0.9)) if rng.random() < 0.6 else 0.0,
        "noise": float(rng.uniform(0.0, 2.6)), "jpeg": int(rng.integers(80, 97)),
        "noise_seed": int(rng.integers(1 << 31)),
    }


def sample_map(p):
    """(map_x, map_y, x): for every photo pixel the position on the scaled flat page it shows
    (float32, for cv2.remap) and the page x before the curl (for the shade at the binding)."""
    geo = Geometry(p)
    pad, W, H = p["pad"], p["out_w"], p["out_h"]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    q = np.stack([xx, yy, np.ones_like(xx)], -1) @ geo.Hi.T
    x = q[..., 0] / q[..., 2] - pad
    y = q[..., 1] / q[..., 2] - pad
    dx, dy = geo._curl(x, y)
    return (x + dx).astype(np.float32), (y + dy).astype(np.float32), x


def warp(arr, p, interpolation=cv2.INTER_LINEAR, border=0, maps=None):
    """Any image or label map of the ORIGINAL page (H x W or H x W x C) as the photo sees it:
    the geometry only (scale, curl, perspective), no light, blur or noise. Use
    cv2.INTER_NEAREST for class maps. `maps` = sample_map(p), to reuse it for several arrays."""
    mx, my, _x = maps or sample_map(p)
    small = cv2.resize(arr, (p["scaled_w"], p["scaled_h"]),
                       interpolation=cv2.INTER_NEAREST if interpolation == cv2.INTER_NEAREST
                       else (cv2.INTER_AREA if p["scale"] <= 1 else cv2.INTER_CUBIC))
    return cv2.remap(small, mx, my, interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def render(img, p):
    """The photo of page `img` (BGR or grey uint8) under parameters p."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    geo = Geometry(p)
    sw, sh, W, H = p["scaled_w"], p["scaled_h"], p["out_w"], p["out_h"]
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA if p["scale"] <= 1 else cv2.INTER_CUBIC)
    # paper and ink: darkness of the scan -> between paper colour and ink colour
    dark = 1.0 - small.astype(np.float32).mean(axis=2) / 255.0
    paper = np.array(p["paper_bgr"], np.float32)
    ink = np.array(p["ink_bgr"], np.float32)
    page = paper[None, None, :] - dark[..., None] * (paper - ink)[None, None, :]
    mx, my, x = sample_map(p)
    desk = np.array(p["desk"], np.float32)
    out = cv2.remap(page, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(c) for c in desk))
    # light: a ramp over the picture, a soft shadow, and the shade of the page falling into the binding
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W - 0.5, yy / H - 0.5
    ramp = 1.0 + p["light_amp"] * (u * np.cos(p["light_angle"]) + v * np.sin(p["light_angle"]))
    if p["shadow"]:
        cx, cy = p["shadow_xy"]
        sx, sy = p["shadow_size"]
        ramp = ramp * (1 - p["shadow_depth"] * np.exp(-(((u + 0.5 - cx) / sx) ** 2 + ((v + 0.5 - cy) / sy) ** 2)))
    if p.get("gut"):
        d = (p["gut_x"] - x) * p["gut_side"]
        ramp = ramp * (1 - p["gut_shade"] * np.exp(-np.clip(d, 0, None) / (p["gut_len"] * p["gut_shade_len"]))).astype(np.float32)
    out = out * ramp[..., None].astype(np.float32)
    out = cv2.GaussianBlur(out, (0, 0), p["blur"])
    if p["motion"] > 0:
        n = int(np.ceil(p["motion"])) | 1
        k = np.zeros((n, n), np.float32)
        c = n // 2
        a = np.deg2rad(p["motion_angle"])
        for t in np.linspace(-p["motion"] / 2, p["motion"] / 2, 4 * n):
            k[int(round(c + t * np.sin(a))), int(round(c + t * np.cos(a)))] = 1
        out = cv2.filter2D(out, -1, k / k.sum())
    if p["sharpen"] > 0:
        out = out + p["sharpen"] * (out - cv2.GaussianBlur(out, (0, 0), 1.6))
    nrng = np.random.default_rng(p["noise_seed"])
    if p["noise"] > 0:
        out = out + nrng.normal(0, p["noise"], out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def ink_extent(gray):
    """(x0, x1) of the music on the page: the columns between the 1st and 99th percentile of the dark pixels."""
    dark = (gray < 128).sum(axis=0).astype(np.float64)
    if dark.sum() < 100:
        return None
    c = np.cumsum(dark) / dark.sum()
    return int(np.searchsorted(c, 0.01)), int(np.searchsorted(c, 0.99))


def photo(img, seed, want_space=None):
    """(photo image, parameters) of a page for a seed."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rng = np.random.default_rng(seed)
    p = draw_params(rng, gray.shape[1], gray.shape[0], estimate_space(gray), want_space, ink_extent(gray))
    p["seed"] = int(seed)
    return render(img, p), p


def one(src, dst, seed, want_space=None):
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {src}")
    out, p = photo(img, seed, want_space)
    p["source"] = os.path.basename(src)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    cv2.imwrite(dst, out, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    with open(os.path.splitext(dst)[0] + ".geom.json", "w") as f:
        json.dump(p, f, indent=0, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--list", action="store_true", help="A is a list file (NAME PATH [SPACE]), B the output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--space", type=float, default=None)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    cv2.setNumThreads(int(os.environ.get("PHOTO_THREADS", "2")))
    if not a.list:
        one(a.a, a.b, a.seed, a.space)
        return
    k, n = map(int, a.shard.split("/"))
    rows = [x.split() for x in open(a.a) if x.strip()][k::n]
    for i, r in enumerate(rows):
        name, src = r[0], r[1]
        dst = os.path.join(a.b, name + ".png")
        if not os.path.exists(os.path.splitext(dst)[0] + ".geom.json"):
            one(src, dst, zlib.crc32(name.encode()), float(r[2]) if len(r) > 2 else None)
        print(f"{i + 1}/{len(rows)} {name}", flush=True)


if __name__ == "__main__":
    sys.exit(main())

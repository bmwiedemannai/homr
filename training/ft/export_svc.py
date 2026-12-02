"""Export a fine-tuned TrOMR state to the ONNX files homr-svc reads, as homr's own
training/onnx pipeline makes them, and build a runnable homr tree around them.

encoder_NAME.onnx        fp32 (TorchScript exporter, simplified)
decoder_NAME.onnx        int8 dynamic quantization of the simplified decoder, fused
                         (what `homr --gpu no` loads; the shipped "fp32" decoder is made so)
decoder_NAME_fp16.onnx   fp16, fused; encoder_NAME_fp16.onnx fp16 (GPU paths, unused by homr-svc)
NAME is the shipped model name, so the tree's homr loads the candidate unchanged.
The tree: a copy of SRC (the omr-service branch worktree, no .git) with these files in
homr/transformer/ and the shipped segnet. Writes TREE/MODEL.json (sha256 of every file).

usage: export_svc.py STATE.pth TREE [--src ~/git/music/homr-omr-service]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from training.ft.rebuild import NAME, export  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("tree")
    ap.add_argument("--src", default=os.path.expanduser("~/git/music/homr-omr-service"))
    a = ap.parse_args()
    from training.onnx.fuse import fuse_decoder
    from training.onnx.quantization import quantization_fp16, quantization_int8
    st = torch.load(a.state, map_location="cpu", weights_only=False)
    st = st.get("state", st)
    a.tree = os.path.abspath(a.tree)
    work = a.tree + ".export"
    os.makedirs(work, exist_ok=True)
    enc, dec, dec16 = export(st, work, fp16_decoder=True)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        enc16 = os.path.join(work, "encoder_fp16.onnx")
        quantization_fp16(enc, enc16)
        dec8 = os.path.join(work, "decoder_int8.onnx")
        quantization_int8(dec, dec8)
        fuse_decoder(dec8)
    finally:
        os.chdir(cwd)
    if os.path.exists(a.tree):
        shutil.rmtree(a.tree)
    shutil.copytree(a.src, a.tree, symlinks=False, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "*.onnx", "datasets", "current_training", "*.musicxml"))
    tdir = os.path.join(a.tree, "homr", "transformer")
    for src, name in ((enc, f"encoder_{NAME}.onnx"), (dec8, f"decoder_{NAME}.onnx"),
                      (dec16, f"decoder_{NAME}_fp16.onnx"), (enc16, f"encoder_{NAME}_fp16.onnx")):
        shutil.copyfile(src, os.path.join(tdir, name))
    sdir = os.path.join(a.src, "homr", "segmentation")
    for f in os.listdir(sdir):
        if f.endswith(".onnx"):
            shutil.copyfile(os.path.realpath(os.path.join(sdir, f)),
                            os.path.join(a.tree, "homr", "segmentation", f))
    files = {}
    for d in ("transformer", "segmentation"):
        for f in sorted(os.listdir(os.path.join(a.tree, "homr", d))):
            if f.endswith(".onnx"):
                files[f"homr/{d}/{f}"] = sha(os.path.join(a.tree, "homr", d, f))
    json.dump({"state": os.path.abspath(a.state), "state_sha256": sha(a.state), "files": files},
              open(os.path.join(a.tree, "MODEL.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps(files, indent=1))


if __name__ == "__main__":
    main()

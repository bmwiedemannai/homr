"""Compare a PyTorch TrOMR state (rebuild.py / fine-tune output) with ONNX models on staff
canvases: encoder output difference and greedy token sequences.

usage: verify.py STATE.pth IMAGE... [--onnx-dir DIR --onnx-name NAME]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import timm
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
_create = timm.create_model
timm.create_model = lambda *a, **k: _create(*a, **{**k, "pretrained": False})

from homr.transformer.configs import Config  # noqa: E402
from homr.transformer.staff2score import Staff2Score as OnnxS2S  # noqa: E402
from homr.transformer.staff2score import _transform  # noqa: E402
from training.architecture.transformer.tromr_arch import TrOMR  # noqa: E402


def tok(s):
    return f"{s.rhythm}|{s.pitch}|{s.lift}|{s.articulation}|{s.slur}|{s.position}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--onnx-dir")
    ap.add_argument("--onnx-name")
    a = ap.parse_args()
    cfg = Config()
    if a.onnx_dir:
        cfg.filepaths.encoder_path = os.path.join(a.onnx_dir, f"encoder_{a.onnx_name}.onnx")
        cfg.filepaths.decoder_path = os.path.join(a.onnx_dir, f"decoder_{a.onnx_name}.onnx")
    st = torch.load(a.state, map_location="cpu", weights_only=False)
    st = st.get("state", st)
    model = TrOMR(cfg)
    print(model.load_state_dict(st, strict=False))
    model.eval()
    onnx = OnnxS2S(cfg, use_gpu_inference=False) if "use_gpu_inference" in OnnxS2S.__init__.__code__.co_varnames else OnnxS2S(cfg)
    same = 0
    for p in a.images:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        x = _transform(image=img)
        with torch.no_grad():
            ctx_t = model.encoder(torch.from_numpy(x).float()).numpy()
            out_t = model.generate(torch.from_numpy(x).float())
        ctx_o = onnx.encoder.generate(x)
        out_o = onnx.predict(img)
        d = np.abs(ctx_t - ctx_o).max() / (np.abs(ctx_o).max() + 1e-9)
        a1 = [tok(s) for s in out_t]
        b1 = [tok(s) for s in out_o]
        same += a1 == b1
        print(os.path.basename(p), f"enc rel max diff {d:.2e}", "tokens equal" if a1 == b1 else
              f"tokens differ: {len(a1)} vs {len(b1)}; first diff at "
              f"{next((i for i, (u, v) in enumerate(zip(a1, b1)) if u != v), min(len(a1), len(b1)))}")
    print(f"{same}/{len(a.images)} staffs with equal tokens")


if __name__ == "__main__":
    main()

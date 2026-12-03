"""Rebuild a PyTorch state dict of the shipped TrOMR model from its ONNX files.

homr publishes only ONNX checkpoints (encoder fp32; decoder fp16 and an int8-quantized
"fp32" file). To fine-tune we need the PyTorch weights. Method: give every parameter of a
fresh TrOMR a unique random value, run it through homr's own export pipeline
(training/onnx: convert, simplify, fp16, fuse) and find, for every initializer of the
result, the parameter it came from and how (as is, transposed, a column block of a
concatenation, fp16). The shipped graph has the same topology, so the initializer at the
same place (node index within its op type, input slot) gives the parameter's value.

usage: rebuild.py OUT.pth [--workdir DIR]
"""
import argparse
import os
import re
import sys
from collections import defaultdict

import numpy as np
import onnx
import timm
import torch
from onnx import numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

_create = timm.create_model


def _no_download(*a, **k):
    k["pretrained"] = False
    return _create(*a, **k)


timm.create_model = _no_download

from homr.transformer.configs import Config  # noqa: E402
from training.architecture.transformer.tromr_arch import TrOMR  # noqa: E402

SHIP = os.path.join(ROOT, "homr", "transformer")
NAME = "pytorch_model_509-2293bba14bfea47d9d28411339362af15fce4c31"


def export(state, workdir, fp16_decoder=True):
    """homr's tromr_to_onnx on `state` into workdir; returns (encoder fp32, decoder fp16) paths."""
    import training.onnx.convert as conv
    from training.onnx.fuse import fuse_decoder
    from training.onnx.quantization import quantization_fp16
    from training.onnx.simplify import main as simplify

    workdir = os.path.abspath(workdir)
    os.makedirs(workdir, exist_ok=True)
    # the shipped files come from the TorchScript exporter (torch < 2.9 default)
    if not getattr(torch.onnx.export, "_legacy", False):
        _export = torch.onnx.export

        def legacy(*a, **k):
            k["dynamo"] = False
            return _export(*a, **k)

        legacy._legacy = True
        torch.onnx.export = legacy
    cfg = Config()
    cfg.filepaths.encoder_path = os.path.join(workdir, "encoder.onnx")
    cfg.filepaths.decoder_path = os.path.join(workdir, "decoder.onnx")
    cfg.filepaths.decoder_path_fp16 = os.path.join(workdir, "decoder_fp16.onnx")
    conv.Config = lambda: cfg
    enc = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    dec = {k[len("decoder.net."):]: v for k, v in state.items() if k.startswith("decoder.net.")}
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        torch.save(enc, "encoder_weights.pt")
        torch.save(dec, "decoder_weights.pt")
        e = conv.convert_encoder(True)
        simplify(e)
        d = conv.convert_decoder(True)
        simplify(d)
        if fp16_decoder:
            quantization_fp16(d, cfg.filepaths.decoder_path_fp16)
            fuse_decoder(cfg.filepaths.decoder_path_fp16)
    finally:
        os.chdir(cwd)
    return e, d, cfg.filepaths.decoder_path_fp16


def slots(model):
    """[(op_type, index within op type, input slot, initializer name)] in graph order."""
    inits = {i.name for i in model.graph.initializer}
    count = defaultdict(int)
    out = []
    for n in model.graph.node:
        k = count[n.op_type]
        count[n.op_type] += 1
        for j, x in enumerate(n.input):
            if x in inits:
                out.append((n.op_type, k, j, x))
    return out


def find_origin(arr, params):
    """(param name, how) for an initializer array of the probe export, or None."""
    a = arr.astype(np.float32)
    for name, p in params.items():
        if p.size == 0:
            continue
        if p.shape == a.shape and np.allclose(p, a, rtol=1e-2, atol=1e-3):
            return name, ("same",)
        if p.ndim == 2 and p.T.shape == a.shape and np.allclose(p.T, a, rtol=1e-2, atol=1e-3):
            return name, ("T",)
    return None


def build_map(probe_state, probe_model):
    params = {k: v.detach().float().numpy() for k, v in probe_state.items()}
    inits = {i.name: numpy_helper.to_array(i) for i in probe_model.graph.initializer}
    found = {}
    for op, k, j, name in slots(probe_model):
        arr = inits[name]
        if arr.dtype not in (np.float32, np.float16) or arr.size < 2:
            continue
        o = find_origin(arr, params)
        if o is not None:
            found[(op, k, j)] = (name, o)
            continue
        # concatenation along the last axis of several transposed linear weights (fused qkv)
        if arr.ndim == 2:
            parts = []
            col = 0
            ok = True
            while col < arr.shape[1] and ok:
                ok = False
                for pn, p in params.items():
                    if p.ndim == 2 and p.shape[1] == arr.shape[0] and col + p.shape[0] <= arr.shape[1]:
                        blk = arr[:, col:col + p.shape[0]].astype(np.float32)
                        if np.allclose(blk, p.T, rtol=1e-2, atol=1e-3):
                            parts.append((pn, col, col + p.shape[0]))
                            col += p.shape[0]
                            ok = True
                            break
            if ok and parts:
                found[(op, k, j)] = (name, (None, ("concatT", parts)))
    return found


def int8_values(fp16_inits):
    """The decoder values of the file `homr --gpu no` runs (int8 dynamic, "fp32" name) for
    the initializers of the fp16 file (same names): fp32 tensors as they are, quantized ones
    dequantized ((q - zero point) * scale). quantize_dynamic of these values gives the same
    int8 tensors again, so an export without training reproduces the shipped CPU decoder;
    the fp16 values differ from it in the last bit of ~0.3 % of the int8 weights and biases by
    up to 6e-5, which flipped decoder tokens on Ricordi pages (R-GPU2 check, 3 Dec)."""
    m = onnx.load(os.path.join(SHIP, f"decoder_{NAME}.onnx"))
    q = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    out = {}
    for name, arr in fp16_inits.items():
        if arr.dtype not in (np.float16, np.float32) or arr.size < 2:
            out[name] = arr
        elif name in q and q[name].dtype == np.float32:
            out[name] = q[name]
        elif name + "_quantized" in q:
            w = q[name + "_quantized"].astype(np.float32)
            zp = q[name + "_zero_point"].astype(np.float32)
            out[name] = ((w - zp) * q[name + "_scale"].astype(np.float32)).astype(np.float32)
        else:
            raise SystemExit(f"decoder initializer {name} not in the int8 file")
        assert out[name].shape == arr.shape, name
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workdir", default="rebuild_work")
    ap.add_argument("--decoder-values", choices=("int8", "fp16"), default="int8",
                    help="decoder values from the shipped CPU (int8) file, which an untrained "
                         "export then reproduces, or from the fp16 file (until 3 Dec)")
    a = ap.parse_args()
    torch.manual_seed(1202)
    cfg = Config()
    model = TrOMR(cfg)
    model.eval()
    state = model.state_dict()
    g = torch.Generator().manual_seed(7)
    probe = {}
    for k, v in state.items():
        if v.is_floating_point():
            probe[k] = torch.randn(v.shape, generator=g) * 0.5 + 0.01 * (hash(k) % 97)
        else:
            probe[k] = v.clone()
    rebuilt = {k: v.clone() for k, v in state.items()}
    assigned = {}
    # encoder: the shipped file keeps parameter names on most initializers; MatMul weights
    # and layer scales are named after their node (exporter versions differ in topology)
    sm = onnx.load(os.path.join(SHIP, f"encoder_{NAME}.onnx"))
    sinit = {i.name: numpy_helper.to_array(i) for i in sm.graph.initializer}
    for name, arr in sinit.items():
        if name.startswith("model.") and "encoder." + name in state:
            rebuilt["encoder." + name] = torch.from_numpy(arr.astype(np.float32).copy()).reshape(
                state["encoder." + name].shape)
            assigned["encoder." + name] = name
    if "proj.bias" in sinit:
        rebuilt["encoder.proj.bias"] = torch.from_numpy(sinit["proj.bias"].astype(np.float32).copy())
        assigned["encoder.proj.bias"] = "proj.bias"
    for n in sm.graph.node:
        if n.name == "/Add" and len(n.input) == 2 and n.input[1] in sinit and sinit[n.input[1]].ndim == 4:
            pe = sinit[n.input[1]].astype(np.float32)  # (1, H, W, D): [pos_h | pos_w], constant-folded
            hd = state["encoder.pos_embed_h"].shape[-1]
            rebuilt["encoder.pos_embed_h"] = torch.from_numpy(pe[:, :, 0, :hd].copy())
            rebuilt["encoder.pos_embed_w"] = torch.from_numpy(pe[:, 0, :, hd:].copy())
            assigned["encoder.pos_embed_h"] = assigned["encoder.pos_embed_w"] = n.input[1]
    for n in sm.graph.node:
        for j, x in enumerate(n.input):
            if x not in sinit or x.startswith("model.") or x == "proj.bias" or sinit[x].size < 2:
                continue
            if n.name == "/Add":
                continue
            path = n.name.strip("/").split("/")
            if n.op_type == "MatMul":
                mod = ".".join(p for p in path[:-1] if p not in ("blocks",) or False)
                mod = n.name.strip("/").rsplit("/", 1)[0]
                parts = mod.split("/")
                # "/stages.0/blocks/blocks.0/mlp/fc1" -> stages.0.blocks.0.mlp.fc1
                dotted = ".".join(q for i, q in enumerate(parts) if not (q == "blocks" and i + 1 < len(parts) and parts[i + 1].startswith("blocks.")))
                key = "encoder.model." + dotted + ".weight"
                if key not in state:
                    key = "encoder." + dotted + ".weight"
                if key in state:
                    rebuilt[key] = torch.from_numpy(sinit[x].astype(np.float32).T.copy())
                    assigned[key] = x
                else:
                    print("unmapped encoder MatMul", n.name, x)
            elif n.op_type == "Mul" and sinit[x].ndim == 4:
                parts = n.name.strip("/").rsplit("/", 1)[0].split("/")
                dotted = ".".join(q for i, q in enumerate(parts) if not (q == "blocks" and i + 1 < len(parts) and parts[i + 1].startswith("blocks.")))
                key = "encoder.model." + dotted + ".gamma"
                if key in state:
                    rebuilt[key] = torch.from_numpy(sinit[x].astype(np.float32).reshape(-1).copy())
                    assigned[key] = x
                else:
                    print("unmapped encoder Mul", n.name, x)
            elif n.op_type not in ("Div", "Add", "Mul", "Reshape"):
                print("unmapped encoder initializer", n.op_type, n.name, x, sinit[x].shape)
    # decoder: parameters by node name; the fused q/k/v MatMuls (unnamed, [512, 1536]) feed
    # a Split whose outputs are inputs 0/1/2 (q/k/v) of the layer's MultiHeadAttention node
    sm = onnx.load(os.path.join(SHIP, f"decoder_{NAME}_fp16.onnx"))
    sinit = {i.name: numpy_helper.to_array(i) for i in sm.graph.initializer}
    if a.decoder_values == "int8":
        sinit = int8_values(sinit)
    ship_qkv = []

    def dotted(node_name):
        parts = node_name.strip("/").rsplit("/", 1)[0].split("/")
        if parts and parts[0] == "model":
            parts = parts[1:]
        keep = [q for i, q in enumerate(parts) if not (i + 1 < len(parts) and parts[i + 1].startswith(q + "."))]
        return ".".join(keep)

    for name, arr in sinit.items():
        if name.startswith("model.") and "decoder.net." + name[6:] in state:
            key = "decoder.net." + name[6:]
            rebuilt[key] = torch.from_numpy(arr.astype(np.float32).copy()).reshape(state[key].shape)
            assigned[key] = name
    for n in sm.graph.node:
        for j, x in enumerate(n.input):
            if x not in sinit or x.startswith("model.") or sinit[x].size < 2:
                continue
            arr = sinit[x].astype(np.float32)
            if n.op_type == "MatMul" and not n.name and arr.shape == (512, 1536):
                ship_qkv.append(arr)
            elif n.op_type == "MatMul":
                key = "decoder.net." + dotted(n.name) + ".weight"
                if key in state:
                    rebuilt[key] = torch.from_numpy(arr.T.copy())
                    assigned[key] = x
                else:
                    print("unmapped decoder MatMul", n.name, x)
            elif n.op_type == "Mul" and arr.ndim == 1:
                key = "decoder.net." + dotted(n.name) + ".gamma"
                if key in state:
                    # x-transformers LayerNorm(unit_offset=True): the graph holds gamma + 1
                    rebuilt[key] = torch.from_numpy(arr.copy() - 1.0)
                    assigned[key] = x
                else:
                    print("unmapped decoder Mul", n.name, x)
    cons = defaultdict(list)
    for n in sm.graph.node:
        for j, x in enumerate(n.input):
            cons[x].append((n, j))
    for n in sm.graph.node:
        if not (n.op_type == "MatMul" and not n.name and n.input[1] in sinit
                and sinit[n.input[1]].shape == (512, 1536)):
            continue
        arr = sinit[n.input[1]].astype(np.float32)
        (split, _), = cons[n.output[0]]
        assert split.op_type == "Split", split.op_type
        for i, o in enumerate(split.output):
            (mha, slot), = cons[o]
            layer = int(re.match(r"layers_(\d+)_1_MultiHeadAttention", mha.name)[1])
            key = f"decoder.net.attn_layers.layers.{layer}.1.to_{'qkv'[slot]}.weight"
            rebuilt[key] = torch.from_numpy(np.ascontiguousarray(arr[:, 512 * i:512 * (i + 1)].T))
            assigned[key] = n.input[1]
    missing = [k for k, v in state.items() if v.is_floating_point() and k not in assigned]
    print(f"assigned {len(assigned)} of {sum(1 for v in state.values() if v.is_floating_point())} "
          f"float tensors; missing {len(missing)}")
    for k in missing:
        print("  missing", k, tuple(state[k].shape))
    torch.save({"state": rebuilt, "missing": missing}, a.out)


if __name__ == "__main__":
    main()

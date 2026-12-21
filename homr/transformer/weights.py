"""
Transformer weights other than the shipped ones, chosen with --transformer NAME.

The ONNX files are not in git. They go into homr/transformer/finetuned/NAME/ under the file
names of the shipped models (as training/ft/export_svc.py writes them), and every file a run
loads is checked against its sha256 here before it is used.
"""

import hashlib
import os
from functools import cache

from homr.transformer.configs import FilePaths

DEFAULT = "default"
FINETUNED_DIR = os.path.join(os.path.dirname(__file__), "finetuned")

# name -> sha256 per model file (FilePaths attribute)
TRANSFORMERS: dict[str, dict[str, str]] = {
    # TrOMR fine-tuned on BWV 248 stack pages (NBA/BGA/BGA2 training movements) and synthetic
    # staffs (training/ft, ft-real 62d6e2d, train_ft.py seed 0; PyTorch state h0.pth, sha256
    # 3f02bff2f0e611a9dadfdc926d5ed98d6a20f647bf36d640e6fc956ceac396d3)
    "h0": {
        "encoder_path": "5c501b0adb4a233250175f90afc0d8a59e6657879f01be6cb63f5a48ee5b9505",
        "decoder_path": "5a03d2ede3251e3226536a98cb590b6fd5febf5f977cbca142d71c4b644db25b",
        "encoder_path_fp16": "fb4e7f860a17da3ee0379e884f750c2959db0794138d1374663d5e831c1d359b",
        "decoder_path_fp16": "d2e31588b1b8306f7e17071b5e202e9339e26a42b8abb4ce857a6e2a93f1d9fc",
    },
    # N9 round A: 18 public-domain prints of BWV 248, trusted Requiem/Gloria staffs and LilyPond
    # staffs of music21-corpus music (training/ft, n9 d283ebc, seed 0; PyTorch state ha0.pth,
    # sha256 f8bd9d728176f682d0fc1996ce13ad699c157f1da5762d1f42f15587e53b41b0)
    "ha0": {
        "encoder_path": "cae95101ff6a19c390f4a2c489fae3fc6a0cda5e18681e7cd6909698f8cb1fbd",
        "decoder_path": "056af5842aa0e4c2b552fe8e3ff82f6c3ab2ef9408f83514365a504d4d047a12",
        "encoder_path_fp16": "888a14097e08de023aeb775542bfdeb33339d72d6e6a1aa0e74dd7ddb1d5bcb2",
        "decoder_path_fp16": "8894371fe5cf95c8a1d47467f1628230bd83e2d8582728e76087b70bce77d09a",
    },
}


def names() -> list[str]:
    return [DEFAULT, *TRANSFORMERS]


def needed(use_gpu: bool, coreml_encoder: bool) -> list[str]:
    """The model files a run loads, as Encoder and get_decoder choose them."""
    if use_gpu:
        return ["encoder_path_fp16", "decoder_path_fp16"]
    if coreml_encoder:
        # the fp32 encoder if the CoreML session cannot be created
        return ["encoder_path_fp16", "encoder_path", "decoder_path"]
    return ["encoder_path", "decoder_path"]


@cache
def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def use(filepaths: FilePaths, name: str, use_gpu: bool, coreml_encoder: bool) -> None:
    """Points filepaths at the transformer `name` and checks the files a run with these
    settings loads. DEFAULT leaves the shipped weights as they are."""
    if name == DEFAULT:
        return
    if name not in TRANSFORMERS:
        raise ValueError(f"Unknown transformer {name!r}, known: {', '.join(names())}")
    folder = os.path.join(FINETUNED_DIR, name)
    for attribute in TRANSFORMERS[name]:
        shipped = getattr(filepaths, attribute)
        setattr(filepaths, attribute, os.path.join(folder, os.path.basename(shipped)))
    for attribute in needed(use_gpu, coreml_encoder):
        path = getattr(filepaths, attribute)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Transformer {name}: {path} is missing (its weights are not in git, "
                "see homr/transformer/weights.py)"
            )
        expected = TRANSFORMERS[name][attribute]
        found = _sha256(path)
        if found != expected:
            raise ValueError(
                f"Transformer {name}: {path} has sha256 {found}, expected {expected}"
            )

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
    # N10 round B, seed 0: from ha0 (L2-SP anchor ha0) on 4,993 staffs: 1,728 of 18 BWV 248 prints, 1,721
    # of other real prints (Haydn Schöpfung: Peters and Breitkopf scores, first-edition parts, No. 1;
    # Requiem AMA, Gloria), 1,544 LilyPond staffs; 1,232 of them as phone-photo variants of the whole
    # page (training/ft/photo_filter.py, mix_b.py e2165d7). PyTorch state hb0.pth, sha256
    # 39ba88b6562952b01f22c3daaa7e05afa7881e4c986a4623cd033744c6eca8b9
    "hb0": {
        "encoder_path": "bb0281d3b3ff575452993433a7a9e894dcb818e0980b704c1b0ac04ef88a65d7",
        "decoder_path": "25dd14fa7164a8e0bf258db299c27627e12cc31450348813e23be7592a25be37",
        "encoder_path_fp16": "b85a2e6fb7fb4993359af7ebafc2a11d950f8659037ee62225e48dfdcbca331a",
        "decoder_path_fp16": "bf1c32dd5f6bca87c2f53d548f2cb9155029ffb9a20ace8d1c14ce45a11836d7",
    },
    # N10 round B, seed 1 (as hb0). PyTorch state hb1.pth, sha256
    # 2bc86b49cce666187bc0bcdfb76edd5f4e33cf493486c40f5b17a40398764690
    "hb1": {
        "encoder_path": "0293cd853e99d310e676fba8bddc55adf7d6b0b7be88f834714d98347e20d4d2",
        "decoder_path": "0b6577062460a6b6c00ef5d3a2489d8e55448c302d834c30797bd5015f487f94",
        "encoder_path_fp16": "1d292ac21722fcc0b24787a71fb46c4c274761297a334b5dadcd4bf15a8d561c",
        "decoder_path_fp16": "42d9176a8040979dc5b3495ffe0940de764a507daa6a6be6cec13c6e9a97d6e6",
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

# ruff: noqa: S101
"""
Page 60 of Haydn's Schöpfung, full score, Leipzig: C.F. Peters, ca. 1882 (IMSLP #834036, public
domain). homr reads the tenor's C4 clef as C3, so all its notes are a third too high. The tenor
is the 14th of 16 printed staffs and the 11th of the 13 voices homr finds.

Needs the weights (homr --init --clef-key-model) and is skipped without them.
"""

import os
import shutil
from pathlib import Path

import pytest

from homr import clef_key_model, number_recognition, staff_relations
from homr.main import ProcessingConfig, read_page
from homr.segmentation.config import segnet_path_onnx
from homr.transformer.configs import default_config
from homr.transformer.vocabulary import EncodedSymbol

DATA = Path(__file__).parent / "data"
PAGE = DATA / "schoepfung-peters-p060.png"
TENOR = 10
WEIGHTS = [
    segnet_path_onnx,
    default_config.filepaths.encoder_path,
    default_config.filepaths.decoder_path,
    staff_relations.model_path,
    staff_relations.horizontal_model_path,
    number_recognition.model_path,
    clef_key_model.model_path,
]


def _first_bar(symbols: list[EncodedSymbol]) -> list[str]:
    pitches = []
    for symbol in symbols:
        if "barline" in symbol.rhythm:
            break
        if symbol.rhythm.startswith("note"):
            pitches.append(symbol.pitch)
    return pitches


@pytest.mark.skipif(
    not all(os.path.exists(w) for w in WEIGHTS), reason="needs homr --init --clef-key-model"
)
def test_the_tenor_clef_and_its_notes_are_read_with_the_model(tmp_path: Path) -> None:
    page = tmp_path / PAGE.name
    shutil.copy(PAGE, page)
    config = ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        transformer_use_gpu=False,
        segnet_use_gpu=False,
        coreml_encoder=False,
        title_detection=False,
        use_clef_key_model=True,
    )
    voices, _ = read_page(str(page), config)
    tenor = voices[TENOR]
    assert next(s.rhythm for s in tenor if s.rhythm.startswith("clef")) == "clef_C4"
    assert _first_bar(tenor) == ["D4", "B3", "G3", "E4", "E4", "E4"]

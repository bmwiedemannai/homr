import numpy as np

from homr.transformer.decoder_inference import _entropy, _margin, certainty


def _logits(values: list[float], dtype: type = np.float32) -> np.ndarray:  # type: ignore[type-arg]
    return np.array([[values]], dtype=dtype)


def test_margin_and_entropy_of_a_clear_choice() -> None:
    sure = _logits([10.0, 0.0, 0.0, 0.0])
    assert _margin(sure) == 1.0
    assert _entropy(sure) == 0.001


def test_margin_and_entropy_without_preference() -> None:
    flat = _logits([1.0, 1.0, 1.0, 1.0])
    assert _margin(flat) == 0.0
    assert _entropy(flat) == 1.0


def test_two_close_candidates() -> None:
    close = _logits([2.0, 1.9, -5.0, -5.0])
    assert 0.0 < _margin(close) < 0.1
    assert 0.4 < _entropy(close) < 0.6


def test_certainty_keys_and_precision_independence() -> None:
    values = [3.0, 2.5, 0.1, -1.0]
    a = certainty(*(_logits(values) for _ in range(4)))
    b = certainty(*(_logits(values, np.float16) for _ in range(4)))
    assert list(a) == ["pr", "pp", "mr", "mp", "er", "ep", "pl", "ml", "ps", "ms"]
    assert a["pr"] == a["pp"] == a["pl"] == a["ps"]
    assert a["mr"] == round(a["pr"] - sorted(np.exp(values) / np.exp(values).sum())[-2], 3)
    for key in a:  # the same logits in fp16 differ only by the rounding of the inputs
        assert abs(a[key] - b[key]) <= 0.002

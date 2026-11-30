from typing import Any

from homr.model import Staff
from homr.transformer.configs import Config
from homr.transformer.staff2score import Staff2Score
from homr.transformer.vocabulary import EncodedSymbol, is_upper_or_has_no_position
from homr.type_definitions import NDArray

inference: Staff2Score | None = None


def parse_staff_tromr(
    staff: Staff,
    staff_image: NDArray,
    config: Config,
    prefix: dict[str, str] | None = None,
) -> list[EncodedSymbol]:
    return predict_best(staff_image, staff=staff, config=config, prefix=prefix)


def predict_best(
    org_image: NDArray,
    staff: Staff,
    config: Config,
    prefix: dict[str, str] | None = None,
) -> list[EncodedSymbol]:
    """Reads one staff. prefix: see ScoreDecoder.generate; a grand staff gets only its
    key and time signature forced (it has two clefs). With config.alternatives > 0
    the decoder's alternatives of this staff are left in config.last_alternatives."""
    global inference  # noqa: PLW0603
    if inference is None:
        inference = Staff2Score(config)

    if prefix and staff.is_grandstaff:
        prefix = {k: v for k, v in prefix.items() if k != "clef"}
    alternatives = getattr(config, "alternatives", 0)
    result = inference.predict(
        org_image,
        prefix=prefix or None,
        alternatives=alternatives,
        alternative_margin=getattr(config, "alternative_margin", 0.5),
        grandstaff=staff.is_grandstaff,
    )
    alts: list[dict[str, Any]] = list(inference.decoder.last_alternatives) if alternatives else []
    if not staff.is_grandstaff:
        keep = [r for r in result if is_upper_or_has_no_position(r.position)]
        if alts and len(keep) != len(result):
            # indices refer to the decoder's sequence; drop the lower positions there too
            alts = []
        result = keep
    config.last_alternatives = alts  # type: ignore[attr-defined]
    return result

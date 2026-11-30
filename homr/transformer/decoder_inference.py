from typing import Any

import numpy as np
import onnxruntime as ort

from homr.onnx_providers import CPU_PROVIDERS, gpu_providers
from homr.simple_logging import eprint
from homr.transformer.configs import Config
from homr.transformer.vocabulary import EncodedSymbol, nonote
from homr.type_definitions import NDArray



def _softmax(logits: np.ndarray) -> np.ndarray:  # type: ignore[type-arg]
    """Probabilities of the last step, in float64 so that fp16 and fp32 models are
    treated alike."""
    last = logits[0, -1, :].astype(np.float64)
    weights = np.exp(last - last.max())
    return weights / weights.sum()  # type: ignore[no-any-return]


def _probability_of_choice(logits: np.ndarray) -> float:  # type: ignore[type-arg]
    """The probability greedy decoding gave the token it chose (softmax of the last step)."""
    return round(float(_softmax(logits).max()), 3)


def _margin(logits: np.ndarray) -> float:  # type: ignore[type-arg]
    """How far the chosen token was ahead of the next best: p(first) - p(second)."""
    p = np.sort(_softmax(logits))
    return round(float(p[-1] - p[-2]), 3) if len(p) > 1 else 1.0


def _entropy(logits: np.ndarray) -> float:  # type: ignore[type-arg]
    """Entropy of the step's distribution divided by its maximum, log(vocabulary size):
    0 = all on one token, 1 = no preference at all."""
    p = _softmax(logits)
    if len(p) < 2:  # noqa: PLR2004
        return 0.0
    nz = p[p > 0]
    return round(float(-(nz * np.log(nz)).sum() / np.log(len(p))) + 0.0, 3)


def certainty(rhythm: np.ndarray, pitch: np.ndarray, lift: np.ndarray,  # type: ignore[type-arg]
              position: np.ndarray) -> dict[str, float]:  # type: ignore[type-arg]
    """What the decoder's own distributions say about one symbol (see homr/self_check.py).
    pr/pp: probability of the chosen rhythm/pitch; mr/mp: its margin to the second best;
    er/ep: normalized entropy; pl/ml: probability and margin of the accidental (lift);
    ps/ms: the same for the staff (position) the symbol was put on."""
    return {
        "pr": _probability_of_choice(rhythm),
        "pp": _probability_of_choice(pitch),
        "mr": _margin(rhythm),
        "mp": _margin(pitch),
        "er": _entropy(rhythm),
        "ep": _entropy(pitch),
        "pl": _probability_of_choice(lift),
        "ml": _margin(lift),
        "ps": _probability_of_choice(position),
        "ms": _margin(position),
    }


# Alternatives (ScoreDecoder.generate(alternatives=...)): a step is a branch point if the
# margin between the first and second choice of its rhythm, pitch or accidental is below
# this; a branch is decoded to the end of its bar, at most this many symbols.
ALT_MARGIN = 0.5
ALT_MAX_SYMBOLS = 64
_BAR_ENDS = ("barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd",
             "repeatEndStart")


def _ends_bar(rhythm: str) -> bool:
    return rhythm in _BAR_ENDS


def _logp(logits: np.ndarray, token: int) -> float:  # type: ignore[type-arg]
    return float(np.log(max(_softmax(logits)[token], 1e-12)))


def _second(logits: np.ndarray, allowed: Any = None) -> tuple[int, float] | None:  # type: ignore[type-arg]
    """The second best token (among `allowed` ids, if given) and the margin of the best
    over it."""
    p = _softmax(logits)
    order = [int(i) for i in np.argsort(-p, kind="stable")]
    if allowed is not None:
        order = [i for i in order if allowed(i)]
    if len(order) < 2:  # noqa: PLR2004
        return None
    return order[1], float(p[order[0]] - p[order[1]])


def _branch_point(
    symbol: EncodedSymbol, rhythm: np.ndarray, pitch: np.ndarray, lift: np.ndarray,  # type: ignore[type-arg]
    config: Config,
    limit: float = ALT_MARGIN,
) -> tuple[float, str, int] | None:
    """(margin, head, second best token) of the least sure head of a note, if
    that margin is below `limit`. The second best rhythm is taken among the tokens
    of the same kind (note or rest with a position), pitch and accidental among the
    real ones."""
    if not symbol.rhythm.startswith("note"):
        return None
    inv_r = {v: k for k, v in config.rhythm_vocab.items()}
    inv_p = {v: k for k, v in config.pitch_vocab.items()}
    inv_l = {v: k for k, v in config.lift_vocab.items()}
    options = []
    r = _second(rhythm, lambda i: inv_r[i].startswith(("note", "rest")))
    if r is not None:
        options.append((r[1], "rhythm", r[0]))
    if symbol.rhythm.startswith("note"):
        q = _second(pitch, lambda i: inv_p[i] not in (nonote, "PAD", "BOS", "EOS", "_"))
        if q is not None:
            options.append((q[1], "pitch", q[0]))
        lt = _second(lift, lambda i: inv_l[i] not in (nonote, "PAD", "BOS", "EOS"))
        if lt is not None:
            options.append((lt[1], "lift", lt[0]))
    if not options:
        return None
    margin, head, token = min(options, key=lambda o: (o[0], o[1]))
    if margin >= limit:
        return None
    return round(margin, 3), head, token


def _make_symbol(decoder: "ScoreDecoder", rhythm: int, pitch: int, lift: int, position: int,
                 articulation: int, slur: int) -> EncodedSymbol:
    return EncodedSymbol(
        rhythm=decoder.inv_rhythm_vocab[rhythm],
        pitch=decoder.inv_pitch_vocab[pitch],
        lift=decoder.inv_lift_vocab[lift],
        articulation=decoder.inv_articulation_vocab[articulation],
        slur=decoder.inv_slur_vocab[slur],
        position=decoder.inv_position_vocab[position],
    )


class _Prefix:
    """Replaces or puts in the clef, key and time signature a staff starts with, see
    ScoreDecoder.generate."""

    def __init__(self, prefix: dict[str, str], config: Config, put_in: bool = True) -> None:
        self.config = config
        # "put_in": "no" in the prefix: only replace what the decoder chose, never add
        self.put_in = put_in and prefix.get("put_in", "yes") != "no"
        self.want = {k: config.rhythm_vocab[v] for k, v in prefix.items()
                     if k in ("clef", "key", "time") and v in config.rhythm_vocab}
        self.done: set[str] = set()
        self.active = True
        self.inv = {v: k for k, v in config.rhythm_vocab.items()}

    @staticmethod
    def kind(token: str) -> str | None:
        for kind, start in (("clef", "clef"), ("key", "keySignature"), ("time", "timeSignature")):
            if token.startswith(start):
                return kind
        return None

    def _tokens(self, kind: str, put_in: bool, position: int | None) -> tuple[Any, ...]:
        cfg = self.config
        if kind == "clef":
            pitch, lift = cfg.pitch_vocab["_"], cfg.lift_vocab["_"]
            pos = cfg.position_vocab["upper"] if put_in or position is None else position
        else:
            pitch, lift = cfg.pitch_vocab[nonote], cfg.lift_vocab[nonote]
            pos = cfg.position_vocab[nonote]
        return (np.array([[self.want[kind]]]), np.array([[pitch]]), np.array([[lift]]),
                np.array([[pos]]))

    def choose(self, rhythm: int, logits: np.ndarray) -> tuple[Any, float, bool] | None:  # type: ignore[type-arg]
        """None to keep the decoder's choice, else ((rhythm, pitch, lift, position)
        samples, probability of the forced token, put in?)."""
        if not self.active:
            return None
        token = self.inv[rhythm]
        if token == "chord":  # joins the clefs of a grand staff: still the prefix
            return None
        kind = self.kind(token)
        p = _softmax(logits)
        if kind is not None:
            self.done.add(kind)
            if kind in self.want and rhythm != self.want[kind]:
                return self._tokens(kind, False, None), round(float(p[self.want[kind]]), 3), False
            return None
        # the first symbol after the prefix: put in what is missing, clef first
        if rhythm != self.config.eos_token and self.put_in:
            for missing in ("clef", "key"):
                if missing in self.want and missing not in self.done:
                    if missing == "key" and self.inv[self.want["key"]] == "keySignature_0":
                        continue
                    self.done.add(missing)
                    return (self._tokens(missing, True, None),
                            round(float(p[self.want[missing]]), 3), True)
        self.active = False
        return None


class ScoreDecoder:
    def __init__(
        self,
        transformer: ort.InferenceSession,
        fp16: bool,
        use_gpu: bool,
        config: Config,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.config = config
        self.net = transformer
        self.io_binding = self.net.io_binding()
        self.max_seq_len = config.max_seq_len
        self.eos_token = config.eos_token

        self.inv_rhythm_vocab = {v: k for k, v in config.rhythm_vocab.items()}
        self.inv_pitch_vocab = {v: k for k, v in config.pitch_vocab.items()}
        self.inv_lift_vocab = {v: k for k, v in config.lift_vocab.items()}
        self.inv_articulation_vocab = {v: k for k, v in config.articulation_vocab.items()}
        self.inv_slur_vocab = {v: k for k, v in config.slur_vocab.items()}
        self.inv_position_vocab = {v: k for k, v in config.position_vocab.items()}

        self.fp16 = fp16
        self.use_gpu = use_gpu
        self.device = "cuda" if use_gpu else "cpu"
        self.device_id = 0
        self.output_names = [
            "out_rhythms",
            "out_pitchs",
            "out_lifts",
            "out_positions",
            "out_articulations",
            "out_slurs",
            "attention",
        ]

    def _step(
        self,
        tokens: tuple[NDArray, NDArray, NDArray, NDArray, NDArray],
        context: NDArray,
        step: int,
        cache: list[Any],
        kv_input_names: list[str],
        output_names: list[str],
    ) -> list[Any]:
        """One decoder step: the last token of every stream in, the outputs of all heads,
        the attention and the new cache out."""
        x_rhythm, x_pitch, x_lift, x_articulations, x_slurs = tokens
        self.io_binding.bind_cpu_input("rhythms", x_rhythm)
        self.io_binding.bind_cpu_input("pitchs", x_pitch)
        self.io_binding.bind_cpu_input("lifts", x_lift)
        self.io_binding.bind_cpu_input("articulations", x_articulations)
        self.io_binding.bind_cpu_input("slurs", x_slurs)
        self.io_binding.bind_cpu_input("context", context)
        self.io_binding.bind_cpu_input("cache_len", np.array([step], dtype=np.int64))
        for name, cache_val in zip(kv_input_names, cache, strict=True):
            self.io_binding.bind_ortvalue_input(name, cache_val)
        for name in output_names:
            self.io_binding.bind_output(name, self.device, self.device_id)
        self.net.run_with_iobinding(iobinding=self.io_binding)
        return self.io_binding.get_outputs()  # type: ignore[no-any-return]

    def generate(
        self,
        start_tokens: NDArray,
        nonote_tokens: NDArray,
        prefix: dict[str, str] | None = None,
        alternatives: int = 0,
        alternative_margin: float = ALT_MARGIN,
        grandstaff: bool = False,
        **kwargs: Any,
    ) -> list[EncodedSymbol]:
        """Greedy decoding of one staff.

        prefix: tokens the staff is known to start with, {"clef": "clef_C1",
        "key": "keySignature_2", "time": "timeSignature/4"} (any subset). Until the
        first symbol which is not a clef, key or time signature, a clef, key or time
        signature the decoder chooses is replaced by the given one, and a clef or key
        it leaves out is put in (not on a grand staff, whose two clefs are joined by
        a chord token); the notes are then decoded under them. A replaced
        or inserted symbol says so in its check: forced=1 and pf, the probability
        the decoder gave the forced token (0 if it was put in).

        alternatives: up to this many steps of the staff where the decoder was least
        sure (margin of rhythm, pitch or accidental below alternative_margin) are decoded a
        second time with the second best token, to the end of their bar; the
        results are in self.last_alternatives (see _alternative)."""
        num_dims = len(start_tokens.shape)

        if num_dims == 1:
            start_tokens = start_tokens[None, :]

        out_rhythm = start_tokens
        out_pitch = nonote_tokens
        out_lift = nonote_tokens
        out_articulations = nonote_tokens
        out_slurs = nonote_tokens
        cache, kv_input_names, kv_output_names = self.init_cache()
        output_names = self.output_names + kv_output_names
        context_full = kwargs["context"]
        context_reduced = kwargs["context"][:, :1]

        symbols: list[EncodedSymbol] = []
        forcing = _Prefix(prefix, self.config, put_in=not grandstaff) if prefix else None
        branch_points: list[tuple[float, int, str, dict[str, Any]]] = []
        greedy_logp: list[float] = []
        self.last_alternatives: list[dict[str, Any]] = []

        for step in range(self.max_seq_len):
            # after the first step we don't pass the full context into the decoder
            # x_transformers uses [:, :0] to split the context
            # which caused a Reshape error when loading the onnx model
            context = context_full if step == 0 else context_reduced
            outputs = self._step(
                (
                    out_rhythm[:, -1:],
                    out_pitch[:, -1:],
                    out_lift[:, -1:],
                    out_articulations[:, -1:],
                    out_slurs[:, -1:],
                ),
                context,
                step,
                cache,
                kv_input_names,
                output_names,
            )
            cache = outputs[7:]

            # Greedy decoding: pick the highest logit directly for each output
            rhythmsp = outputs[0].numpy()
            pitchsp = outputs[1].numpy()
            liftsp = outputs[2].numpy()
            positionsp = outputs[3].numpy()
            articulationsp = outputs[4].numpy()
            slursp = outputs[5].numpy()
            attention = outputs[6].numpy()

            rhythm_sample = np.array([[rhythmsp[:, -1, :].argmax()]])
            pitch_sample = np.array([[pitchsp[:, -1, :].argmax()]])
            lift_sample = np.array([[liftsp[:, -1, :].argmax()]])
            articulation_sample = np.array([[articulationsp[:, -1, :].argmax()]])
            slur_sample = np.array([[slursp[:, -1, :].argmax()]])
            position_sample = np.array([[positionsp[:, -1, :].argmax()]])

            forced = None
            if forcing is not None:
                forced = forcing.choose(int(rhythm_sample[0][0]), rhythmsp)
                if forced is not None:
                    rhythm_sample, pitch_sample, lift_sample, position_sample = forced[0]
                    articulation_sample = np.array([[self.config.articulation_vocab[nonote]]])
                    slur_sample = np.array([[self.config.slur_vocab[nonote]]])

            lift_token = detokenize(lift_sample, self.inv_lift_vocab)
            pitch_token = detokenize(pitch_sample, self.inv_pitch_vocab)
            rhythm_token = detokenize(rhythm_sample, self.inv_rhythm_vocab)
            articulation_token = detokenize(articulation_sample, self.inv_articulation_vocab)
            slur_token = detokenize(slur_sample, self.inv_slur_vocab)
            position_token = detokenize(position_sample, self.inv_position_vocab)

            if rhythm_sample[0][0] == self.eos_token:
                break

            symbol = EncodedSymbol(
                rhythm=rhythm_token[0],
                pitch=pitch_token[0],
                lift=lift_token[0],
                articulation=articulation_token[0],
                slur=slur_token[0],
                position=position_token[0],
                coordinates=attention,
            )
            symbol.check.update(certainty(rhythmsp, pitchsp, liftsp, positionsp))
            if forced is not None:
                symbol.check["forced"] = 1
                symbol.check["pf"] = forced[1]
            symbols.append(symbol)
            if alternatives > 0:
                greedy_logp.append(
                    _logp(rhythmsp, int(rhythm_sample[0][0]))
                    + _logp(pitchsp, int(pitch_sample[0][0]))
                    + _logp(liftsp, int(lift_sample[0][0]))
                )

            if alternatives > 0 and forced is None:
                point = _branch_point(
                    symbol, rhythmsp, pitchsp, liftsp, self.config, alternative_margin
                )
                if point is not None:
                    margin, head, token = point
                    branch_points.append(
                        (
                            margin,
                            len(symbols) - 1,
                            head,
                            {
                                "token": token,
                                "cache": [c.numpy() for c in cache],
                                "heads": (rhythmsp, pitchsp, liftsp, positionsp,
                                          articulationsp, slursp),
                                "history": (
                                    out_rhythm.copy(),
                                    out_pitch.copy(),
                                    out_lift.copy(),
                                    out_articulations.copy(),
                                    out_slurs.copy(),
                                ),
                            },
                        )
                    )
                    # keep only the least sure ones, the snapshots cost memory
                    branch_points.sort(key=lambda x: (x[0], x[1]))
                    del branch_points[alternatives:]

            out_lift = np.concatenate((out_lift, lift_sample), axis=-1)
            out_pitch = np.concatenate((out_pitch, pitch_sample), axis=-1)
            out_rhythm = np.concatenate((out_rhythm, rhythm_sample), axis=-1)
            out_articulations = np.concatenate((out_articulations, articulation_sample), axis=-1)
            out_slurs = np.concatenate((out_slurs, slur_sample), axis=-1)

        for margin, index, head, snap in sorted(branch_points, key=lambda x: x[1]):
            alt = self._alternative(
                symbols, greedy_logp, index, head, margin, snap, context_reduced,
                kv_input_names, output_names,
            )
            if alt is not None:
                self.last_alternatives.append(alt)
        return symbols

    def _alternative(  # noqa: PLR0913
        self,
        symbols: list[EncodedSymbol],
        greedy_logp: list[float],
        index: int,
        head: str,
        margin: float,
        snap: dict[str, Any],
        context: NDArray,
        kv_input_names: list[str],
        output_names: list[str],
    ) -> dict[str, Any] | None:
        """Decode the staff again from symbol `index` on, with the second best token
        of `head` there, until the bar ends. Returns
        {"index": first symbol of the bar, "step": index, "head", "margin",
         "symbols": the bar as decoded this way, "greedy": the bar as read,
         "logp", "logp_greedy": summed log probabilities of the chosen rhythm,
         pitch and accidental tokens of the bar's symbols from `index` on}."""
        rhythmsp, pitchsp, liftsp, positionsp, articulationsp, slursp = snap["heads"]
        cfg = self.config
        chosen = symbols[index]
        rhythm_id = cfg.rhythm_vocab[chosen.rhythm]
        pitch_id = cfg.pitch_vocab[chosen.pitch]
        lift_id = cfg.lift_vocab[chosen.lift]
        if head == "rhythm":
            rhythm_id = snap["token"]
        elif head == "pitch":
            pitch_id = snap["token"]
        else:
            lift_id = snap["token"]
        first = _make_symbol(
            self, rhythm_id, pitch_id, lift_id,
            cfg.position_vocab[chosen.position],
            cfg.articulation_vocab.get(chosen.articulation, 0),
            cfg.slur_vocab.get(chosen.slur, 0),
        )
        if not first.is_valid():
            return None
        logp = _logp(rhythmsp, rhythm_id) + _logp(pitchsp, pitch_id) + _logp(liftsp, lift_id)
        alt = [first]
        hist = list(snap["history"])
        ids = (rhythm_id, pitch_id, lift_id,
               cfg.articulation_vocab.get(chosen.articulation, 0),
               cfg.slur_vocab.get(chosen.slur, 0))
        hist = [np.concatenate((h, np.array([[t]])), axis=-1) for h, t in zip(hist, ids, strict=True)]
        cache = [
            ort.OrtValue.ortvalue_from_numpy(c, self.device, self.device_id) for c in snap["cache"]
        ]
        step = index + 1
        ended = _ends_bar(first.rhythm)
        while not ended and step < self.max_seq_len and len(alt) < ALT_MAX_SYMBOLS:
            outputs = self._step(
                tuple(h[:, -1:] for h in hist),  # type: ignore[arg-type]
                context, step, cache, kv_input_names, output_names,
            )
            cache = outputs[7:]
            heads = [o.numpy() for o in outputs[:6]]
            picks = [int(h[:, -1, :].argmax()) for h in heads]
            if picks[0] == self.eos_token:
                break
            sym = _make_symbol(self, picks[0], picks[1], picks[2], picks[3], picks[4], picks[5])
            if _ends_bar(sym.rhythm):
                break
            logp += _logp(heads[0], picks[0]) + _logp(heads[1], picks[1]) + _logp(heads[2], picks[2])
            alt.append(sym)
            order = (picks[0], picks[1], picks[2], picks[4], picks[5])
            hist = [np.concatenate((h, np.array([[t]])), axis=-1) for h, t in zip(hist, order, strict=True)]
            step += 1
        start = index
        while start > 0 and not _ends_bar(symbols[start - 1].rhythm):
            start -= 1
        end = index
        while end < len(symbols) and not _ends_bar(symbols[end].rhythm):
            end += 1
        greedy = symbols[start:end]
        logp_greedy = sum(greedy_logp[index:end])
        return {
            "index": start,
            "step": index,
            "head": head,
            "margin": margin,
            "symbols": symbols[start:index] + alt,
            "greedy": greedy,
            "logp": round(logp, 3),
            "logp_greedy": round(logp_greedy, 3),
        }

    def init_cache(self, cache_len: int = 0) -> tuple[list[NDArray], list[str], list[str]]:
        cache = []
        input_names = []
        output_names = []
        heads = self.config.decoder_heads
        head_dim = self.config.decoder_dim // heads
        for i in range(self.config.decoder_depth * 4):
            if self.fp16:  # the cache needs to be fp16 as well
                cache.append(
                    ort.OrtValue.ortvalue_from_numpy(
                        np.zeros((1, heads, cache_len, head_dim), dtype=np.float16),
                        self.device,
                        self.device_id,
                    )
                )
            else:
                cache.append(
                    ort.OrtValue.ortvalue_from_numpy(
                        np.zeros((1, heads, cache_len, head_dim), dtype=np.float32),
                        self.device,
                        self.device_id,
                    )
                )
            input_names.append(f"cache_in{i}")
            output_names.append(f"cache_out{i}")
        return cache, input_names, output_names


def detokenize(tokens: NDArray, vocab: dict[int, str]) -> list[str]:
    toks = [vocab[tok.item()] for tok in tokens]
    toks = [t for t in toks if t not in ("[BOS]", "[EOS]", "[PAD]")]
    return toks


def get_decoder(config: Config) -> ScoreDecoder:
    """
    Returns Tromr's Decoder
    """
    use_gpu = False
    if config.use_gpu_inference:
        try:
            providers, device = gpu_providers()
            onnx_transformer = ort.InferenceSession(
                config.filepaths.decoder_path_fp16, providers=providers
            )
            fp16 = True
            # Sometimes Ort falls automatically back to the CPU EP
            # if so we get an error due to the device selection in init_cache().
            # CoreML binds IO on the CPU (device == "cpu") even when the GPU/ANE runs the
            # compute, so we only flip use_gpu on when CUDA/ROCm device memory is in play.
            active = onnx_transformer.get_providers()
            if device == "cuda":
                for active_provider in active:
                    if active_provider in {"CUDAExecutionProvider", "ROCMExecutionProvider"}:
                        use_gpu = True
                        break
                if not use_gpu:
                    eprint(
                        "Onnxruntime is not using GPU and therefore falling back to CPU. "
                        "This is slow."
                    )

        except Exception as ex:
            eprint(ex)
            eprint("Going on without GPU support")
            onnx_transformer = ort.InferenceSession(
                config.filepaths.decoder_path_fp16, providers=CPU_PROVIDERS
            )
            fp16 = True

    else:
        onnx_transformer = ort.InferenceSession(
            config.filepaths.decoder_path, providers=CPU_PROVIDERS
        )
        fp16 = False

    return ScoreDecoder(onnx_transformer, fp16, use_gpu, config=config)

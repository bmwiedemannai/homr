"""Fine-tune homr's TrOMR on real prints (+ synthetic staffs) from a rebuilt PyTorch state.

Index files hold "image,tokens,aux" lines (build_set.py); aux has one 0/1 per token line:
0 switches off the articulation and slur loss for that line's symbols (corrected bars and
synthetic staffs, whose labels do not know slurs/articulations). Each --data FILE:W takes
the file W times (fractional W: a fixed random share). Checkpoints every --save-steps
(resumable: rerun the same command); the best eval model and the last state are saved as
OUT/best.pth and OUT/last.pth (state dicts loadable into TrOMR).

usage: train_ft.py --init rebuilt.pth --data a.txt:2,b.txt:1 --val val.txt --out DIR
                   [--seed 0] [--epochs 4] [--lr 1e-5] [--batch 8] [--accum 4]
                   [--sampling 0.7] [--workers 4] [--save-steps 200]
"""
import argparse
import glob
import os
import random
import sys

import numpy as np
import timm
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
_create = timm.create_model
timm.create_model = lambda *a, **k: _create(*a, **{**k, "pretrained": False})

from transformers import TrainingArguments  # noqa: E402

from homr.transformer.configs import Config, default_config  # noqa: E402
from training.architecture.transformer.tromr_arch import TrOMR  # noqa: E402
from training.transformer.data_loader import DataLoader, label_names  # noqa: E402
from training.transformer.distribute import Distribute  # noqa: E402
from training.transformer.metrics import HomrTrainer  # noqa: E402
from training.transformer.training_vocabulary import read_tokens  # noqa: E402


class AuxDataLoader(DataLoader):
    def _add_mask_steps(self, corpus_list):
        out = []
        for entry in corpus_list:
            image, tokens, aux = entry.strip().split(",")
            out.append({"image": image, "tokens": tokens, "aux": aux})
        return out

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        entry = self.corpus_list[idx]
        flags = open(entry["aux"]).read().strip()
        lines = [x for x in open(entry["tokens"]).read().splitlines()]
        per_symbol = [True]  # BOS
        for ln, f in zip(lines, flags):
            n = len(ln.split("&"))
            per_symbol += [f == "1"] * (2 * n - 1)
        per_symbol.append(True)  # EOS
        L = default_config.max_seq_len
        per_symbol = (per_symbol + [True] * L)[:L]
        item["auxmask"] = torch.tensor(per_symbol, dtype=torch.bool)
        return item


class FTModel(TrOMR):
    """TrOMR whose articulation/slur targets are ignored where auxmask is False."""

    def forward(self, inputs, rhythms, pitchs, lifts, articulations, slurs, positions, mask,
                sampling_prob=1.0, auxmask=None, **kwargs):
        dec = self.decoder
        if auxmask is None:
            return super().forward(inputs, rhythms, pitchs, lifts, articulations, slurs, positions,
                                   mask, sampling_prob, **kwargs)
        aux = auxmask[:, 1:]
        calls = [0]
        orig_mask = type(dec)._mask_padding_tokens
        orig_ce = type(dec).cross_entropy

        def masked(target, m):
            calls[0] += 1
            t = orig_mask(dec, target, m)
            if calls[0] in (4, 5):  # articulationso, slurso (order of ScoreDecoder.forward)
                t = t.masked_fill(~aux[:, :t.shape[1]], dec.ignore_index)
            return t

        def ce(logits, target, label_smoothing=0.0, weights=None):
            if bool((target == dec.ignore_index).all()):
                return logits.sum() * 0.0  # all ignored: no loss, no NaN
            return orig_ce(dec, logits, target, label_smoothing=label_smoothing, weights=weights)

        dec._mask_padding_tokens = masked
        dec.cross_entropy = ce
        try:
            return super().forward(inputs, rhythms, pitchs, lifts, articulations, slurs, positions,
                                   mask, sampling_prob, **kwargs)
        finally:
            del dec._mask_padding_tokens
            del dec.cross_entropy


def filter_samples(lines):
    keep = []
    for e in lines:
        _img, tok, _aux = e.split(",")
        toks = read_tokens(tok)
        if len(toks) <= default_config.max_seq_len - 2:
            keep.append(e)
    return keep


def load_mix(spec, seed):
    rng = random.Random(seed)
    out = []
    for part in spec.split(","):
        f, _, w = part.partition(":")
        w = float(w or 1)
        lines = [x.strip() for x in open(f) if x.strip()]
        whole = int(w)
        out += lines * whole
        frac = w - whole
        if frac > 0:
            out += rng.sample(lines, int(len(lines) * frac))
        print(f"{f}: {len(lines)} x {w}", flush=True)
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--sampling", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--no-bf16", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg = Config()
    # constant scheduled sampling (the shipped model ended its training near 0.4)
    cfg.scheduled_sampling_start_prob = a.sampling
    cfg.scheduled_sampling_end_prob = a.sampling
    train = filter_samples(load_mix(a.data, a.seed))
    val = filter_samples([x.strip() for x in open(a.val) if x.strip()])
    print(f"train {len(train)} samples, val {len(val)}", flush=True)
    model = FTModel(cfg)
    st = torch.load(a.init, map_location="cpu", weights_only=False)
    st = st.get("state", st)
    print(model.load_state_dict(st, strict=False), flush=True)
    steps_per_epoch = max(1, len(train) // (a.batch * a.accum))
    args = TrainingArguments(
        a.out,
        eval_strategy="steps",
        eval_steps=a.save_steps,
        save_strategy="steps",
        save_steps=a.save_steps,
        save_total_limit=2,
        learning_rate=a.lr,
        optim="adamw_torch",
        gradient_accumulation_steps=a.accum,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch // 2,
        num_train_epochs=a.epochs,
        weight_decay=0.05,
        warmup_steps=min(100, steps_per_epoch // 2),
        lr_scheduler_type="cosine",
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        report_to=[],
        logging_steps=20,
        label_names=label_names,
        bf16=not a.no_bf16,
        max_steps=a.max_steps,
        use_cpu=a.no_bf16 and not torch.cuda.is_available(),
        dataloader_pin_memory=True,
        dataloader_num_workers=a.workers,
        seed=a.seed,
        data_seed=a.seed,
        remove_unused_columns=False,
    )
    trainer = HomrTrainer(model, args, train_dataset=AuxDataLoader(train, cfg),
                          eval_dataset=AuxDataLoader(val, cfg, is_validation=True),
                          distribute=Distribute())
    resume = bool(glob.glob(os.path.join(a.out, "checkpoint-*")))
    trainer.train(resume_from_checkpoint=resume or None)
    torch.save(model.state_dict(), os.path.join(a.out, "best.pth"))
    with open(os.path.join(a.out, "done"), "w") as f:
        f.write(f"best {trainer.state.best_metric} at {trainer.state.best_model_checkpoint}\n")
    print("saved", os.path.join(a.out, "best.pth"), trainer.state.best_metric, flush=True)


if __name__ == "__main__":
    main()

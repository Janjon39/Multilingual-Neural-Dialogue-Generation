"""Glue code shared by the model notebooks: loading data, train-or-load, generation, scoring."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import torch

from .data import PROCESSED_DIR, ROOT
from .decoding import beam_search, greedy_or_sample
from .metrics import evaluate_by_language
from .tokenizer import SubwordTokenizer
from .training import DialogueDataset, TrainConfig, evaluate_loss, make_loader, set_seed, train_model

CKPT_DIR = ROOT / "outputs" / "checkpoints"
RUNS_DIR = ROOT / "outputs" / "runs"
GEN_DIR = ROOT / "outputs" / "generations"
TOKENIZER_FILE = ROOT / "outputs" / "tokenizer" / "spm_joint16k.model"

MAX_SRC, MAX_TGT = 128, 48

# The decoding strategies compared for every model.
STRATEGIES = {
    "greedy": dict(kind="greedy"),
    "beam5": dict(kind="beam", beam_size=5, length_penalty=1.0, no_repeat_ngram=3),
    "nucleus": dict(kind="sample", top_p=0.9, temperature=0.8, no_repeat_ngram=3),
}


def load_splits():
    return {s: pd.read_parquet(PROCESSED_DIR / f"{s}.parquet")
            for s in ["train", "valid", "test", "test_eval_subset"]}


def load_tokenizer():
    return SubwordTokenizer(TOKENIZER_FILE)


def build_loaders(splits, tok, batch_size=64):
    ds = {s: DialogueDataset(splits[s], tok, MAX_SRC, MAX_TGT) for s in ["train", "valid", "test"]}
    return {s: make_loader(d, batch_size, tok.pad_id, shuffle=(s == "train")) for s, d in ds.items()}


def train_or_load(name: str, make_model, loaders, cfg: TrainConfig, tok, device, retrain=False):
    """Train a model unless a finished run with this name already exists.

    Returns (model with the best weights loaded, history dict, seconds of training).
    The notebooks call this so that re-running a notebook does not retrain for an hour.
    """
    ckpt_dir, run_dir = CKPT_DIR / name, RUNS_DIR / name
    done_flag = run_dir / "done.json"
    model = make_model()
    if retrain or not done_flag.exists():
        set_seed(42)
        model = make_model()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"training {name}: {n_params / 1e6:.2f}M parameters")
        t0 = time.time()
        train_model(model, loaders["train"], loaders["valid"], cfg, tok.pad_id, ckpt_dir, device)
        run_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "history.json").replace(run_dir / "history.json")
        done_flag.write_text(json.dumps({"train_seconds": time.time() - t0, "params": n_params}))
    state = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    model.to(device).eval()
    hist = json.loads((run_dir / "history.json").read_text())
    info = json.loads(done_flag.read_text())
    return model, hist, info


@torch.no_grad()
def generate(model, tok, histories, strategy: dict, device, batch_size=64, max_len=MAX_TGT, seed=0):
    """Generate one reply per dialogue history with the given decoding strategy."""
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(histories), batch_size):
        batch = [tok.encode_history(h, MAX_SRC) for h in histories[i:i + batch_size]]
        S = max(map(len, batch))
        src = torch.full((len(batch), S), tok.pad_id, dtype=torch.long)
        for j, s in enumerate(batch):
            src[j, : len(s)] = torch.tensor(s)
        src = src.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if strategy["kind"] == "beam":
                ids = beam_search(model, src, tok.bos_id, tok.eos_id, beam_size=strategy["beam_size"],
                                  max_len=max_len, length_penalty=strategy["length_penalty"],
                                  no_repeat_ngram=strategy.get("no_repeat_ngram", 0))
            else:
                ids = greedy_or_sample(model, src, tok.bos_id, tok.eos_id, max_len=max_len,
                                       do_sample=strategy["kind"] == "sample",
                                       temperature=strategy.get("temperature", 1.0),
                                       top_k=strategy.get("top_k", 0), top_p=strategy.get("top_p", 1.0),
                                       no_repeat_ngram=strategy.get("no_repeat_ngram", 0))
        out += [tok.decode(x) for x in ids]
    return out


def generate_and_score(model_name: str, gen_fn, eval_df: pd.DataFrame, strategies=STRATEGIES,
                       regenerate=False) -> pd.DataFrame:
    """Run every decoding strategy on the evaluation subset, save the generations and the metrics.

    gen_fn(histories, strategy) -> list[str]
    Returns a tidy table: one row per (strategy, language) with all metrics.
    """
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for sname, strat in strategies.items():
        path = GEN_DIR / f"{model_name}__{sname}.parquet"
        if regenerate or not path.exists():
            t0 = time.time()
            df = eval_df.copy()
            df["hyp"] = gen_fn(df["history"].tolist(), strat)
            df["gen_seconds"] = time.time() - t0
            df.to_parquet(path)
        df = pd.read_parquet(path)
        df["history"] = df["history"].map(list)
        scores = evaluate_by_language(df)
        for lang, m in scores.items():
            rows.append({"model": model_name, "strategy": sname, "lang": lang, **m,
                         "gen_seconds": float(df["gen_seconds"].iloc[0])})
    res = pd.DataFrame(rows)
    res.to_csv(GEN_DIR / f"{model_name}__metrics.csv", index=False)
    return res


def test_loss(model, loaders, tok, device):
    loss, ppl = evaluate_loss(model, loaders["test"], tok.pad_id, device)
    return {"test_loss": loss, "test_ppl": ppl}


def per_language_test_loss(model, splits, tok, device, batch_size=64):
    out = {}
    for lang, part in splits["test"].groupby("lang"):
        dl = make_loader(DialogueDataset(part, tok, MAX_SRC, MAX_TGT), batch_size, tok.pad_id, shuffle=False)
        loss, ppl = evaluate_loss(model, dl, tok.pad_id, device)
        out[lang] = {"test_loss": loss, "test_ppl": ppl}
    return out

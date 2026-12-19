"""Dataset, batching and a generic training loop for the from-scratch models."""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

class DialogueDataset(Dataset):
    """Pre-tokenises every (history, response) pair once."""

    def __init__(self, df, tokenizer, max_src: int = 128, max_tgt: int = 48):
        self.src = [tokenizer.encode_history(h, max_src) for h in df["history"]]
        self.tgt = [tokenizer.encode_response(r, max_tgt) for r in df["response"]]
        self.lang = df["lang"].tolist()

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return self.src[i], self.tgt[i]


class BucketSampler(Sampler):
    """Group examples of similar length into the same batch.

    Padding a 10-token example to the length of a 120-token one wastes compute;
    sorting inside large random chunks keeps batches tight while still shuffling.
    """

    def __init__(self, lengths, batch_size: int, shuffle: bool = True, chunk: int = 100):
        self.lengths, self.bs, self.shuffle, self.chunk = lengths, batch_size, shuffle, chunk

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            random.shuffle(idx)
        size = self.bs * self.chunk
        batches = []
        for i in range(0, len(idx), size):
            part = sorted(idx[i:i + size], key=lambda j: self.lengths[j])
            batches += [part[k:k + self.bs] for k in range(0, len(part), self.bs)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.lengths) / self.bs)


def make_collate(pad_id: int):
    def collate(batch):
        srcs, tgts = zip(*batch)
        S, T = max(map(len, srcs)), max(map(len, tgts))
        src = torch.full((len(batch), S), pad_id, dtype=torch.long)
        tgt = torch.full((len(batch), T), pad_id, dtype=torch.long)
        for i, (s, t) in enumerate(zip(srcs, tgts)):
            src[i, : len(s)] = torch.tensor(s)
            tgt[i, : len(t)] = torch.tensor(t)
        return src, tgt
    return collate


def make_loader(ds: DialogueDataset, batch_size: int, pad_id: int, shuffle: bool):
    lengths = [len(s) + len(t) for s, t in zip(ds.src, ds.tgt)]
    return DataLoader(ds, batch_sampler=BucketSampler(lengths, batch_size, shuffle),
                      collate_fn=make_collate(pad_id))


# --------------------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs: int = 20
    lr: float = 5e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    label_smoothing: float = 0.1
    clip_norm: float = 1.0
    patience: int = 3            # early stopping: epochs without val-loss improvement
    batch_size: int = 64
    amp: bool = True             # mixed precision (bf16) on GPU
    teacher_forcing: float = 1.0 # only used by the GRU
    extra: dict = field(default_factory=dict)


def warmup_cosine(step, warmup, total):
    """Linear warm-up then cosine decay to 10% of the peak learning rate."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def _forward(model, src, tgt, teacher_forcing):
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]   # shift: predict token t+1 from tokens <= t
    if teacher_forcing < 1.0:
        logits = model(src, tgt_in, teacher_forcing=teacher_forcing)
    else:
        logits = model(src, tgt_in)
    return logits, tgt_out


@torch.no_grad()
def evaluate_loss(model, loader, pad_id, device, amp=True):
    """Average token-level cross-entropy (no label smoothing) and perplexity."""
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=pad_id, reduction="sum")
    total, n_tok = 0.0, 0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            logits, tgt_out = _forward(model, src, tgt, 1.0)
        total += crit(logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1)).item()
        n_tok += tgt_out.ne(pad_id).sum().item()
    loss = total / n_tok
    return loss, math.exp(loss)


def train_model(model, train_loader, valid_loader, cfg: TrainConfig, pad_id: int, out_dir: Path,
                device, log_every: int = 200):
    """Train with AdamW, warm-up + cosine LR, label smoothing, grad clipping,
    early stopping on validation loss, and checkpointing of the best epoch."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.98))
    total_steps = cfg.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, cfg.warmup_steps, total_steps))
    crit = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=cfg.label_smoothing)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_ppl": [], "lr": [], "time_s": []}
    best, bad_epochs, step = float("inf"), 0, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, run_loss, run_n, ep_loss, ep_tok = time.time(), 0.0, 0, 0.0, 0
        for src, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda"):
                logits, tgt_out = _forward(model, src, tgt, cfg.teacher_forcing)
            loss = crit(logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)  # avoid exploding gradients
            opt.step()
            sched.step()
            step += 1
            # Log plain cross-entropy (without label smoothing) so the train curve is
            # directly comparable with the validation curve.
            with torch.no_grad():
                plain = nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                                    tgt_out.reshape(-1), ignore_index=pad_id).item()
            n = tgt_out.ne(pad_id).sum().item()
            run_loss += plain * n; run_n += n
            ep_loss += plain * n; ep_tok += n
            if step % log_every == 0:
                print(f"  step {step:6d}  train_loss {run_loss / run_n:.3f}  lr {sched.get_last_lr()[0]:.2e}")
                run_loss, run_n = 0.0, 0
        val_loss, val_ppl = evaluate_loss(model, valid_loader, pad_id, device, cfg.amp)
        dt = time.time() - t0
        for k, v in zip(history, [epoch, ep_loss / ep_tok, val_loss, val_ppl, sched.get_last_lr()[0], dt]):
            history[k].append(v)
        improved = val_loss < best - 1e-4
        print(f"epoch {epoch:2d} | train {ep_loss / ep_tok:.3f} | val {val_loss:.3f} (ppl {val_ppl:.1f})"
              f" | {dt:.0f}s {'*best*' if improved else ''}")
        with open(out_dir / "history.json", "w") as f:  # save before a possible early stop
            json.dump({"history": history, "config": asdict(cfg)}, f, indent=1)
        if improved:
            best, bad_epochs = val_loss, 0
            torch.save({"state_dict": model.state_dict(), "config": model.config, "epoch": epoch,
                        "val_loss": val_loss}, out_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"early stopping: no improvement for {cfg.patience} epochs")
                break
    return history

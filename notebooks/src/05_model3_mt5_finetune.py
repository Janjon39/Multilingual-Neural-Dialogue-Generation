# %% [markdown]
# # 05 · Model 3: fine-tuning a pretrained multilingual Transformer (mT5-small)
#
# ## Why a pretrained model?
#
# Models 1 and 2 start from random weights and learn English, Arabic **and** dialogue from ~61k examples.
# A pretrained model has already learned the languages from billions of words; fine-tuning only has to
# teach it the *task* (empathetic replies). This is **transfer learning**.
#
# ## Choosing the checkpoint
#
# The task needs an **encoder-decoder** (sequence-to-sequence) model that knows **English and Arabic**:
#
# | Candidate | Size | Languages | Verdict |
# |---|---|---|---|
# | **mT5-small** (Xue et al., 2021) | 300M | 101 incl. Arabic | ✅ multilingual, seq2seq, fits an 8 GB GPU |
# | mT5-base | 580M | 101 | too slow/large to fine-tune comfortably on 8 GB |
# | mBART-50 | 610M | 50 incl. Arabic | strong, but too large for our GPU |
# | AraT5 | 220M | Arabic (+ little English) | not multilingual enough |
# | T5 / Flan-T5 | 60M+ | mostly English | no real Arabic |
#
# ## What mT5 is
#
# - Same encoder-decoder design as model 2 (with relative position biases instead of sinusoids, gated-GELU
#   feed-forward and RMSNorm), 8 encoder + 8 decoder layers, d_model 512.
# - **Text-to-text:** every task is "input string -> output string", which is exactly what dialogue is.
# - Pretrained on **mC4** (101 languages) with **span corruption only**: random spans of the input are
#   replaced by sentinels `<extra_id_0>`, `<extra_id_1>`, ... and the model learns to generate the missing
#   spans. It has never seen a supervised task, so **without fine-tuning it cannot hold a conversation**.
#   We show this below.
# - About **2/3 of its 300M parameters are the 250k-token embedding matrix** (see notebook 02).
#
# ## Fine-tuning process
#
# 1. **Input-target format.** Input = dialogue history with the turns joined by `" | "` (mT5 has no
#    dedicated separator token, and plain text is how T5-style models expect their input). Target = the reply.
# 2. **Tokenization** with mT5's own SentencePiece tokenizer. Max lengths are 192 (input) and 64 (target),
#    larger than ours because mT5 splits Arabic into ~60% more pieces.
# 3. **Labels** are padded with `-100`, the index PyTorch's cross-entropy ignores, so padding never counts in the loss.
# 4. **Full fine-tuning:** every weight is updated (no frozen layers, no adapters). The architecture is
#    unchanged; we only train on our data.
# 5. **Adafactor** optimiser (Shazeer & Stern, 2018), the optimiser T5/mT5 were pretrained with. Adam keeps two
#    full-size statistics per weight (≈ 2.4 GB extra for 300M parameters); Adafactor stores the second moment
#    of each weight matrix in factored form (one row vector + one column vector) and drops the first moment.
#    This is what lets full fine-tuning fit on our 8 GB GPU next to the desktop.
# 6. **Memory: the 250k-entry output layer.** The output layer scores all 250k vocabulary entries for every
#    target token: a batch of 16 x 64 target tokens needs ~1 GB just for the logits, and an evaluation batch
#    of 64 would need ~4 GB. We use micro-batches of 16 with **gradient accumulation** over 2 steps
#    (gradients of 2 micro-batches are summed before each optimiser update: effective batch 32) and
#    evaluation batches of 16. Measured peak memory at micro-batch 8: 3.7 GB.
#    (A first attempt ran while another application held 3 GB of GPU memory. The overflow went to system
#    RAM and training slowed to a crawl, so we restarted on a free GPU.)

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import json
import math
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from dialogue.data import TURN_SEP  # imported first: sets the Hugging Face cache folder
from dialogue.experiment import CKPT_DIR, GEN_DIR, RUNS_DIR, STRATEGIES, generate_and_score, load_splits

from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

FIG = ROOT / "outputs" / "figures"
sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 120)
device = torch.device("cuda")
CHECKPOINT = "google/mt5-small"
MAX_SRC, MAX_TGT = 192, 64

splits = load_splits()
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
base = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT)
n_params = sum(p.numel() for p in base.parameters())
n_emb = base.shared.weight.numel()
print(f"mT5-small: {n_params / 1e6:.0f}M parameters, of which {n_emb / 1e6:.0f}M ({n_emb / n_params:.0%}) are the shared embedding")
print(base.config.num_layers, "encoder layers,", base.config.num_decoder_layers, "decoder layers, d_model", base.config.d_model)

# %% [markdown]
# ## 1. The pretrained model before fine-tuning
#
# Asked to continue a conversation, raw mT5 only knows how to fill in `<extra_id_*>` sentinels:

# %%
base.to(device).eval()
probe = ["I failed my driving test today. I'm so upset.", "نجحت في امتحاني اليوم! أنا سعيد جدا"]
enc = tokenizer(probe, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    out = base.generate(**enc, max_new_tokens=20)
for p, o in zip(probe, tokenizer.batch_decode(out, skip_special_tokens=False)):
    print(p, "\n   ->", o, "\n")
base.cpu(); del base; torch.cuda.empty_cache()

# %% [markdown]
# ## 2. Preparing the data in input-target format

# %%
def to_hf(df):
    return Dataset.from_dict({"source": [TURN_SEP.join(h) for h in df["history"]],
                              "target": df["response"].tolist(), "lang": df["lang"].tolist()})

def tokenize(batch):
    model_inputs = tokenizer(batch["source"], max_length=MAX_SRC, truncation=True)
    model_inputs["labels"] = tokenizer(text_target=batch["target"], max_length=MAX_TGT, truncation=True)["input_ids"]
    return model_inputs

hf = {s: to_hf(splits[s]).map(tokenize, batched=True, remove_columns=["source", "target", "lang"])
      for s in ["train", "valid", "test"]}
ex = hf["train"][0]
print("input ids :", ex["input_ids"][:20], "...")
print("labels    :", ex["labels"])
print("decoded labels:", tokenizer.decode(ex["labels"]))
src_lens = np.array([len(x) for x in hf["train"]["input_ids"]])
print(f"inputs longer than {MAX_SRC} tokens (truncated): {(src_lens >= MAX_SRC).mean():.2%}")

# %% [markdown]
# The **data collator** pads each batch dynamically: inputs with the pad token, labels with `-100`.
# It also builds `decoder_input_ids` by shifting the labels right (teacher forcing, as in our models).

# %%
collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)
b = collator([hf["train"][i] for i in range(2)])
print({k: tuple(v.shape) for k, v in b.items()})
print("labels row 0:", b["labels"][0].tolist())

# %% [markdown]
# ## 3. Learning-rate experiment
#
# The learning rate matters most when fine-tuning: too high erases pretrained knowledge ("catastrophic
# forgetting") or diverges, too low barely moves the model. T5-style models are known to like fairly high
# rates. We compare three rates on a 15k-example training subset for one epoch, scored on 2k validation examples.

# %%
def make_args(out_dir, lr, epochs, eval_steps=None, **kw):
    return Seq2SeqTrainingArguments(
        output_dir=str(out_dir), learning_rate=lr, num_train_epochs=epochs,
        per_device_train_batch_size=16, per_device_eval_batch_size=16, gradient_accumulation_steps=2,
        optim="adafactor", weight_decay=0.0, warmup_ratio=0.05, lr_scheduler_type="linear", max_grad_norm=1.0,
        bf16=True, group_by_length=True, logging_steps=100, report_to="none",
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, seed=42, dataloader_num_workers=0, **kw)

LR_SWEEP = [1e-4, 5e-4, 1e-3]
lr_results_file = RUNS_DIR / "mt5_lr_sweep.json"
if lr_results_file.exists():
    lr_results = json.loads(lr_results_file.read_text())
else:
    lr_results = {}
    sub_train = hf["train"].shuffle(seed=0).select(range(15_000))
    sub_valid = hf["valid"].shuffle(seed=0).select(range(2_000))
    for lr in LR_SWEEP:
        set_seed(42)
        model = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT)
        trainer = Seq2SeqTrainer(model=model, args=make_args(CKPT_DIR / f"mt5_lr{lr}", lr, 1),
                                 train_dataset=sub_train, eval_dataset=sub_valid, data_collator=collator,
                                 processing_class=tokenizer)
        t0 = time.time(); trainer.train()
        ev = trainer.evaluate()
        lr_results[str(lr)] = {"val_loss": ev["eval_loss"], "minutes": (time.time() - t0) / 60}
        del model, trainer; torch.cuda.empty_cache()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    lr_results_file.write_text(json.dumps(lr_results, indent=1))
pd.DataFrame(lr_results).T.round(3)

# %% [markdown]
# ## 4. Full fine-tuning with the best learning rate
#
# Up to 5 epochs with early stopping (patience 2). A pretrained model needs far fewer epochs than a model
# trained from scratch: it only has to adapt, not learn the languages.

# %%
best_lr = float(min(lr_results, key=lambda k: lr_results[k]["val_loss"]))
print("best learning rate:", best_lr)
FINAL_DIR = CKPT_DIR / "mt5_final"
run_file = RUNS_DIR / "mt5_final" / "history.json"
if run_file.exists():
    model = AutoModelForSeq2SeqLM.from_pretrained(FINAL_DIR / "best")
    log = json.loads(run_file.read_text())
else:
    set_seed(42)
    model = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT)
    trainer = Seq2SeqTrainer(model=model, args=make_args(FINAL_DIR, best_lr, 5), train_dataset=hf["train"],
                             eval_dataset=hf["valid"], data_collator=collator, processing_class=tokenizer,
                             callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    t0 = time.time()
    trainer.train()
    log = {"log_history": trainer.state.log_history, "train_seconds": time.time() - t0,
           "best_checkpoint": trainer.state.best_model_checkpoint, "params": n_params}
    trainer.save_model(FINAL_DIR / "best")   # the best epoch's weights (load_best_model_at_end)
    run_file.parent.mkdir(parents=True, exist_ok=True)
    run_file.write_text(json.dumps(log, indent=1))
model.to(device).eval()
print(f"fine-tuning took {log['train_seconds'] / 60:.1f} min")

# %% [markdown]
# *About the warning "missing keys ... embed_tokens.weight":* in mT5 the encoder's and decoder's input
# embeddings are the **same tensor** as `shared.weight`, so the checkpoint stores it only once. When the
# best checkpoint is reloaded, the two aliases are re-tied to `shared`. The warning is harmless.

# %%
hist = log["log_history"]
train_pts = [(h["epoch"], h["loss"]) for h in hist if "loss" in h]
val_pts = [(h["epoch"], h["eval_loss"]) for h in hist if "eval_loss" in h]
# per-epoch average train loss, to compare with the per-epoch validation loss
tr = pd.DataFrame(train_pts, columns=["epoch", "loss"]); tr["ep"] = np.ceil(tr.epoch - 1e-9).clip(lower=1)
tr_epoch = tr.groupby("ep").loss.mean()
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(tr.epoch, tr.loss, alpha=.35, label="train (every 100 steps)")
ax.plot(tr_epoch.index, tr_epoch.values, marker="o", label="train (epoch mean)")
ax.plot(*zip(*val_pts), marker="o", label="validation")
best_ep = min(val_pts, key=lambda x: x[1])[0]
ax.axvline(best_ep, color="grey", ls="--", label=f"best epoch ({best_ep:.0f})")
ax.set(title="mT5-small fine-tuning: loss", xlabel="epoch", ylabel="cross-entropy (mT5 tokens)"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "mt5_loss_curves.png", dpi=120); plt.show()
pd.DataFrame(val_pts, columns=["epoch", "val_loss"]).assign(val_ppl=lambda d: np.exp(d.val_loss)).round(3)

# %% [markdown]
# **Note on comparing losses:** mT5's loss is per *mT5 token*, while models 1 and 2 use our 16k tokenizer,
# which splits text differently (fewer, longer pieces). So perplexities are **not directly comparable**
# across tokenizers. In notebook 06 we compare models with text-level metrics computed on the generated replies.

# %% [markdown]
# ## 5. Test loss, per language

# %%
@torch.no_grad()
def mt5_loss(df, bs=16):
    ds = to_hf(df).map(tokenize, batched=True, remove_columns=["source", "target", "lang"])
    total, n = 0.0, 0
    for i in range(0, len(ds), bs):
        batch = collator([ds[j] for j in range(i, min(i + bs, len(ds)))])
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits
        total += torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                                   batch["labels"].reshape(-1), ignore_index=-100, reduction="sum").item()
        n += batch["labels"].ne(-100).sum().item()
    return {"test_loss": total / n, "test_ppl": math.exp(total / n)}

pd.DataFrame({lang: mt5_loss(part) for lang, part in splits["test"].groupby("lang")}).T.round(3)

# %% [markdown]
# ## 6. Generation with the three decoding strategies
#
# Same strategies as for models 1 and 2, now through Hugging Face's `generate()`:
# greedy (`num_beams=1`), beam search (`num_beams=5, no_repeat_ngram_size=3`), and nucleus sampling
# (`do_sample=True, top_p=0.9, temperature=0.8, no_repeat_ngram_size=3`).

# %%
@torch.no_grad()
def mt5_generate(histories, strat, bs=64):
    torch.manual_seed(0)
    kw = dict(max_new_tokens=MAX_TGT)
    if strat["kind"] == "beam":
        kw.update(num_beams=strat["beam_size"], length_penalty=strat["length_penalty"],
                  no_repeat_ngram_size=strat["no_repeat_ngram"], early_stopping=True)
    elif strat["kind"] == "sample":
        kw.update(do_sample=True, top_p=strat["top_p"], temperature=strat["temperature"],
                  no_repeat_ngram_size=strat["no_repeat_ngram"])
    out = []
    for i in range(0, len(histories), bs):
        src = [TURN_SEP.join(h) for h in histories[i:i + bs]]
        enc = tokenizer(src, max_length=MAX_SRC, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(**enc, **kw)
        out += tokenizer.batch_decode(ids, skip_special_tokens=True)
    return out

metrics = generate_and_score("mt5", mt5_generate, splits["test_eval_subset"])
cols = ["strategy", "lang", "bleu", "chrf", "semantic_sim", "context_sim", "distinct_1", "distinct_2",
        "avg_len", "top_reply_share", "same_language", "gen_seconds"]
metrics[cols].round(3)

# %% [markdown]
# ## 7. Qualitative examples

# %%
gens = {s: pd.read_parquet(GEN_DIR / f"mt5__{s}.parquet") for s in STRATEGIES}
show = []
for i in [0, 1, 2, 3, 1000, 1001, 1002, 1003]:
    row = gens["greedy"].iloc[i]
    show.append({"user": row.history[-1], "human reply": row.response, **{s: gens[s].iloc[i].hyp for s in STRATEGIES}})
pd.DataFrame(show)

# %%
for s in STRATEGIES:
    print(f"most common {s} replies:")
    print(gens[s].hyp.value_counts().head(5).to_string(), "\n")

# %% [markdown]
# The probes from section 1, after fine-tuning:

# %%
for p, r in zip(probe, mt5_generate([[p] for p in probe], STRATEGIES["beam5"])):
    print(p, "\n   ->", r, "\n")

# %% [markdown]
# ## 8. Observations
#
# **Fine-tuning.**
# - Learning rate 1e-3 was best, the usual value for T5-family models with Adafactor; 1e-4 was far too
#   slow (3.56 vs 2.98 validation loss after one epoch on 15k examples).
# - Validation loss improved every epoch (2.80 -> 2.56) and was still falling slightly at epoch 5. More
#   epochs would probably help a little; we stopped at 5 because of compute time (about 22 min per epoch).
# - The train loss starts very high (about 16) because the pretrained model only knows sentinel outputs,
#   then collapses within the first few hundred steps as it learns the reply format.
#
# **Perplexity across languages is not comparable.** mT5's test perplexity is *lower* for Arabic (10.2)
# than for English (16.4), the opposite of models 1 and 2. This does not mean mT5 is better at Arabic.
# mT5 splits Arabic into about 2.1 pieces per word, and the later pieces of a word are easy to predict once
# its first piece is known. Per-token perplexity depends on the tokenizer, so it can only be compared
# between models that share the same tokenizer.
#
# **Generation.**
# - Best relevance and coherence of the three models (see notebook 06). Once fine-tuned, the probe messages
#   get sensible, specific replies ("What grade did you get?").
# - **Greedy decoding degenerates into repetition:** its most common English output is "I'm sorry to hear
#   that. I'm sorry to hear that.". Once a phrase has been generated, repeating it becomes likely. Beam
#   search and nucleus sampling use `no_repeat_ngram_size=3`, which forbids this.

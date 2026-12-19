# %% [markdown]
# # 03 · Model 1: recurrent sequence-to-sequence (GRU + Bahdanau attention)
#
# ## The idea
#
# Dialogue generation is a **sequence-to-sequence** problem: the input (dialogue history) is a sequence of
# tokens, and the output (reply) is another sequence of a different length. An **encoder-decoder** splits
# the work in two:
#
# ```
#            ENCODER (reads)                                 DECODER (writes, one token at a time)
#  x1  x2  x3 ... xS                                    <s>    y1     y2   ...
#   |   |   |      |                                     |      |      |
#  [Emb]...                                            [Emb]  [Emb]  [Emb]
#   |   |   |      |                                     |      |      |
#  BiGRU -> h1  h2  h3 ... hS   ---- memory ---->  GRU -> s1 -> s2 -> s3 ...
#                          \                          ^      |
#                           final state --bridge-----+      attention over h1..hS -> context c_t
#                                                            |
#                                                     [s_t; c_t; emb] -> softmax over vocab -> y_t
# ```
#
# **GRU (Gated Recurrent Unit).** An RNN cell that reads one token at a time and updates a hidden vector
# `h_t`. Two gates control the update:
#
# - reset gate `r_t = σ(W_r x_t + U_r h_{t-1})`: how much of the past to use when proposing new content
# - update gate `z_t = σ(W_z x_t + U_z h_{t-1})`: how much of the old state to keep
# - candidate `h̃_t = tanh(W x_t + U (r_t ⊙ h_{t-1}))` and output `h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t`
#
# The gates let gradients flow across many steps, which plain RNNs fail at (the vanishing-gradient problem).
# A GRU is a slightly simpler alternative to the LSTM (2 gates instead of 3, and no separate cell state),
# with similar accuracy and fewer parameters. That is why we chose it.
#
# **Bidirectional encoder.** One GRU reads the history left-to-right and another right-to-left, and their
# states are concatenated. So each `h_j` describes token *j* in the context of the **whole** history.
#
# **Bahdanau (additive) attention.** Without attention, the decoder only gets the encoder's final state:
# one fixed-size vector for the whole history (the *bottleneck*). With attention, at every step the
# decoder scores every encoder state:
#
# `e_tj = vᵀ tanh(W_s s_t + W_h h_j)` -> `α_tj = softmax_j(e_tj)` -> `c_t = Σ_j α_tj h_j`
#
# The weights `α_tj` say where the model "looks" while writing word *t*. Padding positions get a score of
# `-inf` so their weight is exactly 0.
#
# **Teacher forcing.** During training the decoder is fed the **gold** previous token, not its own
# prediction. Training is fast and stable, but at test time the model must consume its own (possibly
# wrong) outputs, a mismatch called *exposure bias*.
#
# **Weight tying.** The output layer reuses the embedding matrix (`logits = f(s_t, c_t, emb) · Eᵀ`), which
# saves ~4M parameters and tends to generalise better.
#
# The implementation is in `src/dialogue/models/gru_seq2seq.py`.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from dialogue.experiment import (STRATEGIES, build_loaders, generate, generate_and_score, load_splits,
                                 load_tokenizer, per_language_test_loss, train_or_load, RUNS_DIR)
from dialogue.models.gru_seq2seq import GRUSeq2Seq
from dialogue.training import TrainConfig

FIG = ROOT / "outputs" / "figures"
sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 120)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

splits = load_splits()
tok = load_tokenizer()
loaders = build_loaders(splits, tok, batch_size=64)
print({k: len(v.dataset) for k, v in loaders.items()})

# %% [markdown]
# ## 1. Looking inside one forward pass
#
# Before training, we follow one batch through the network and check the shapes, the masking and the
# attention weights. (B = batch, S = source length, T = target length, V = vocabulary.)

# %%
demo = GRUSeq2Seq(tok.vocab_size, emb_dim=256, hidden=512, layers=2).to(device)
src, tgt = next(iter(loaders["valid"]))
src, tgt = src[:4].to(device), tgt[:4].to(device)
with torch.no_grad():
    memory, h0 = demo.encoder(src, src.ne(tok.pad_id).sum(1))
    logits, attn = demo(src, tgt[:, :-1], return_attn=True)
print("src            ", tuple(src.shape), " (B, S)")
print("encoder memory ", tuple(memory.shape), " (B, S, 2*hidden)  - forward and backward states concatenated")
print("decoder h0     ", tuple(h0.shape), " (layers, B, hidden)")
print("logits         ", tuple(logits.shape), " (B, T, V)")
print("attention      ", tuple(attn.shape), " (B, T, S)")
print("attention rows sum to 1:", torch.allclose(attn.sum(-1), torch.ones_like(attn.sum(-1))))
pad_positions = src.eq(tok.pad_id)
print("max attention weight on <pad> positions:", attn.masked_select(pad_positions[:, None, :].expand_as(attn)).max().item()
      if pad_positions.any() else "no padding in this batch")
n_params = sum(p.numel() for p in demo.parameters())
print(f"parameters: {n_params / 1e6:.2f}M  (embedding alone: {demo.embedding.weight.numel() / 1e6:.2f}M)")
print(f"loss before training: {torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=0):.2f}"
      f"  (uniform guess = ln(V) = {np.log(tok.vocab_size):.2f})")
del demo

# %% [markdown]
# ## 2. Training setup
#
# | Choice | Value | Why |
# |---|---|---|
# | Loss | token-level cross-entropy, ignoring `<pad>` | standard for language generation |
# | Label smoothing | 0.1 | puts 10% of the target probability on other tokens, so the model is less over-confident; helps because many replies are valid |
# | Optimiser | AdamW (β = 0.9, 0.98), weight decay 0.01 | Adam with decoupled L2 regularisation |
# | LR schedule | linear warm-up (1000 steps), then cosine decay | big updates are risky while the weights are random |
# | Gradient clipping | global norm 1.0 | RNNs can have exploding gradients |
# | Regularisation | dropout on embeddings, between GRU layers and before the output | overfitting control |
# | Early stopping | stop after 3 epochs without validation-loss improvement; keep the best checkpoint | |
# | Precision | bfloat16 autocast | ~2x faster on an RTX 3070, no loss scaling needed |
#
# The curves report **plain** cross-entropy (no smoothing) for both train and validation, so they are
# directly comparable. **Perplexity** = exp(loss): the model is "as uncertain as if choosing uniformly
# among *ppl* tokens".
#
# ## 3. Hyperparameter experiments
#
# We compare three configurations with a short budget (3 epochs each) and keep the best by validation loss:
#
# - **small**: 1 layer, hidden 256, dropout 0.2 (fewer parameters, faster)
# - **base**: 2 layers, hidden 512, dropout 0.3
# - **base + scheduled sampling**: like base, but 10% of the decoder inputs are the model's own predictions
#   (teacher forcing 0.9) to reduce exposure bias

# %%
SWEEP = {
    "gru_small": (dict(emb_dim=256, hidden=256, layers=1, dropout=0.2), dict(teacher_forcing=1.0)),
    "gru_base": (dict(emb_dim=256, hidden=512, layers=2, dropout=0.3), dict(teacher_forcing=1.0)),
    "gru_base_tf0.9": (dict(emb_dim=256, hidden=512, layers=2, dropout=0.3), dict(teacher_forcing=0.9)),
}
sweep_results = {}
for name, (mcfg, tcfg) in SWEEP.items():
    cfg = TrainConfig(epochs=3, lr=1e-3, warmup_steps=500, patience=3, **tcfg)
    model, hist, info = train_or_load(f"sweep_{name}", lambda: GRUSeq2Seq(tok.vocab_size, **mcfg), loaders, cfg, tok, device)
    h = hist["history"]
    sweep_results[name] = {"params (M)": info["params"] / 1e6, "best val loss": min(h["val_loss"]),
                           "best val ppl": min(h["val_ppl"]), "sec / epoch": np.mean(h["time_s"])}
    del model; torch.cuda.empty_cache()
sweep_df = pd.DataFrame(sweep_results).T.round(3)
sweep_df

# %% [markdown]
# **About the timings.** The sweep ran while the Transformer notebook was training on the same GPU. During
# `gru_base` the two jobs together overflowed the 8 GB of GPU memory, and Windows moved the excess to (much
# slower) system RAM. That is why its seconds per epoch are about 3x those of `gru_base_tf0.9`, which has the
# same architecture. Speed comparisons in notebook 06 use the final runs.
#
# **Reading the result.** After 3 epochs the small model is (narrowly) best. A short budget favours small
# models, which learn faster at the start, while a larger model might overtake it with more epochs. We keep
# the rule "pick the best validation loss", but this is a limitation of short sweeps.

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for name in SWEEP:
    h = json.loads((RUNS_DIR / f"sweep_{name}" / "history.json").read_text())["history"]
    ax.plot(h["epoch"], h["val_loss"], marker="o", label=name)
ax.set(title="GRU hyperparameter sweep: validation loss", xlabel="epoch", ylabel="val cross-entropy"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "gru_sweep.png", dpi=120); plt.show()

# %% [markdown]
# ## 4. Final training with the best configuration
#
# The best configuration from the sweep is trained for up to 15 epochs with early stopping.

# %%
best_name = sweep_df["best val loss"].idxmin()
best_mcfg, best_tcfg = SWEEP[best_name]
print("best configuration:", best_name, best_mcfg, best_tcfg)
final_cfg = TrainConfig(epochs=15, lr=1e-3, warmup_steps=1000, patience=3, **best_tcfg)
gru, hist, info = train_or_load("gru_final", lambda: GRUSeq2Seq(tok.vocab_size, **best_mcfg), loaders, final_cfg, tok, device)
h = hist["history"]
print(f"trained {len(h['epoch'])} epochs in {info['train_seconds'] / 60:.1f} min; best epoch "
      f"{int(np.argmin(h['val_loss'])) + 1} (val loss {min(h['val_loss']):.3f}, ppl {min(h['val_ppl']):.1f})")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(h["epoch"], h["train_loss"], marker="o", label="train")
axes[0].plot(h["epoch"], h["val_loss"], marker="o", label="validation")
best_ep = h["epoch"][int(np.argmin(h["val_loss"]))]
axes[0].axvline(best_ep, color="grey", ls="--", label=f"best epoch ({best_ep})")
axes[0].set(title="GRU seq2seq: loss", xlabel="epoch", ylabel="cross-entropy"); axes[0].legend()
axes[1].plot(h["epoch"], h["lr"], marker="o", color="purple")
axes[1].set(title="learning rate at the end of each epoch", xlabel="epoch")
plt.tight_layout(); plt.savefig(FIG / "gru_loss_curves.png", dpi=120); plt.show()

# %% [markdown]
# ## 5. Test loss and perplexity, per language

# %%
test_ppl = per_language_test_loss(gru, splits, tok, device)
pd.DataFrame(test_ppl).T.round(3)

# %% [markdown]
# ## 6. Where does the model look? Attention maps
#
# For one English and one Arabic test example we feed the gold reply (teacher forcing) and plot the
# attention weights `α_tj`: rows are reply tokens, columns are history tokens.

# %%
def attention_map(model, history, response, ax, title):
    src = torch.tensor([tok.encode_history(history, 128)], device=device)
    tgt = torch.tensor([tok.encode_response(response, 48)], device=device)
    with torch.no_grad():
        _, attn = model(src, tgt[:, :-1], return_attn=True)
    src_tokens = [tok.sp.id_to_piece(i).replace("\u2581", "_") for i in src[0].tolist()]
    tgt_tokens = [tok.sp.id_to_piece(i).replace("\u2581", "_") for i in tgt[0, 1:].tolist()]
    sns.heatmap(attn[0].float().cpu().numpy(), xticklabels=src_tokens, yticklabels=tgt_tokens, cmap="viridis",
                ax=ax, cbar=False)
    ax.set_title(title); ax.tick_params(axis="x", labelsize=7, rotation=90); ax.tick_params(axis="y", labelsize=8, rotation=0)

test = splits["test"]
ex_en = test[(test.lang == "en") & (test.history.map(len) == 1)].iloc[3]
ex_ar = test[(test.lang == "ar") & (test.history.map(len) == 1)].iloc[3]
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
attention_map(gru, list(ex_en.history), ex_en.response, axes[0], "English")
attention_map(gru, list(ex_ar.history), ex_ar.response, axes[1], "Arabic")
plt.tight_layout(); plt.savefig(FIG / "gru_attention.png", dpi=120); plt.show()
print("EN:", ex_en.history[-1], "->", ex_en.response)
print("AR:", ex_ar.history[-1], "->", ex_ar.response)

# %% [markdown]
# **Reading the attention maps.** In the English example the model replies "Which Concert?". While writing
# `Con`, almost all the attention goes to `_concert` in the user's message: the model has learned to **copy
# the topic word** from the history, the behaviour attention was invented for. Function tokens (`?`, `</s>`)
# mostly attend to the end-of-sequence position, which acts as a "nothing specific to look at" slot. In the
# Arabic example (`ماذا حدث؟`, "what happened?"), the strongest weight is on `حساسية` (insensitivity), the
# emotionally loaded word of the complaint.

# %% [markdown]
# ## 7. Generating replies: decoding strategies
#
# The trained model gives a probability distribution over the next token. How we turn that into a
# sentence matters (see `src/dialogue/decoding.py`):
#
# - **greedy**: take the most likely token every step.
# - **beam search (k=5)**: keep the 5 best partial replies; length-normalised scores; repeated 3-grams blocked.
# - **nucleus sampling (p=0.9, T=0.8)**: sample from the smallest set of tokens covering 90% of the
#   probability, after sharpening the distribution with temperature 0.8.
#
# All strategies run on the same fixed evaluation subset (1,000 English + 1,000 Arabic test examples).

# %%
gen_fn = lambda histories, strat: generate(gru, tok, [list(h) for h in histories], strat, device)
metrics = generate_and_score("gru", gen_fn, splits["test_eval_subset"])
cols = ["strategy", "lang", "bleu", "chrf", "semantic_sim", "context_sim", "distinct_1", "distinct_2",
        "avg_len", "top_reply_share", "same_language", "gen_seconds"]
metrics[cols].round(3)

# %% [markdown]
# ## 8. Qualitative examples

# %%
from dialogue.experiment import GEN_DIR
gens = {s: pd.read_parquet(GEN_DIR / f"gru__{s}.parquet") for s in STRATEGIES}
show = []
for i in [0, 1, 2, 3, 1000, 1001, 1002, 1003]:
    row = gens["greedy"].iloc[i]
    show.append({"user": row.history[-1], "human reply": row.response,
                 **{s: gens[s].iloc[i].hyp for s in STRATEGIES}})
pd.DataFrame(show)

# %%
for s in STRATEGIES:
    print(f"most common {s} replies:")
    print(gens[s].hyp.value_counts().head(5).to_string(), "\n")

# %% [markdown]
# ## 9. Observations
#
# **Training.**
# - The sweep picked the 1-layer, 256-unit GRU (6.3M parameters). Over a 3-epoch budget it narrowly beat
#   the 2-layer, 512-unit model (4.259 vs 4.276 validation loss). Scheduled sampling (teacher forcing 0.9)
#   was worst: feeding the model its own early, poor predictions slows learning.
# - The final model reached its best validation loss (3.875) at epoch 11. Early stopping ended training at
#   epoch 14. Train loss kept falling (to 3.43) while validation loss flattened: the model started to memorise.
# - Test perplexity is much higher for Arabic (68.5) than for English (40.7). Arabic has fewer training
#   pairs, richer morphology, and noisy machine-translated targets that are inherently harder to predict.
#
# **Decoding.**
# - **Beam search** gives the highest similarity to the human reply but the most generic output:
#   "I'm sorry to hear that." is 10% of all English replies. Beam search looks for the single most probable
#   reply, and in dialogue that is a safe, generic one.
# - **Greedy** is close to beam on relevance and somewhat more varied.
# - **Nucleus sampling** is about 4x more diverse (distinct-2 0.44 vs 0.09-0.11), but relevance drops: some
#   sampled words are off-topic.
# - The model answers in the input's language **99.9-100%** of the time, with no explicit language tag. The
#   script of the input alone is enough for the shared encoder-decoder to stay in one language.

# %% [markdown]
# # 04 · Model 2: Transformer encoder-decoder, implemented from scratch
#
# The Transformer (Vaswani et al., 2017, *Attention Is All You Need*) drops recurrence entirely: every
# token looks at every other token through **attention**, and all positions are computed in parallel.
#
# ```
#            ENCODER  (× N layers)                          DECODER  (× N layers)
#   history tokens                                    reply tokens so far (shifted right: <s> y1 y2 ...)
#        |                                                   |
#   Embedding · √d  +  Positional encoding             Embedding · √d  +  Positional encoding
#        |                                                   |
#   ┌─ LayerNorm -> Multi-Head SELF-attention ─┐       ┌─ LayerNorm -> MASKED multi-head self-attention ─┐
#   └──────────────── + residual ─────────────┘       └──────────────────── + residual ───────────────┘
#   ┌─ LayerNorm -> Feed-forward ─┐                    ┌─ LayerNorm -> CROSS-attention (Q = reply,       ─┐
#   └──────── + residual ─────────┘                    │              K, V = encoder output)             │
#        |                                             └──────────────────── + residual ───────────────┘
#   final LayerNorm  ==== encoder output (memory) ===>  ┌─ LayerNorm -> Feed-forward ─┐
#                                                       └──────── + residual ─────────┘
#                                                       final LayerNorm -> · Eᵀ (tied embeddings) -> softmax
# ```
#
# | Component | What it does | Where in code |
# |---|---|---|
# | **Scaled dot-product attention** | `softmax(QKᵀ/√d_k + mask) V`: each query takes a weighted average of the values, weighted by query-key similarity. `√d_k` keeps the softmax from saturating. | `scaled_dot_product_attention` |
# | **Multi-head attention** | projects Q, K, V into *h* smaller sub-spaces, attends in each separately, then concatenates and mixes with `W_o`. Different heads can learn different relations. | `MultiHeadAttention` |
# | **Feed-forward network** | `Linear(d -> 4d) -> GELU -> Linear(4d -> d)` on every position separately: the per-token "thinking" step. | `PositionwiseFeedForward` |
# | **Positional encoding** | attention is order-blind (a set operation), so sin/cos waves of different frequencies are added to tell the model *where* each token is. | `PositionalEncoding` |
# | **Residual + LayerNorm** | `x + Sublayer(LN(x))` keeps gradients flowing through deep stacks; LayerNorm keeps activations on a stable scale. We use **Pre-LN** (more stable than the paper's Post-LN without long warm-up). | `EncoderLayer`, `DecoderLayer`, `LayerNorm` |
# | **Padding mask** | hides `<pad>` keys from every query. | `make_src_mask` |
# | **Causal (look-ahead) mask** | lower-triangular: reply position *t* can only see positions ≤ *t*. Without it the decoder would copy the answer during training. | `make_tgt_mask` |
# | **Cross-attention** | the decoder's link to the history (the Transformer's version of Bahdanau attention). | `DecoderLayer.cross_attn` |
#
# **Restrictions check:** no `nn.Transformer`, `nn.TransformerEncoder/Decoder`, `nn.MultiheadAttention`,
# and not even `nn.LayerNorm` or `F.scaled_dot_product_attention`. We verify this programmatically below.
#
# **RNN vs Transformer in one sentence:** the GRU must pass information step by step (O(S) sequential
# steps, and distant tokens are far apart), while the Transformer connects any two tokens in one step and
# trains all positions in parallel, at an O(S²) attention cost.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import inspect
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn

from dialogue.experiment import (GEN_DIR, RUNS_DIR, STRATEGIES, build_loaders, generate, generate_and_score,
                                 load_splits, load_tokenizer, per_language_test_loss, train_or_load)
from dialogue.models import transformer_scratch as ts
from dialogue.models.transformer_scratch import Transformer, scaled_dot_product_attention
from dialogue.training import TrainConfig

FIG = ROOT / "outputs" / "figures"
sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 120)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
splits = load_splits()
tok = load_tokenizer()
loaders = build_loaders(splits, tok, batch_size=64)

# %% [markdown]
# ## 1. Verifying the implementation restrictions

# %%
model = Transformer(tok.vocab_size)
banned = (nn.Transformer, nn.TransformerEncoder, nn.TransformerDecoder, nn.TransformerEncoderLayer,
          nn.TransformerDecoderLayer, nn.MultiheadAttention, nn.LayerNorm)
used = sorted({type(m).__name__ for m in model.modules()})
print("module types used:", used)
print("any banned module?", any(isinstance(m, banned) for m in model.modules()))
src_code = inspect.getsource(ts)
print("uses F.scaled_dot_product_attention?", "F.scaled_dot_product_attention" in src_code)

# %% [markdown]
# ## 2. Unit checks of the building blocks
#
# ### 2a. Scaled dot-product attention on a toy example
# Three keys; the query is most similar to key 2, so most of the weight should go to value 2.

# %%
q = torch.tensor([[[[0.0, 1.0]]]])                          # (B=1, h=1, Tq=1, d=2)
k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]]])  # 3 keys
v = torch.tensor([[[[10.0, 0], [0, 10.0], [5.0, 5.0]]]])
out, w = scaled_dot_product_attention(q, k, v)
print("weights:", w.squeeze().numpy().round(3), " output:", out.squeeze().numpy().round(2))
mask = torch.tensor([True, False, True])[None, None, None, :]   # hide key 2
out, w = scaled_dot_product_attention(q, k, v, mask)
print("with key 2 masked -> weights:", w.squeeze().numpy().round(3))

# %% [markdown]
# ### 2b. The masks and the positional encoding

# %%
tgt = torch.tensor([[2, 50, 60, 70, 3, 0, 0]])  # <s> w w w </s> <pad> <pad>
tmask = model.make_tgt_mask(tgt)[0, 0].int().numpy()
pe = ts.PositionalEncoding(256, 100).pe[0].numpy()
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.heatmap(tmask, annot=True, cbar=False, cmap="Blues", ax=axes[0],
            xticklabels=["<s>", "w1", "w2", "w3", "</s>", "pad", "pad"], yticklabels=["<s>", "w1", "w2", "w3", "</s>", "pad", "pad"])
axes[0].set(title="decoder mask = causal AND not-padding\n(row = query position, 1 = may attend)", xlabel="key", ylabel="query")
axes[1].imshow(pe.T, aspect="auto", cmap="RdBu"); axes[1].set(title="sinusoidal positional encoding", xlabel="position", ylabel="dimension")
plt.tight_layout(); plt.savefig(FIG / "transformer_masks_pe.png", dpi=120); plt.show()

# %% [markdown]
# ### 2c. Does the causal mask really prevent "looking ahead"?
# If we change a **future** target token, the logits at earlier positions must not change at all.

# %%
model.eval()
src = torch.tensor([tok.encode_history(["I passed my exam today!"], 128)])
y1 = torch.tensor([[2] + tok.sp.encode("Congratulations! You must be proud.")])
y2 = y1.clone(); y2[0, -1] = 1234   # change only the LAST token
with torch.no_grad():
    l1, l2 = model(src, y1), model(src, y2)
print("earlier positions identical:", torch.allclose(l1[0, :-1], l2[0, :-1], atol=1e-6))
print("last position changed      :", not torch.allclose(l1[0, -1], l2[0, -1]))

# %% [markdown]
# ### 2d. Shapes through the network

# %%
src_b, tgt_b = next(iter(loaders["valid"]))
src_b, tgt_b = src_b[:4], tgt_b[:4]
with torch.no_grad():
    mem = model.encoder(src_b, model.make_src_mask(src_b))
    logits = model(src_b, tgt_b[:, :-1])
print("src", tuple(src_b.shape), "-> memory", tuple(mem.shape), "-> logits", tuple(logits.shape))
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
del model

# %% [markdown]
# ## 3. Hyperparameter experiments
#
# Same training recipe as the GRU (AdamW, warm-up + cosine, label smoothing 0.1, clipping, early stopping),
# with a lower peak learning rate (5e-4), as is usual for Transformers. Three configurations, 6 epochs each:
#
# - **small**: d_model 256, 4 heads, FFN 1024, 3 encoder + 3 decoder layers, dropout 0.1
# - **small, dropout 0.3**: same, more regularisation (our dataset is small for a Transformer)
# - **wide**: d_model 512, 8 heads, FFN 2048, 3 + 3 layers, dropout 0.2

# %%
SWEEP = {
    "tf_small": dict(d_model=256, n_heads=4, d_ff=1024, n_enc=3, n_dec=3, dropout=0.1),
    "tf_small_drop0.3": dict(d_model=256, n_heads=4, d_ff=1024, n_enc=3, n_dec=3, dropout=0.3),
    "tf_wide": dict(d_model=512, n_heads=8, d_ff=2048, n_enc=3, n_dec=3, dropout=0.2),
}
sweep_results = {}
for name, mcfg in SWEEP.items():
    cfg = TrainConfig(epochs=6, lr=5e-4, warmup_steps=1000, patience=3)
    m, hist, info = train_or_load(f"sweep_{name}", lambda: Transformer(tok.vocab_size, **mcfg), loaders, cfg, tok, device)
    h = hist["history"]
    sweep_results[name] = {"params (M)": info["params"] / 1e6, "best val loss": min(h["val_loss"]),
                           "best val ppl": min(h["val_ppl"]), "final train loss": h["train_loss"][-1],
                           "sec / epoch": np.mean(h["time_s"])}
    del m; torch.cuda.empty_cache()
sweep_df = pd.DataFrame(sweep_results).T.round(3)
sweep_df

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for name in SWEEP:
    h = json.loads((RUNS_DIR / f"sweep_{name}" / "history.json").read_text())["history"]
    ax.plot(h["epoch"], h["val_loss"], marker="o", label=f"{name} (val)")
    ax.plot(h["epoch"], h["train_loss"], ls=":", color=ax.lines[-1].get_color(), label=f"{name} (train)")
ax.set(title="Transformer sweep", xlabel="epoch", ylabel="cross-entropy"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "transformer_sweep.png", dpi=120); plt.show()

# %% [markdown]
# ## 4. Final training

# %%
best_name = sweep_df["best val loss"].idxmin()
best_mcfg = SWEEP[best_name]
print("best configuration:", best_name, best_mcfg)
final_cfg = TrainConfig(epochs=30, lr=5e-4, warmup_steps=1000, patience=4)
transformer, hist, info = train_or_load("transformer_final", lambda: Transformer(tok.vocab_size, **best_mcfg),
                                        loaders, final_cfg, tok, device)
h = hist["history"]
print(f"trained {len(h['epoch'])} epochs in {info['train_seconds'] / 60:.1f} min; best epoch "
      f"{int(np.argmin(h['val_loss'])) + 1} (val loss {min(h['val_loss']):.3f}, ppl {min(h['val_ppl']):.1f})")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(h["epoch"], h["train_loss"], marker="o", label="train")
axes[0].plot(h["epoch"], h["val_loss"], marker="o", label="validation")
best_ep = h["epoch"][int(np.argmin(h["val_loss"]))]
axes[0].axvline(best_ep, color="grey", ls="--", label=f"best epoch ({best_ep})")
axes[0].set(title="Transformer (scratch): loss", xlabel="epoch", ylabel="cross-entropy"); axes[0].legend()
axes[1].plot(h["epoch"], h["lr"], marker="o", color="purple")
axes[1].set(title="learning rate at the end of each epoch", xlabel="epoch")
plt.tight_layout(); plt.savefig(FIG / "transformer_loss_curves.png", dpi=120); plt.show()

# %% [markdown]
# ## 5. Test loss and perplexity, per language

# %%
pd.DataFrame(per_language_test_loss(transformer, splits, tok, device)).T.round(3)

# %% [markdown]
# ## 6. Cross-attention heads
#
# Each head of the last decoder layer's cross-attention, for one English example: rows are reply tokens,
# columns are history tokens. Different heads tend to specialise.

# %%
test = splits["test"]
ex = test[(test.lang == "en") & (test.history.map(len) == 1)].iloc[3]
src = torch.tensor([tok.encode_history(list(ex.history), 128)], device=device)
tgt = torch.tensor([tok.encode_response(ex.response, 48)], device=device)
with torch.no_grad():
    transformer(src, tgt[:, :-1], store_attn=True)
attn = transformer.decoder.layers[-1].cross_attn.last_attn[0].float().cpu().numpy()  # (heads, T, S)
src_tokens = [tok.sp.id_to_piece(i).replace("\u2581", "_") for i in src[0].tolist()]
tgt_tokens = [tok.sp.id_to_piece(i).replace("\u2581", "_") for i in tgt[0, 1:].tolist()]
H = attn.shape[0]
cols = min(H, 4)
fig, axes = plt.subplots(int(np.ceil(H / cols)), cols, figsize=(5 * cols, 4.5 * int(np.ceil(H / cols))))
for i, ax in enumerate(np.array(axes).ravel()):
    if i >= H: ax.axis("off"); continue
    sns.heatmap(attn[i], ax=ax, cbar=False, cmap="viridis", xticklabels=src_tokens, yticklabels=tgt_tokens)
    ax.set_title(f"head {i}"); ax.tick_params(labelsize=6)
plt.tight_layout(); plt.savefig(FIG / "transformer_cross_attention.png", dpi=110); plt.show()
print(ex.history[-1], "->", ex.response)

# %% [markdown]
# ## 7. Generation with the three decoding strategies

# %%
gen_fn = lambda histories, strat: generate(transformer, tok, [list(h) for h in histories], strat, device)
metrics = generate_and_score("transformer", gen_fn, splits["test_eval_subset"])
cols = ["strategy", "lang", "bleu", "chrf", "semantic_sim", "context_sim", "distinct_1", "distinct_2",
        "avg_len", "top_reply_share", "same_language", "gen_seconds"]
metrics[cols].round(3)

# %% [markdown]
# ## 8. Qualitative examples

# %%
gens = {s: pd.read_parquet(GEN_DIR / f"transformer__{s}.parquet") for s in STRATEGIES}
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
# ## 9. Observations
#
# **Training.**
# - The wide configuration (d_model 512, 8 heads, 30.3M parameters) had the best validation loss. Raising
#   dropout to 0.3 on the small model *hurt* within 6 epochs (4.07 vs 3.92): more regularisation also slows
#   learning, and 6 epochs was not enough for that to pay off.
# - The final model reached its best validation loss (3.777) at epoch 10. Early stopping (patience 4) ended
#   training at epoch 14. The train/validation gap is larger than the GRU's (train 3.22 vs val 3.79 at the
#   end): with 5x more parameters on the same 61k examples, the Transformer overfits more.
# - Each epoch is about 2x faster than the GRU's even though the model is 5x larger: all target positions
#   are computed **in parallel** thanks to the causal mask, while the GRU loops over time steps in Python.
#
# **A lower loss does not mean better replies.**
# - The Transformer has **lower test perplexity than the GRU** (English 36.9 vs 40.7, Arabic 62.2 vs 68.5):
#   on average it gives the human's next token more probability.
# - Yet its generated replies are **more generic and less related to the input**:
#   - "I'm so sorry to hear that. I hope you find someone soon." alone is 10% of English beam outputs;
#   - the top-10 replies cover over 40% of beam outputs;
#   - context similarity is the lowest of the three models.
# - Perplexity measures how well the model predicts *every* token of the reference. Generation instead takes
#   the *most probable* sequence, and for this model that is a generic reply. A likely explanation: the decoder
#   learned a strong "language model" of typical replies, and the cross-attention to the history has too
#   little influence on the most probable path. Picking checkpoints by validation loss does not penalise this.
#
# **Speed of generation.** Beam search is slow here (210 s for 2,000 replies vs 60 s for the GRU). Our
# decoder recomputes the whole prefix at every step (no key/value cache), so each step costs O(t) instead
# of O(1). A KV-cache is the standard fix and is what `transformers` does internally.

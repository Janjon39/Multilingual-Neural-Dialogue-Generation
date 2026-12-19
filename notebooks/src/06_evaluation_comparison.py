# %% [markdown]
# # 06 · Evaluation and comparison of the three models
#
# | | Model 1 | Model 2 | Model 3 |
# |---|---|---|---|
# | Architecture | BiGRU encoder + GRU decoder + Bahdanau attention | Transformer encoder-decoder (from scratch) | mT5-small (pretrained Transformer) |
# | Initialisation | random | random | pretrained on mC4 (101 languages) |
# | Tokenizer | our SentencePiece 16k | our SentencePiece 16k | mT5 SentencePiece 250k |
#
# All three are evaluated on the **same 2,000 test inputs** (1,000 English + 1,000 Arabic), with the same
# three decoding strategies and the same metrics (see `src/dialogue/metrics.py`):
#
# | Aspect | Metric | Reads as |
# |---|---|---|
# | Relevance (to the human reply) | BLEU-4, chrF, **semantic similarity** (multilingual MiniLM embeddings) | higher = closer to what a human said |
# | Coherence (with the user's message) | **context similarity** | higher = reply is about what the user said |
# | Diversity | distinct-1/2, top-reply share | higher distinct / lower share = less generic |
# | Language consistency | same-language rate | must be close to 100% |
#
# **Why several metrics?** Dialogue is *one-to-many*: many different replies are good. BLEU only rewards word
# overlap with one human reply, so a perfectly good reply can score 0. That is why absolute BLEU is very
# low for every dialogue model. Embedding similarity captures meaning instead of exact words, and diversity
# catches the "I'm sorry to hear that" failure mode that overlap metrics can even *reward*.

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

from dialogue.data import detect_lang
from dialogue.experiment import GEN_DIR, RUNS_DIR, STRATEGIES

FIG = ROOT / "outputs" / "figures"
sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 100)
MODELS = {"gru": "GRU seq2seq", "transformer": "Transformer (scratch)", "mt5": "mT5-small (fine-tuned)"}
PALETTE = {"GRU seq2seq": "#4C72B0", "Transformer (scratch)": "#DD8452", "mT5-small (fine-tuned)": "#55A868"}

metrics = pd.concat([pd.read_csv(GEN_DIR / f"{m}__metrics.csv") for m in MODELS], ignore_index=True)
metrics["model"] = metrics["model"].map(MODELS)
gens = {(m, s): pd.read_parquet(GEN_DIR / f"{m}__{s}.parquet") for m in MODELS for s in STRATEGIES}

# %% [markdown]
# ## 1. Full results table

# %%
cols = ["bleu", "chrf", "semantic_sim", "context_sim", "distinct_1", "distinct_2", "avg_len",
        "top_reply_share", "same_language"]
full = metrics.set_index(["lang", "strategy", "model"])[cols].sort_index().round(3)
full

# %% [markdown]
# ## 2. Headline comparison (beam search, k = 5)

# %%
head = metrics[metrics.strategy == "beam5"].pivot_table(index="model", columns="lang", values=cols).round(3)
head = head.reindex(list(MODELS.values()))
head[["bleu", "chrf", "semantic_sim", "context_sim", "distinct_2", "same_language"]]

# %%
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, m in zip(axes, ["chrf", "semantic_sim", "distinct_2", "same_language"]):
    d = metrics[(metrics.strategy == "beam5") & (metrics.lang != "all")]
    sns.barplot(data=d, x="lang", y=m, hue="model", palette=PALETTE, ax=ax, hue_order=list(MODELS.values()))
    ax.set(title=m, xlabel=""); ax.legend().remove()
axes[0].legend(loc="lower left", fontsize=8)
plt.suptitle("Beam search (k=5): per-language comparison"); plt.tight_layout()
plt.savefig(FIG / "comparison_beam.png", dpi=120); plt.show()

# %% [markdown]
# **Reading the table.** mT5 leads on meaning-based relevance (semantic similarity) and on coherence with the
# user's message (context similarity) in both languages, and it is the most diverse under beam search.
# The GRU comes second and the from-scratch Transformer third on these generation metrics.
#
# There is one exception: **Arabic word overlap** (BLEU, chrF). Here the GRU and Transformer match or beat
# mT5. They were trained only on this machine-translated Arabic with a tokenizer built from it, so they
# reproduce its exact phrasing, including MT habits such as `أنا متأكد من أنك ستبلي بلاء حسنا`. Overlap
# metrics reward copying the reference's wording; embedding similarity is less sensitive to it.

# %% [markdown]
# ## 3. Decoding strategies: the relevance-diversity trade-off
#
# Each point is one (model, strategy, language). Moving right = more diverse, moving up = closer in meaning
# to the human reply.

# %%
d = metrics[metrics.lang != "all"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
markers = {"greedy": "o", "beam5": "s", "nucleus": "^"}
for ax, lang in zip(axes, ["en", "ar"]):
    for _, r in d[d.lang == lang].iterrows():
        ax.scatter(r.distinct_2, r.semantic_sim, color=PALETTE[r.model], marker=markers[r.strategy], s=90)
        ax.annotate(r.strategy, (r.distinct_2, r.semantic_sim), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set(title=f"{lang}: diversity vs relevance", xlabel="distinct-2", ylabel="semantic similarity to human reply")
handles = [plt.Line2D([], [], color=c, marker="o", ls="", label=m) for m, c in PALETTE.items()]
axes[0].legend(handles=handles, fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "diversity_vs_relevance.png", dpi=120); plt.show()

# %% [markdown]
# **The trade-off.** For every model, nucleus sampling moves far to the right (3-9x more distinct bigrams)
# but down (less similar to the human reply), and beam search is the most relevant but least diverse.
# mT5 is better on *both* axes: its nucleus samples are about as relevant as the GRU's *beam* outputs.
# The better model, not the decoding trick, is what moves the curve up.

# %% [markdown]
# ## 4. Training cost and model size

# %%
rows = []
for key, name in [("gru_final", "GRU seq2seq"), ("transformer_final", "Transformer (scratch)")]:
    h = json.loads((RUNS_DIR / key / "history.json").read_text())["history"]
    info = json.loads((RUNS_DIR / key / "done.json").read_text())
    rows.append({"model": name, "parameters (M)": info["params"] / 1e6, "trainable from scratch": "yes",
                 "epochs run": len(h["epoch"]), "best epoch": int(np.argmin(h["val_loss"])) + 1,
                 "sec / epoch": np.mean(h["time_s"]), "train minutes": info["train_seconds"] / 60})
mt5 = json.loads((RUNS_DIR / "mt5_final" / "history.json").read_text())
val = [(h["epoch"], h["eval_loss"]) for h in mt5["log_history"] if "eval_loss" in h]
rows.append({"model": "mT5-small (fine-tuned)", "parameters (M)": mt5["params"] / 1e6, "trainable from scratch": "no (pretrained)",
             "epochs run": len(val), "best epoch": int(min(val, key=lambda x: x[1])[0]),
             "sec / epoch": mt5["train_seconds"] / len(val), "train minutes": mt5["train_seconds"] / 60})
cost = pd.DataFrame(rows).set_index("model")
gen_time = metrics[metrics.lang == "all"].pivot_table(index="model", columns="strategy", values="gen_seconds")
cost = cost.join(gen_time.add_prefix("gen sec (2k) "))
cost.round(1)

# %% [markdown]
# Training was done on one RTX 3070 (8 GB). The GRU and Transformer trainings ran **at the same time** on
# that GPU, so their seconds per epoch are inflated by sharing; their *relative* cost is still meaningful.
# mT5's last epoch was also slowed by GPU memory overflowing into system RAM (about 16 min/epoch before that).

# %% [markdown]
# ## 5. Loss curves side by side
#
# Models 1 and 2 share a tokenizer, so their losses are directly comparable. mT5's loss is per mT5 token
# (a different, finer segmentation), so it is shown on its own axis.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for key, name in [("gru_final", "GRU seq2seq"), ("transformer_final", "Transformer (scratch)")]:
    h = json.loads((RUNS_DIR / key / "history.json").read_text())["history"]
    axes[0].plot(h["epoch"], h["train_loss"], ls=":", color=PALETTE[name], label=f"{name} train")
    axes[0].plot(h["epoch"], h["val_loss"], marker="o", color=PALETTE[name], label=f"{name} val")
axes[0].set(title="From-scratch models (shared 16k tokenizer)", xlabel="epoch", ylabel="cross-entropy"); axes[0].legend(fontsize=8)
tr = [(h["epoch"], h["loss"]) for h in mt5["log_history"] if "loss" in h]
axes[1].plot(*zip(*tr), ls=":", color=PALETTE["mT5-small (fine-tuned)"], label="train")
axes[1].plot(*zip(*val), marker="o", color=PALETTE["mT5-small (fine-tuned)"], label="val")
axes[1].set(title="mT5-small (mT5 tokenizer)", xlabel="epoch"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "loss_curves_all.png", dpi=120); plt.show()

# %% [markdown]
# ## 6. Reply length

# %%
fig, ax = plt.subplots(figsize=(8, 4))
human = gens[("gru", "beam5")].response.str.split().str.len()
ax.hist(human, bins=np.arange(0, 40), histtype="step", lw=2, color="k", label="human")
for m, name in MODELS.items():
    ax.hist(gens[(m, "beam5")].hyp.str.split().str.len(), bins=np.arange(0, 40), histtype="step", lw=2,
            color=PALETTE[name], label=name)
ax.set(title="Reply length in words (beam search)", xlabel="words", ylabel="count"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "reply_lengths.png", dpi=120); plt.show()

# %% [markdown]
# ## 7. Qualitative comparison: same input, three models

# %%
def side_by_side(idx, strategy="beam5"):
    base = gens[("gru", strategy)].iloc[idx]
    return {"lang": base.lang, "user": base.history[-1], "human": base.response,
            **{name: gens[(m, strategy)].iloc[idx].hyp for m, name in MODELS.items()}}

rng = np.random.default_rng(7)
pick = list(rng.choice(1000, 6, replace=False)) + list(1000 + rng.choice(1000, 6, replace=False))
pd.DataFrame([side_by_side(i) for i in pick])

# %% [markdown]
# ## 8. Error analysis
#
# ### 8a. Generic replies
# How much of each model's output is taken up by its 10 most frequent replies?

# %%
rows = []
for m, name in MODELS.items():
    for s in STRATEGIES:
        g = gens[(m, s)]
        for lang in ["en", "ar"]:
            vc = g[g.lang == lang].hyp.value_counts()
            rows.append({"model": name, "strategy": s, "lang": lang, "top-10 share": vc.head(10).sum() / vc.sum(),
                         "unique replies": len(vc) / vc.sum()})
gen_df = pd.DataFrame(rows).pivot_table(index=["model", "strategy"], columns="lang", values=["top-10 share", "unique replies"])
human = gens[("gru", "beam5")]
print("human replies -> top-10 share:",
      {l: round(human[human.lang == l].response.value_counts().head(10).sum() / 1000, 3) for l in ["en", "ar"]})
gen_df.round(3)

# %%
for m, name in MODELS.items():
    g = gens[(m, "beam5")]
    print(f"== {name}: most frequent beam-search replies")
    for lang in ["en", "ar"]:
        print(f"   [{lang}]", " || ".join(f"{t} ({c})" for t, c in g[g.lang == lang].hyp.value_counts().head(4).items()))

# %% [markdown]
# ### 8b. Wrong-language replies

# %%
rows = []
for m, name in MODELS.items():
    for s in STRATEGIES:
        g = gens[(m, s)]
        wrong = g[g.hyp.map(detect_lang) != g.lang]
        rows.append({"model": name, "strategy": s, "wrong-language replies": len(wrong)})
        if s == "nucleus" and len(wrong):
            print(f"{name} / nucleus examples:", wrong.head(3)[["history", "hyp"]].map(
                lambda x: x[-1] if isinstance(x, (list, np.ndarray)) else x).values.tolist())
pd.DataFrame(rows).pivot(index="model", columns="strategy", values="wrong-language replies")

# %% [markdown]
# ### 8c. Does performance drop with longer dialogue context?
#
# Semantic similarity (beam search) grouped by the dialogue turn the reply answers: turn 0 replies to the
# opening message; later turns depend on more history.

# %%
from dialogue.metrics import cosine_pairs
rows = []
for m, name in MODELS.items():
    g = gens[(m, "beam5")].copy()
    g["sim"] = cosine_pairs(g.hyp.tolist(), g.response.tolist())
    g["turn_group"] = g.turn.clip(upper=2).map({0: "turn 0", 1: "turn 1", 2: "turn 2+"})
    for (lang, tg), part in g.groupby(["lang", "turn_group"]):
        rows.append({"model": name, "lang": lang, "turn": tg, "semantic_sim": part.sim.mean(), "n": len(part)})
turn_df = pd.DataFrame(rows)
turn_df.pivot_table(index=["lang", "turn"], columns="model", values="semantic_sim").round(3)

# %% [markdown]
# All three models get worse as the conversation goes on. Turn 0 replies (to the opening story) are easiest:
# a generic "What happened?" or "That's great!" often fits. Later turns need the model to use the specific
# details of the conversation. In Arabic, mT5 and the GRU lose about 0.06 from turn 0 to turn 2+ and the
# Transformer loses 0.10. In English all three lose 0.07-0.10. mT5 stays the best model at every turn depth.

# %% [markdown]
# ### 8d. Per-emotion difficulty (mT5, beam search)

# %%
g = gens[("mt5", "beam5")].copy()
g["sim"] = cosine_pairs(g.hyp.tolist(), g.response.tolist())
emo = g.groupby("emotion").sim.mean().sort_values()
fig, ax = plt.subplots(figsize=(12, 3.5))
emo.plot.bar(ax=ax, color="#55A868"); ax.set(title="mT5 semantic similarity by emotion (beam)", ylabel="semantic sim", xlabel="")
plt.tight_layout(); plt.savefig(FIG / "mt5_by_emotion.png", dpi=120); plt.show()

# %% [markdown]
# ## 9. Human evaluation sheet
#
# Automatic metrics are only proxies. The script below exports a **blinded** sheet: 30 English + 30 Arabic
# inputs, with the three models' beam-search replies in random order and no model names. Team members rate
# each reply 1-5 for **relevance**, **coherence** and **fluency**. If the filled sheet exists, the scores are
# aggregated here.

# %%
HE = ROOT / "outputs" / "human_eval"
HE.mkdir(parents=True, exist_ok=True)
sheet_file, key_file, filled_file = HE / "sheet.csv", HE / "key.csv", HE / "sheet_filled.csv"
if not sheet_file.exists():
    rng = np.random.default_rng(123)
    idx = list(rng.choice(1000, 30, replace=False)) + list(1000 + rng.choice(1000, 30, replace=False))
    rows, keys = [], []
    for item, i in enumerate(idx):
        order = rng.permutation(list(MODELS))
        base = gens[("gru", "beam5")].iloc[i]
        for slot, m in zip("ABC", order):
            rows.append({"item": item, "lang": base.lang, "context": " || ".join(base.history), "reply_id": slot,
                         "reply": gens[(m, "beam5")].iloc[i].hyp, "relevance_1to5": "", "coherence_1to5": "", "fluency_1to5": ""})
            keys.append({"item": item, "reply_id": slot, "model": MODELS[m]})
    pd.DataFrame(rows).to_csv(sheet_file, index=False, encoding="utf-8-sig")
    pd.DataFrame(keys).to_csv(key_file, index=False)
print("sheet:", sheet_file)
if filled_file.exists():
    he = pd.read_csv(filled_file).merge(pd.read_csv(key_file), on=["item", "reply_id"])
    display(he.groupby(["model", "lang"])[["relevance_1to5", "coherence_1to5", "fluency_1to5"]].mean().round(2))
else:
    print("no ratings yet: fill the sheet and save it as", filled_file.name)

# %% [markdown]
# ## 10. Discussion
#
# **Which model achieved the best results?** **mT5-small (fine-tuned)**. With beam search it has the highest
# semantic similarity to the human reply (0.349 vs 0.325 GRU and 0.296 Transformer), the highest context
# similarity (0.298 vs 0.240 and 0.213), and the highest distinct-2 (0.124 vs 0.090 and 0.043). On relevance
# and coherence it wins in both languages and under every decoding strategy. On diversity it wins with greedy
# and beam search; with nucleus sampling all three models are similarly diverse (distinct-2 0.40-0.44, GRU
# slightly highest). The exception is Arabic word overlap (BLEU/chrF), explained above.
#
# **How did the traditional model compare with the Transformer-based models?** Surprisingly, the GRU
# produced **better replies than our from-scratch Transformer**, even though the Transformer has lower
# perplexity (English 36.9 vs 40.7). The Transformer's replies are much more generic: its top-10 replies
# cover over 40% of beam outputs, against about 25% for the GRU. Likely reasons:
# 1. **Small data.** A recurrent network builds in sequential order, while a Transformer has to learn it from
#    data. With only ~61k pairs that is a disadvantage. The Transformer also overfits more (larger train/val gap).
# 2. **Selecting by loss.** We kept the checkpoint with the best validation loss, and loss does not penalise
#    a model whose most probable reply is generic.
#
# **How did the pretrained model compare with the others?** It is clearly the best, after only 5 epochs.
# It starts with knowledge of both languages from mC4 and only had to learn the reply format and the
# empathetic style. It uses the dialogue history much better (context similarity +24% over the GRU) and
# remains the best model at every turn depth.
#
# **What effect did the architecture have on the outputs?**
#
# | Model | Typical output | Why |
# |---|---|---|
# | GRU + attention | short, safe, sometimes on-topic thanks to copying (attention to the topic word) | attention lets it copy salient words |
# | Transformer (scratch) | very generic, the same reply for many inputs | strong decoder language model, weak use of the history |
# | mT5 | most specific and varied, follows up on details | pretrained representations of both languages |
#
# All three reply in the input's language more than 99.8% of the time. The shared vocabulary and the script
# of the input are enough, without language tags.
#
# **How did training time and computational requirements differ?**
#
# | | GRU | Transformer | mT5 |
# |---|---|---|---|
# | Parameters | 6.3M | 30.3M | 300M |
# | Training | 52 min (14 epochs) | 26 min (14 epochs) | 108 min (5 epochs) |
# | Bottleneck | sequential time steps (GPU only ~30% busy) | O(n²) attention, but parallel | GPU memory: 250k-way output layer |
# | Beam search, 2k replies | 60 s | 210 s (no KV cache) | 317 s |
#
# The Transformer trains fastest per epoch despite being 5x larger, because it processes all positions in
# parallel. mT5 needed memory-saving measures (Adafactor, bf16 autocast, gradient accumulation, small
# evaluation batches) to fit in 8 GB.
#
# **What were the main challenges?**
# 1. **Data.** The Hugging Face Arabic copy we found first had wrong emotion labels. The Arabic corpus is a
#    translation of English train, so cross-lingual leakage had to be removed by alignment. ~1.5% of Arabic
#    replies were untranslated.
# 2. **GPU memory.** On a shared 8 GB GPU, running out of memory does not crash on Windows: the overflow goes
#    to system RAM and training silently slows down several times. Our first mT5 attempt and the concurrent
#    sweeps hit this.
# 3. **Evaluation.** Dialogue has many valid replies, so no single metric is trustworthy. We combined overlap,
#    embedding similarity, diversity and language checks, and prepared a blinded human-evaluation sheet.
# 4. **A logging bug.** Early stopping exited before saving the last epoch to the history file. It was fixed,
#    and the two affected epochs were restored from the printed training log (`tools/recover_history.py`).
#
# **What limitations were observed in each model?**
# - *GRU:* generic replies under beam search; slow sequential training and decoding; the 3-epoch sweep
#   favoured the smallest model.
# - *Transformer (scratch):* the most generic replies and the weakest use of context; overfitting; slow
#   decoding without a KV cache.
# - *mT5:* 10x more parameters (about 43% of them in the embedding of 250k tokens, most of which our data never
#   uses); slowest to train and decode; greedy decoding repeats phrases; still somewhat generic in Arabic
#   ("أنا متأكد من أنك ستبلي بلاء حسنا").
# - *All models:* trained on machine-translated MSA, so they reproduce MT errors (`هذا بارد` for "that's cool")
#   and do not handle dialects. Automatic metrics are only proxies for human judgement.

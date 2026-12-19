# %% [markdown]
# # 02 · Preprocessing and tokenization
#
# This notebook turns the raw data into training examples (requirement **4.2**) and builds the tokenizer
# for the two from-scratch models (requirement **4.3**).
#
# **What one training example looks like**
#
# ```
# history  : ["I failed my driving test today.", "Oh no! What happened?", "I panicked at the roundabout."]
# response : "That's understandable, roundabouts are scary. You'll pass next time!"
# ```
#
# The bot always plays the *listener* of the original conversation. The **history** holds up to the last
# 3 turns (the current user message plus at most one earlier exchange). This is how we "represent the
# dialogue context": the turns are concatenated with a separator token `<sep>`, and the encoder reads them as
# one sequence.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from dialogue.data import PROCESSED_DIR, arabic_pairs, english_pairs, script_ratio

FIG = ROOT / "outputs" / "figures"
sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 110)
MAX_HISTORY = 3

# %% [markdown]
# ## 1. Build (history -> response) pairs
#
# Cleaning applied while building (see `src/dialogue/data.py`):
#
# | Step | English | Arabic | Why |
# |---|---|---|---|
# | Undo `_comma_` escaping | yes | - | dataset artefact |
# | Unicode NFKC + whitespace normalisation | yes | yes | one representation per character |
# | Remove tatweel `ـ` | - | yes | decorative, carries no meaning |
# | Remove diacritics | - | yes | rare and inconsistent in MT output |
# | Lower-casing | **no** | - | we generate text, so case is part of the output |
# | Remove punctuation | **no** | **no** | `?` and `!` carry meaning; 36% of replies are questions |
# | Unify alef forms (أ إ آ -> ا) | - | **no** | would make the model *write* misspelled Arabic |
# | Stop-word removal / stemming | **no** | **no** | these are for classification, not generation; the model must produce function words |
#
# The assignment warns against blind normalisation. The rule we follow: **anything we remove from the
# input, the model also cannot produce in its output.**

# %%
en = english_pairs(MAX_HISTORY)
ar = arabic_pairs(MAX_HISTORY)
print("English pairs per split:", en.split.value_counts().to_dict())
print("Arabic  pairs per split:", ar.split.value_counts().to_dict())
en.sample(3, random_state=0)[["history", "response"]]

# %% [markdown]
# ## 2. Filtering

# %%
log = []
def step(name, df_before, df_after, lang):
    log.append({"lang": lang, "step": name, "removed": len(df_before) - len(df_after), "remaining": len(df_after)})
    return df_after

# --- Arabic: remove untranslated / non-linguistic pairs ---------------------------------------
latin = lambda t: script_ratio(t)[1]
has_letters = lambda t: sum(script_ratio(t)) > 0
bad_hist = ar.history.map(lambda h: any(latin(t) > 0.5 for t in h))
ar = step("history turn mostly Latin (untranslated)", ar, ar[~bad_hist], "ar")
ar = step("response mostly Latin (untranslated)", ar, ar[ar.response.map(latin) <= 0.5], "ar")
ar = step("response has no letters (e.g. '4')", ar, ar[ar.response.map(has_letters)], "ar")
en = step("response has no letters", en, en[en.response.map(has_letters)], "en")

# --- Exact duplicates inside training data ------------------------------------------------------
for lang, df in [("en", en), ("ar", ar)]:
    dup = (df.split == "train") & df.duplicated(["context", "response"])
    df2 = step("duplicate (context, response) in train", df, df[~dup], lang)
    if lang == "en": en = df2
    else: ar = df2

pd.DataFrame(log)

# %% [markdown]
# ### Leakage control
#
# Two kinds of leakage could make our test scores look better than they really are:
#
# 1. **Cross-lingual leakage.** The Arabic data is a translation of English *train*. If an Arabic test
#    conversation's English original stays in English train, a multilingual model can recall it. So we
#    **remove those English conversations from English train**, using the alignment from notebook 01.
# 2. **Exact overlap.** A test example whose (context, response) also appears in train is a free point.
#    Removing these from valid and test keeps evaluation honest.

# %%
held_out_en = set(c for cs in ar[ar.split != "train"].en_convs for c in cs)
leak = (en.split == "train") & en.conv_id.isin(held_out_en)
print(f"removed {leak.sum():,} English train pairs from {en[leak].conv_id.nunique():,} conversations "
      f"whose Arabic translation is in Arabic valid/test")
en = en[~leak]

for name, df in [("en", en), ("ar", ar)]:
    train_keys = set(zip(df[df.split == "train"].context, df[df.split == "train"].response))
    overlap = (df.split != "train") & pd.Series([k in train_keys for k in zip(df.context, df.response)], index=df.index)
    print(f"{name}: {overlap.sum()} valid/test pairs also found in train -> removed")
    if name == "en": en = df[~overlap]
    else: ar = df[~overlap]

# %%
data = pd.concat([en, ar], ignore_index=True)[["lang", "split", "conv_id", "turn", "emotion",
                                               "history", "context", "response"]]
summary = data.groupby(["split", "lang"]).size().unstack().loc[["train", "valid", "test"]]
summary["total"] = summary.sum(axis=1)
summary

# %%
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
for split in ["train", "valid", "test"]:
    part = data[data.split == split].reset_index(drop=True)
    part.to_parquet(PROCESSED_DIR / f"{split}.parquet")
print("saved to", PROCESSED_DIR)

# %% [markdown]
# ### A fixed evaluation subset
#
# Test **loss and perplexity** are computed on the full test set. **Generation** (beam search for three
# models, several decoding strategies) is much slower, so text-generation metrics use a fixed random subset
# of **1,000 English + 1,000 Arabic** test examples. Every model is scored on exactly the same 2,000 inputs.

# %%
test = data[data.split == "test"].reset_index(drop=True)
eval_subset = pd.concat([g.sample(1000, random_state=42) for _, g in test.groupby("lang")]).reset_index(drop=True)
eval_subset.to_parquet(PROCESSED_DIR / "test_eval_subset.parquet")
eval_subset.lang.value_counts()

# %% [markdown]
# ## 3. Tokenization for the from-scratch models
#
# A tokenizer splits text into units and maps each unit to an integer id. Options:
#
# | Approach | Unit | Problem for us |
# |---|---|---|
# | Word-level | whitespace words | huge vocabulary; Arabic's attached prefixes and suffixes create endless word forms -> many `<unk>` |
# | Character-level | characters | no `<unk>`, but sequences get ~5x longer; GRUs forget, attention gets slow |
# | **Subword** (BPE / Unigram) | frequent pieces of words | the middle ground: common words stay whole, rare words split into known pieces |
#
# We use **SentencePiece with the Unigram model** (Kudo, 2018), trained on English + Arabic **train**
# text only (never valid or test), with a **joint 16k vocabulary**:
#
# - SentencePiece treats the text as a raw character stream, with spaces encoded as `▁`. It needs no
#   language-specific pre-tokenizer, which suits Arabic, and decoding is lossless.
# - *Unigram* starts from a large vocabulary of candidate pieces and repeatedly removes the pieces that
#   increase the corpus likelihood the least. *BPE* goes the other way: it starts from characters and merges
#   the most frequent adjacent pair. Both work well; Unigram can also sample segmentations.
# - **Joint vocabulary:** one id space for both languages, so one network can read and write either.
#   Arabic and Latin scripts share almost no pieces, so the two languages split the vocabulary naturally.
#
# **Special tokens:** `<pad>`=0 (fills short sequences in a batch), `<unk>`=1, `<s>`=2 (starts decoding),
# `</s>`=3 (end of sequence; the decoder learns to emit it to stop), `<sep>` (turn boundary in the history).

# %%
from dialogue.tokenizer import SubwordTokenizer, train_sentencepiece

train = data[data.split == "train"]
utterances = pd.unique(pd.Series([t for h in train.history for t in h] + train.response.tolist()))
print(f"{len(utterances):,} unique training utterances used to train SentencePiece")
TOK_PREFIX = ROOT / "outputs" / "tokenizer" / "spm_joint16k"
train_sentencepiece(list(utterances), TOK_PREFIX, vocab_size=16000, model_type="unigram")
tok = SubwordTokenizer(str(TOK_PREFIX) + ".model")
print("vocab size:", tok.vocab_size, "| special ids:", dict(pad=tok.pad_id, unk=tok.unk_id, bos=tok.bos_id,
      eos=tok.eos_id, sep=tok.sep_id))

# %%
pieces = [tok.sp.id_to_piece(i) for i in range(tok.vocab_size)]
n_ar = sum(bool(script_ratio(p)[0]) for p in pieces)
n_la = sum(bool(script_ratio(p)[1]) for p in pieces)
print(f"vocabulary: {n_ar:,} Arabic-script pieces, {n_la:,} Latin-script pieces, "
      f"{tok.vocab_size - n_ar - n_la:,} other (punctuation, digits, specials)")

# %% [markdown]
# ### How words get split

# %%
examples = [
    "I'm so sorry to hear that, did you talk to her about it?",
    "Congratulations! That's an unbelievable accomplishment.",
    "أنا آسف جدا لسماع ذلك، هل تحدثت معها؟",
    "وسيكتبونها غدا إن شاء الله",
    "هذا رائع! تهانينا على النجاح",
]
for s in examples:
    print(s, "\n   ->", " ".join(tok.pieces(s)), "\n")

# %% [markdown]
# ### Comparison with a word-level vocabulary
#
# Suppose we instead built a word vocabulary from the training data, keeping words seen at least twice.
# How many **validation** words would be unknown?

# %%
from collections import Counter
valid = data[data.split == "valid"]
rows = []
for lang in ["en", "ar"]:
    tr_words = Counter(w for t in train[train.lang == lang].response for w in t.split())
    tr_words.update(w for h in train[train.lang == lang].history for t in h for w in t.split())
    vocab = {w for w, c in tr_words.items() if c >= 2}
    va_words = [w for t in valid[valid.lang == lang].response for w in t.split()]
    oov = np.mean([w not in vocab for w in va_words])
    va_text = valid[valid.lang == lang].response
    n_words = sum(len(t.split()) for t in va_text)
    n_pieces = sum(len(tok.sp.encode(t)) for t in va_text)
    n_unk = sum(tok.sp.encode(t).count(tok.unk_id) for t in va_text)
    rows.append({"lang": lang, "word vocab size (freq>=2)": len(vocab), "word-level OOV rate": f"{oov:.1%}",
                 "subword <unk> rate": f"{n_unk / n_pieces:.2%}", "subword pieces per word (fertility)": round(n_pieces / n_words, 2)})
pd.DataFrame(rows).set_index("lang")

# %% [markdown]
# - A word-level vocabulary leaves several percent of validation words unknown, and Arabic suffers more:
#   every unseen combination of prefix + stem + suffix is a new "word".
# - The subword tokenizer has **zero** unknowns: any word can be built from smaller pieces, down to single
#   characters if needed.
# - **Fertility** (pieces per word) is about 1.3 for both languages: most frequent words are kept whole,
#   and only rarer or morphologically complex words (`وسيكتبونها` -> `▁وسي كتب ون ها`) are split. The 16k
#   vocabulary is shared fairly (about 9.5k Arabic pieces, 6.3k Latin), so neither language is starved.

# %% [markdown]
# ### Choosing maximum lengths
#
# Every batch is padded to its longest member, so rare very long examples waste memory and slow down
# training. We pick limits that cover about 99% of examples. Histories are truncated **from the left**
# (oldest tokens dropped, the latest user message is kept); responses are truncated from the right.

# %%
src_len = train.history.map(lambda h: len(tok.encode_history(h, 10_000)))
tgt_len = train.response.map(lambda r: len(tok.encode_response(r, 10_000)))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, L, name, cut in [(axes[0], src_len, "history (source)", 128), (axes[1], tgt_len, "response (target)", 48)]:
    for lang, c in [("en", "#4C72B0"), ("ar", "#DD8452")]:
        ax.hist(L[train.lang == lang], bins=60, alpha=.6, color=c, label=lang)
    ax.axvline(cut, color="k", ls="--", label=f"max = {cut}")
    ax.set(title=f"Subword length: {name}", xlabel="tokens"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "token_lengths.png", dpi=120); plt.show()
print(f"source <= 128 tokens: {(src_len <= 128).mean():.2%}   target <= 48 tokens: {(tgt_len <= 48).mean():.2%}")

# %% [markdown]
# ### From text to tensors
#
# The final step converts examples into padded integer tensors. Short sequences are filled with `<pad>`=0.
# Later, the models use **masks** so that padding is never attended to and never counted in the loss.

# %%
import torch
from dialogue.training import DialogueDataset, make_collate
mini = data[data.split == "train"].groupby("lang").head(2)
ds = DialogueDataset(mini, tok, max_src=128, max_tgt=48)
src, tgt = make_collate(tok.pad_id)([ds[i] for i in range(len(ds))])
print("src shape", tuple(src.shape), "tgt shape", tuple(tgt.shape))
print("first target row:", tgt[0].tolist())
print("decoded         :", tok.decode(tgt[0, 1:]))

# %% [markdown]
# ### The pretrained model's tokenizer (mT5)
#
# Model 3 (mT5) must use **its own** tokenizer: its embeddings were trained with those ids. mT5 also uses
# SentencePiece Unigram, but with a **250k** vocabulary trained on 101 languages (the mC4 corpus).

# %%
from transformers import AutoTokenizer
mt5_tok = AutoTokenizer.from_pretrained("google/mt5-small")
rows = []
for s in examples:
    rows.append({"text": s, "ours (16k joint)": len(tok.pieces(s)), "mT5 (250k)": len(mt5_tok.tokenize(s))})
    print(s, "\n   mT5 ->", " ".join(mt5_tok.tokenize(s)), "\n")
pd.DataFrame(rows)

# %%
rows = []
for lang in ["en", "ar"]:
    va_text = valid[valid.lang == lang].response.head(2000)
    n_words = sum(len(t.split()) for t in va_text)
    rows.append({"lang": lang,
                 "ours: pieces/word": round(sum(len(tok.sp.encode(t)) for t in va_text) / n_words, 2),
                 "mT5: pieces/word": round(sum(len(mt5_tok.tokenize(t)) for t in va_text) / n_words, 2)})
pd.DataFrame(rows).set_index("lang")

# %% [markdown]
# **Observation:** on our data mT5 needs **2.14 pieces per Arabic word versus 1.32 for ours** (and 1.46 vs
# 1.30 for English). Its vocabulary is spread across 101 languages, so frequent words from *our* domain
# (`رائع`, `تهانينا`, `Congratulations`) are not always single pieces. Arabic sequences are therefore ~60%
# longer for mT5, so we give it a larger target length (64 instead of 48).
#
# **Differences between the tokenizers**
#
# | | Ours (models 1 and 2) | mT5 (model 3) |
# |---|---|---|
# | Algorithm | SentencePiece Unigram | SentencePiece Unigram |
# | Trained on | our ~70k training utterances (EN+AR) | mC4, 101 languages, billions of words |
# | Vocabulary | 16,000 | 250,112 |
# | Embedding parameters (d=256 / d=512) | 4.1M | 128M (most of mT5-small's 300M parameters!) |
# | Behaviour | tuned to this domain; frequent dialogue words are single pieces | general-purpose; also covers words our data never uses |
#
# Our tokenizer is small and specialised, which keeps the from-scratch models small. mT5's vocabulary is
# huge because it must cover 101 languages. Most of it is never used by our data, but it is the price of
# transfer learning.

# %% [markdown]
# # 01 · Dataset selection and exploration
#
# **Task:** multilingual neural dialogue generation. Given a user message (plus the previous turns),
# the system generates a reply **in the same language as the input**. We support **English** and **Arabic**.
#
# **Domain:** emotional, everyday conversations. A person describes something that happened to them,
# and the bot replies as an empathetic listener.
#
# ### Why these two datasets?
#
# | | English | Arabic |
# |---|---|---|
# | Dataset | **EmpatheticDialogues** (Rashkin et al., 2019) | **Arabic Empathetic Conversations** (Naous et al., 2020) |
# | Source | Original ParlAI release (`dl.fbaipublicfiles.com`) | Hugging Face `arbml/Empathetic_Chatbot` |
# | Format | Full conversations, official train/valid/test | Flat (context, response, emotion) pairs, no splits |
# | Size | ~25k conversations | ~36.6k pairs |
#
# The Arabic set is a machine translation of EmpatheticDialogues that was then filtered (we show below
# that it covers the English **train** split only). So both languages
# cover **the same domain and the same 32 emotion labels**. That matters for a fair comparison: if the
# model is better in one language, it is not because that language had easier conversations.
#
# This notebook covers requirement **4.1**: load and explore the data, find missing / duplicated /
# badly formatted samples, visualise its characteristics, and discuss its limitations and biases.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from dialogue.data import (ED_DIR, EMOTIONS, clean_arabic, clean_english, load_raw_arabic,
                           load_raw_english, reconstruct_arabic_conversations, script_ratio)

FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 120)

# %% [markdown]
# ## 1. English: EmpatheticDialogues
#
# Each row of the csv is **one utterance**. Utterances with the same `conv_id` form a conversation, in
# `utterance_idx` order. `context` is the emotion label and `prompt` is the situation the speaker wrote
# before chatting. The dataset authors replaced commas inside text with the token `_comma_` so the file
# could stay comma-separated without quoting.

# %%
en_raw = {s: load_raw_english(s) for s in ["train", "valid", "test"]}
en_all = pd.concat(en_raw.values(), ignore_index=True)
en_all.head(6)[["conv_id", "utterance_idx", "context", "speaker_idx", "utterance"]]

# %% [markdown]
# ### Integrity checks: malformed lines, missing values, duplicates

# %%
def count_malformed(split):
    with open(ED_DIR / f"{split}.csv", encoding="utf-8") as f:
        next(f)
        lines = f.readlines()
    return len(lines), sum(len(l.rstrip("\n").split(",")) < 8 for l in lines), \
        sum(len(l.rstrip("\n").split(",")) > 8 for l in lines)

rows = []
for s, df in en_raw.items():
    n_lines, short, extra = count_malformed(s)
    rows.append({
        "split": s, "csv lines": n_lines, "lines with <8 fields (dropped)": short,
        "lines with >8 fields (extra cols ignored)": extra,
        "utterances": len(df), "conversations": df.conv_id.nunique(),
        "empty utterances": int((df.utterance.str.strip() == "").sum()),
        "duplicate rows": int(df.duplicated(["conv_id", "utterance_idx"]).sum()),
        "rows with _comma_": int(df.utterance.str.contains("_comma_").sum()),
    })
pd.DataFrame(rows).set_index("split")

# %% [markdown]
# Turn-taking check: a well-formed conversation alternates speaker -> listener -> speaker -> ...
# A conversation with a gap in `utterance_idx`, or with the same speaker twice in a row, is a formatting problem.

# %%
def conv_problems(df):
    probs = {"gap_in_idx": 0, "same_speaker_twice": 0}
    for _, c in df.groupby("conv_id"):
        c = c.sort_values("utterance_idx")
        idx = c.utterance_idx.tolist()
        if idx != list(range(1, len(idx) + 1)):
            probs["gap_in_idx"] += 1
        sp = c.speaker_idx.tolist()
        if any(a == b for a, b in zip(sp, sp[1:])):
            probs["same_speaker_twice"] += 1
    return probs

pd.DataFrame({s: conv_problems(df) for s, df in en_raw.items()})

# %%
conv_len = en_all.groupby("conv_id").size()
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
conv_len.value_counts().sort_index().plot.bar(ax=axes[0], color="#4C72B0")
axes[0].set(title="English: utterances per conversation", xlabel="utterances", ylabel="conversations")
emo = en_all.drop_duplicates("conv_id").context.value_counts()
emo.plot.bar(ax=axes[1], color="#4C72B0")
axes[1].set(title="English: conversations per emotion label", xlabel="")
axes[1].tick_params(axis="x", labelsize=8)
plt.tight_layout(); plt.savefig(FIG / "en_conv_len_emotions.png", dpi=120); plt.show()
print("emotion imbalance (max/min):", round(emo.max() / emo.min(), 2))

# %% [markdown]
# ## 2. Arabic: Arabic Empathetic Conversations
#
# The same data is on Hugging Face twice: `arbml/arabic_empathetic_conversations` and `arbml/Empathetic_Chatbot`.
# We first downloaded the former, then noticed its emotion ids did not match the English labels of the same
# conversations. The check below shows the two files have identical text, but only `Empathetic_Chatbot`
# stores the label **names**. Its labels agree with English: the first conversation (fireworks with a best
# friend) is `sentimental` in both. So we use `Empathetic_Chatbot`.
#
# **Lesson:** check the labels against the source before trusting them.

# %%
other = pd.read_parquet(ROOT / "data" / "raw" / "arabic_ed.parquet")
ar_raw = load_raw_arabic()
print("same contexts :", (other.context.values == ar_raw.context.values).all())
print("same responses:", (other.response.values == ar_raw.response.values).all())
print("first conversation  | English label:", en_raw["train"].context.iloc[0],
      "| Empathetic_Chatbot:", ar_raw.emotion.iloc[0],
      "| arabic_empathetic_conversations id:", other.label.iloc[0], "->", EMOTIONS[other.label.iloc[0]])
print(ar_raw.shape)
ar_raw.head(6)

# %%
ar_checks = {
    "pairs": len(ar_raw),
    "missing context": int(ar_raw.context.isna().sum()),
    "missing response": int(ar_raw.response.isna().sum()),
    "empty context": int((ar_raw.context.str.strip() == "").sum()),
    "empty response": int((ar_raw.response.str.strip() == "").sum()),
    "exact duplicate pairs": int(ar_raw.duplicated(["context", "response"]).sum()),
    "duplicate responses (any context)": int(ar_raw.response.duplicated().sum()),
}
ratios = ar_raw.response.map(lambda t: script_ratio(t)[1])
ar_checks["responses with any Latin letters"] = int((ratios > 0).sum())
ar_checks["responses mostly Latin (>50%)"] = int((ratios > 0.5).sum())
ar_checks["texts with tatweel"] = int(ar_raw.context.str.contains("ـ").sum() + ar_raw.response.str.contains("ـ").sum())
ar_checks["texts with diacritics"] = int(ar_raw.context.str.contains(r"[ً-ْ]").sum() + ar_raw.response.str.contains(r"[ً-ْ]").sum())
pd.Series(ar_checks).to_frame("count")

# %% [markdown]
# Examples of responses that contain Latin letters (untranslated words, names, or MT leftovers):

# %%
ar_raw[ratios > 0][["context", "response"]].head(8)

# %% [markdown]
# Examples of exact duplicate pairs:

# %%
dups = ar_raw[ar_raw.duplicated(["context", "response"], keep=False)]
dups.sort_values("context").head(8)[["context", "response", "emotion"]]

# %% [markdown]
# ### Recovering conversations from the flat Arabic pairs
#
# The Arabic file has no conversation id. Looking at the first rows, though, consecutive pairs clearly
# continue the same conversation, and they share the same emotion label. So we start a new conversation
# every time the label changes.
#
# Why bother?
# 1. **Context:** we want to feed the previous turns as dialogue history, like for English.
# 2. **No leakage:** if we split rows at random, turn 1 of a conversation could be in train and turn 2 in
#    test. The model would then be tested on a conversation it has partly seen. We must split **by conversation**.
#
# Known limitation: two neighbouring conversations with the same emotion (chance about 1/32) get merged.

# %%
ar_raw["conv_id"] = reconstruct_arabic_conversations(ar_raw)
ar_conv_len = ar_raw.groupby("conv_id").size()
print("reconstructed conversations:", ar_raw.conv_id.nunique())
print("pairs per conversation:\n", ar_conv_len.value_counts().sort_index().to_string())

# %% [markdown]
# Does the Arabic file follow the English file order? Compare the first and the last pairs with the first
# and last conversations of the English **train** split:

# %%
first_en = en_raw["train"].groupby("conv_id", sort=False).head(2)
first_en = first_en.assign(utterance=first_en.utterance.map(clean_english))
display(pd.concat([first_en.head(4), first_en.tail(2)])[["conv_id", "context", "utterance"]])
display(pd.concat([ar_raw.head(2), ar_raw.tail(1)])[["context", "response", "emotion"]])

# %% [markdown]
# The Arabic file starts with the first English **train** conversation and ends with the last one
# ("I woke up this morning to my wife telling me she's pregnant!"). So the Arabic data is a translation of
# **English train only**.
#
# This matters for evaluation. If we split Arabic at random, an Arabic *test* conversation would have its
# English original in the English *training* data. A multilingual model (especially the pretrained mT5,
# which already knows how to translate) could then "remember" the answer across languages. That is
# **cross-lingual leakage**.
#
# To prevent it, we align every Arabic pair with the English conversation it was translated from
# (`align_arabic_to_english` in `src/dialogue/data.py`):
#
# 1. Group English train conversations into runs of consecutive conversations with the same emotion
#    (the same grouping our Arabic blocks have).
# 2. Align the two label sequences with `difflib.SequenceMatcher` (some English conversations were removed
#    by the Arabic dataset's filtering, so the sequences are not identical).
# 3. Inside each aligned block, cut it back into single conversations using the English conversation lengths.
#
# In notebook 02 we then **remove from English train every conversation whose Arabic translation is in
# Arabic valid or test.**

# %%
from dialogue.data import align_arabic_to_english
aligned = align_arabic_to_english(ar_raw, en_raw["train"])
exact = aligned.conv_id.str.startswith("ar:")
print(f"Arabic pairs mapped to exactly one English conversation: {exact.mean():.2%}")
print(f"Arabic conversations after alignment: {aligned.conv_id.nunique():,} "
      f"(vs {ar_raw.conv_id.nunique():,} label blocks)")
print(f"English train conversations with an Arabic translation: "
      f"{len(set(c for cs in aligned.en_convs for c in cs)):,} / {en_raw['train'].conv_id.nunique():,}")
aligned.groupby("conv_id").size().value_counts().sort_index().rename("pairs per conversation").to_frame().T

# %% [markdown]
# ## 3. Text length (in whitespace words)

# %%
en_utt = en_all.utterance.map(clean_english)
en_len = en_utt.str.split().str.len()
en_listener_len = en_utt[en_all.speaker_idx != en_all.groupby("conv_id").speaker_idx.transform("first")].str.split().str.len()
ar_ctx_len = ar_raw.context.str.split().str.len()
ar_resp_len = ar_raw.response.str.split().str.len()

fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=False)
bins = np.arange(0, 80, 2)
axes[0].hist(en_len, bins=bins, alpha=.6, label="English: all utterances")
axes[0].hist(ar_ctx_len, bins=bins, alpha=.6, label="Arabic: contexts")
axes[0].set(title="Input length", xlabel="words", ylabel="count"); axes[0].legend()
axes[1].hist(en_listener_len, bins=bins, alpha=.6, label="English: listener replies")
axes[1].hist(ar_resp_len, bins=bins, alpha=.6, label="Arabic: responses")
axes[1].set(title="Response length", xlabel="words"); axes[1].legend()
plt.tight_layout(); plt.savefig(FIG / "length_distributions.png", dpi=120); plt.show()

pd.DataFrame({
    "EN utterance": en_len.describe(percentiles=[.5, .9, .95, .99]),
    "EN listener reply": en_listener_len.describe(percentiles=[.5, .9, .95, .99]),
    "AR context": ar_ctx_len.describe(percentiles=[.5, .9, .95, .99]),
    "AR response": ar_resp_len.describe(percentiles=[.5, .9, .95, .99]),
}).round(1)

# %% [markdown]
# Arabic texts have **fewer words** than their English originals. That is expected: Arabic attaches
# conjunctions, prepositions, articles and object pronouns to the word itself (`وسأخبرك` = "and I will tell you").
# This is our first hint that **word-level** vocabularies would be a bad fit for Arabic (see notebook 02).

# %% [markdown]
# ## 4. How generic are the replies?
#
# A classic failure of dialogue models is the "generic reply": the model learns that something like
# "That's great!" is a safe answer to almost anything. If such replies are very common in the training
# data, the model will over-produce them. Let's see the most frequent replies and first words.

# %%
en_listener = en_utt[en_all.speaker_idx != en_all.groupby("conv_id").speaker_idx.transform("first")]
top = pd.DataFrame({
    "English reply": en_listener.value_counts().head(12).index,
    "count (EN)": en_listener.value_counts().head(12).values,
    "Arabic reply": ar_raw.response.value_counts().head(12).index,
    "count (AR)": ar_raw.response.value_counts().head(12).values,
})
top

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
en_first = en_listener.str.split().str[0].str.lower().value_counts().head(15)
ar_first = ar_raw.response.str.split().str[0].value_counts().head(15)
en_first.plot.barh(ax=axes[0], color="#4C72B0"); axes[0].invert_yaxis(); axes[0].set(title="English: first word of replies")
ar_first.plot.barh(ax=axes[1], color="#DD8452"); axes[1].invert_yaxis(); axes[1].set(title="Arabic: first word of replies")
plt.tight_layout(); plt.savefig(FIG / "reply_first_words.png", dpi=120); plt.show()

q_en = en_listener.str.contains(r"\?").mean()
q_ar = ar_raw.response.str.contains(r"[?؟]").mean()
print(f"replies containing a question mark: EN {q_en:.1%}   AR {q_ar:.1%}")

# %% [markdown]
# ## 5. Vocabulary size and word frequency (Zipf's law)

# %%
from collections import Counter
en_counts = Counter(w for t in en_utt for w in t.lower().split())
ar_counts = Counter(w for t in pd.concat([ar_raw.context, ar_raw.response]) for w in t.split())
fig, ax = plt.subplots(figsize=(7, 4))
for name, c in [("English", en_counts), ("Arabic", ar_counts)]:
    freqs = np.array(sorted(c.values(), reverse=True))
    ax.loglog(np.arange(1, len(freqs) + 1), freqs, label=name)
ax.set(title="Word frequency vs rank (log-log)", xlabel="rank", ylabel="frequency"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "zipf.png", dpi=120); plt.show()
for name, c in [("English", en_counts), ("Arabic", ar_counts)]:
    total = sum(c.values()); singletons = sum(1 for v in c.values() if v == 1)
    print(f"{name}: {total:,} tokens, {len(c):,} word types, {singletons:,} appear once ({singletons/len(c):.0%} of types)")

# %% [markdown]
# Arabic has **more distinct word types from fewer tokens**, and a larger share of words that appear only once.
# With a word-level vocabulary capped at, say, 20k words, many Arabic words would become `<unk>`.
# Subword tokenization (notebook 02) fixes this.

# %% [markdown]
# ## 6. Summary, limitations and biases
#
# **Data quality findings**
# - English: no missing values, no duplicate rows, no broken turn-taking. Commas are escaped as `_comma_`
#   (about a quarter of the train rows). valid/test lines carry extra candidate columns that we ignore.
# - Arabic: no missing values; a handful of exact duplicate pairs and a few junk pairs (e.g. context `5`,
#   response `4`). About 3% of responses contain Latin letters and about 1.5% are **untranslated English**.
#   These are removed in notebook 02 because they would teach the model to answer Arabic input in English.
# - Arabic diacritics (mostly tanween `ًا`) appear inconsistently and tatweel appears rarely; we strip both.
# - The Arabic labels of `arabic_empathetic_conversations` are wrong; `Empathetic_Chatbot` is correct.
#
# **Limitations and biases**
# 1. **Machine-translated Arabic.** The Arabic is MT output, not natural Arabic. It contains literal
#    translations of English idioms: "that's cool" became `هذا بارد` ("this is cold", temperature).
#    A model trained on it will learn these errors, and our Arabic references contain them too.
# 2. **Modern Standard Arabic only.** No dialects (Egyptian, Gulf, Levantine...), even though people
#    actually chat in dialect. Results do not carry over to dialectal input.
# 3. **Cultural bias.** All conversations come from US crowd workers (Amazon Mechanical Turk). Topics
#    (Thanksgiving, the Eagles, school proms) are American; Arabic speakers would talk about different things.
# 4. **Less Arabic data.** About 36.6k Arabic pairs vs about 51k English pairs, all from one source split.
# 5. **Emotion imbalance.** Emotions are fairly balanced (largest / smallest about 2.7x), so this is minor.
# 6. **Generic replies.** "What happened?", "Why is that?" and "I'm sorry to hear that" dominate. About 36%
#    of replies are questions in both languages. Models will tend to over-produce these safe replies.
# 7. **Short conversations.** Most conversations have only 2 exchanges, so "long context" is limited.

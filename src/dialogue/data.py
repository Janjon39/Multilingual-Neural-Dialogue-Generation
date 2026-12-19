"""Loading, cleaning and pairing the English and Arabic EmpatheticDialogues data.

Two sources are used:

* English  - EmpatheticDialogues (Rashkin et al., 2019), the original ParlAI release
             (conversations with official train / valid / test splits).
* Arabic   - Arabic Empathetic Conversations (Naous et al., 2020), a machine-translated
             and filtered version of the EmpatheticDialogues TRAIN split, published as
             flat (context, response, emotion) pairs with no conversation ids and no
             splits (Hugging Face: arbml/Empathetic_Chatbot).

Both are turned into the same format: one row per (dialogue history -> bot response)
example, where the bot is always the *listener* in the original conversation.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

ED_DIR = RAW_DIR / "empatheticdialogues"
AR_FILE = RAW_DIR / "arabic_ed_chatbot.parquet"

# The 32 emotion labels, in the order used by the Arabic dataset's ClassLabel feature.
EMOTIONS = [
    "nostalgic", "sentimental", "disappointed", "joyful", "trusting", "surprised",
    "faithful", "embarrassed", "annoyed", "furious", "devastated", "impressed",
    "caring", "terrified", "afraid", "disgusted", "lonely", "grateful", "anticipating",
    "ashamed", "proud", "hopeful", "prepared", "angry", "jealous", "anxious", "excited",
    "confident", "content", "apprehensive", "sad", "guilty",
]

# Separator placed between turns when the history is flattened into one string.
TURN_SEP = " | "

# --------------------------------------------------------------------------------------
# Raw loaders
# --------------------------------------------------------------------------------------

def load_raw_english(split: str) -> pd.DataFrame:
    """Read one ED csv file.

    The csv is not quoted: commas inside text were replaced by the token ``_comma_``
    by the dataset authors. Some lines of valid/test carry extra comma-separated
    candidate lists at the end, so we only keep the first 8 fields ourselves instead
    of relying on pandas' csv parser.
    """
    rows = []
    path = ED_DIR / f"{split}.csv"
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")[:8]
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) < 8:
                continue  # malformed line - counted in the EDA notebook
            rows.append(parts[:8])
    df = pd.DataFrame(rows, columns=header)
    df["utterance_idx"] = df["utterance_idx"].astype(int)
    df["split"] = split
    return df


def load_raw_arabic() -> pd.DataFrame:
    df = pd.read_parquet(AR_FILE)
    # The parquet stores the emotion as an integer; map it back to its name.
    df["emotion"] = df["label"].map(lambda i: EMOTIONS[i])
    return df


# --------------------------------------------------------------------------------------
# Text cleaning
# --------------------------------------------------------------------------------------

_WS = re.compile(r"\s+")
# Arabic diacritics (tashkeel) U+064B..U+0652 and the superscript alef U+0670.
_AR_DIACRITICS = re.compile(r"[ً-ْٰ]")
_AR_TATWEEL = "ـ"
_ARABIC_CHARS = re.compile(r"[؀-ۿ]")
_LATIN_CHARS = re.compile(r"[A-Za-z]")


def clean_english(text: str) -> str:
    """Undo the dataset's escaping and normalise whitespace.

    We deliberately keep case and punctuation: the model has to *generate* text,
    so '?' and '!' carry meaning (questions are a big part of empathetic replies).
    """
    text = text.replace("_comma_", ",")
    text = unicodedata.normalize("NFKC", text)
    return _WS.sub(" ", text).strip()


def clean_arabic(text: str) -> str:
    """Light, generation-safe Arabic normalisation.

    * NFKC unicode normalisation (merges presentation forms).
    * Remove tatweel (the decorative stretching character 'ـ').
    * Remove diacritics: they are rare and inconsistent in this MT data.

    We do NOT unify alef forms (أ إ آ -> ا) or ya/alef-maqsura, because we want
    the model to *produce* correctly spelled Arabic, and those letters differ in
    standard orthography.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(_AR_TATWEEL, "")
    text = _AR_DIACRITICS.sub("", text)
    return _WS.sub(" ", text).strip()


def script_ratio(text: str) -> tuple[float, float]:
    """Return the fraction of letters that are Arabic and Latin."""
    ar = len(_ARABIC_CHARS.findall(text))
    la = len(_LATIN_CHARS.findall(text))
    total = ar + la
    if total == 0:
        return 0.0, 0.0
    return ar / total, la / total


def detect_lang(text: str) -> str:
    """Very small script-based language id - enough for an EN/AR system."""
    ar, la = script_ratio(text)
    if ar == 0 and la == 0:
        return "other"
    return "ar" if ar >= la else "en"


# --------------------------------------------------------------------------------------
# Pair building
# --------------------------------------------------------------------------------------

def english_pairs(max_history: int = 3) -> pd.DataFrame:
    """Turn ED conversations into (history -> listener reply) examples.

    In ED the *speaker* (odd utterance_idx) tells a story and the *listener*
    (even utterance_idx) replies empathetically. Our bot plays the listener, which
    also matches how the Arabic pairs were built.
    """
    out = []
    for split in ["train", "valid", "test"]:
        df = load_raw_english(split)
        df["utterance"] = df["utterance"].map(clean_english)
        for conv_id, conv in df.groupby("conv_id", sort=False):
            conv = conv.sort_values("utterance_idx")
            utts = conv["utterance"].tolist()
            emotion = conv["context"].iloc[0]
            for i in range(1, len(utts), 2):  # i = position of a listener turn
                history = utts[max(0, i - max_history): i]
                out.append({
                    "lang": "en",
                    "split": split,
                    "conv_id": conv_id,
                    "turn": i // 2,
                    "emotion": emotion,
                    "history": history,
                    "context": TURN_SEP.join(history),
                    "response": utts[i],
                })
    return pd.DataFrame(out)


def reconstruct_arabic_conversations(df: pd.DataFrame) -> pd.Series:
    """First-pass conversation ids for the flat Arabic pairs.

    The Arabic file lists pairs in the original conversation order with no
    conversation id. Consecutive pairs of one conversation share the emotion
    label, so a new block starts whenever the label changes. Neighbouring
    conversations with the same emotion end up in one block; `align_arabic_to_english`
    splits those blocks again using the English originals.
    """
    new_block = df["label"].ne(df["label"].shift()).astype(int)
    return new_block.cumsum() - 1


def align_arabic_to_english(ar: pd.DataFrame, en_train: pd.DataFrame) -> pd.DataFrame:
    """Map every Arabic pair to the English train conversation it was translated from.

    1. Group English train conversations into 'runs' of consecutive conversations
       with the same emotion: exactly the grouping our Arabic blocks have.
    2. Align the two sequences of emotion labels (difflib finds the longest common
       matching sub-sequences; some English conversations were dropped by the
       Arabic dataset's filtering, so the sequences are not identical).
    3. When an Arabic block has the same number of pairs as its English run, cut
       it into conversations using the English conversation lengths.

    Adds columns:
      conv_id    - 'ar:<english conv id>' when exact, else 'ar_block:<n>'
      en_convs   - the English conversation ids this pair may come from
                   (used to remove cross-lingual duplicates from English train)
    """
    ar = ar.copy()
    ar["block"] = reconstruct_arabic_conversations(ar)
    convs = (en_train.groupby("conv_id", sort=False)
             .agg(emotion=("context", "first"), n=("utterance", "size")).reset_index())
    convs["pairs"] = convs["n"] // 2
    convs["run"] = convs["emotion"].ne(convs["emotion"].shift()).cumsum() - 1
    runs = convs.groupby("run").agg(emotion=("emotion", "first"), pairs=("pairs", "sum"),
                                    conv_ids=("conv_id", list), conv_pairs=("pairs", list))
    blocks = ar.groupby("block").agg(emotion=("emotion", "first"), pairs=("context", "size"))

    matcher = difflib.SequenceMatcher(None, runs["emotion"].tolist(), blocks["emotion"].tolist(),
                                      autojunk=False)
    block_to_run = {}
    for m in matcher.get_matching_blocks():
        for k in range(m.size):
            block_to_run[m.b + k] = m.a + k

    conv_col, en_col = [], []
    for b, part in ar.groupby("block", sort=True):
        run = runs.iloc[block_to_run[b]] if b in block_to_run else None
        if run is not None and run["pairs"] == len(part):
            for cid, n in zip(run["conv_ids"], run["conv_pairs"]):
                conv_col += [f"ar:{cid}"] * n
                en_col += [[cid]] * n
        else:
            conv_col += [f"ar_block:{b}"] * len(part)
            en_col += [list(run["conv_ids"]) if run is not None else []] * len(part)
    ar["conv_id"], ar["en_convs"] = conv_col, en_col
    return ar


def arabic_pairs(max_history: int = 3, seed: int = 42,
                 valid_frac: float = 0.1, test_frac: float = 0.1) -> pd.DataFrame:
    df = load_raw_arabic()
    df = align_arabic_to_english(df, load_raw_english("train"))
    df["context"] = df["context"].map(clean_arabic)
    df["response"] = df["response"].map(clean_arabic)

    out = []
    for conv_id, conv in df.groupby("conv_id", sort=False):
        turns: list[str] = []  # running flattened conversation
        for t, row in enumerate(conv.itertuples()):
            turns.append(row.context)
            history = turns[-max_history:]
            out.append({
                "lang": "ar",
                "conv_id": conv_id,
                "turn": t,
                "emotion": row.emotion,
                "history": list(history),
                "context": TURN_SEP.join(history),
                "response": row.response,
                "en_convs": row.en_convs,
            })
            turns.append(row.response)
    pairs = pd.DataFrame(out)

    # Split by CONVERSATION, not by row: rows from one conversation share content,
    # so a row-level split would leak test conversations into training.
    rng = np.random.default_rng(seed)
    convs = np.array(sorted(pairs["conv_id"].unique()))  # sorted -> reproducible
    rng.shuffle(convs)
    n_test = int(len(convs) * test_frac)
    n_valid = int(len(convs) * valid_frac)
    split_of = {c: "test" for c in convs[:n_test]}
    split_of.update({c: "valid" for c in convs[n_test:n_test + n_valid]})
    split_of.update({c: "train" for c in convs[n_test + n_valid:]})
    pairs["split"] = pairs["conv_id"].map(split_of)
    return pairs

"""Automatic evaluation of generated replies.

Dialogue has no single correct answer ("one-to-many" problem): "Oh no, what
happened?" and "That's awful, are you okay?" can both be perfect replies to the
same message, but they share almost no words. So we look at several angles:

relevance / overlap with the reference
    BLEU-4, chrF   - n-gram overlap with the human reply (sacrebleu). Low in absolute
                      terms for any dialogue model; useful for *relative* comparison.
    semantic sim    - cosine similarity between multilingual sentence embeddings of the
                      generated and the human reply (meaning, not exact words).
coherence with the context
    context sim     - cosine similarity between the reply and the user's last message.
diversity
    distinct-1/2    - unique unigrams / bigrams divided by total (Li et al., 2016).
                      Generic models repeat the same few replies -> low distinct.
    top-reply share - fraction of outputs equal to the single most common output.
language consistency
    same-language   - share of replies written in the same language as the input
                      (the 'monolingual per language' requirement).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import sacrebleu

from .data import detect_lang

SENT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_encoder = None


def _sentence_encoder():
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(SENT_MODEL)
    return _encoder


def distinct_n(texts: list[str], n: int) -> float:
    ngrams, total = set(), 0
    for t in texts:
        toks = t.split()
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        ngrams.update(grams)
        total += len(grams)
    return len(ngrams) / max(1, total)


def cosine_pairs(a: list[str], b: list[str], batch_size: int = 128) -> np.ndarray:
    enc = _sentence_encoder()
    ea = enc.encode(a, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
    eb = enc.encode(b, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
    return (ea * eb).sum(-1)


def evaluate_generations(hyps: list[str], refs: list[str], last_user_msgs: list[str],
                         langs: list[str], with_embeddings: bool = True) -> dict:
    """Compute all metrics. `langs` is the language of each input ('en' / 'ar')."""
    hyps = [h.strip() for h in hyps]
    res = {
        "n": len(hyps),
        "bleu": sacrebleu.corpus_bleu(hyps, [refs], tokenize="intl").score,
        "chrf": sacrebleu.corpus_chrf(hyps, [refs]).score,
        "distinct_1": distinct_n(hyps, 1),
        "distinct_2": distinct_n(hyps, 2),
        "avg_len": float(np.mean([len(h.split()) for h in hyps])),
        "ref_avg_len": float(np.mean([len(r.split()) for r in refs])),
        "top_reply_share": Counter(hyps).most_common(1)[0][1] / max(1, len(hyps)),
        "same_language": float(np.mean([detect_lang(h) == l for h, l in zip(hyps, langs)])),
    }
    if with_embeddings:
        res["semantic_sim"] = float(cosine_pairs(hyps, refs).mean())
        res["context_sim"] = float(cosine_pairs(hyps, last_user_msgs).mean())
    return res


def evaluate_by_language(df, hyp_col: str = "hyp", with_embeddings: bool = True) -> dict:
    """Run evaluate_generations separately for each language and overall."""
    out = {}
    for lang, part in [("all", df), *df.groupby("lang")]:
        out[lang] = evaluate_generations(part[hyp_col].tolist(), part["response"].tolist(),
                                         [h[-1] for h in part["history"]], part["lang"].tolist(),
                                         with_embeddings)
    return out

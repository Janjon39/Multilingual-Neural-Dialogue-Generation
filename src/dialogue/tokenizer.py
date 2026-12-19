"""Subword tokenizer shared by the two from-scratch models (GRU seq2seq and Transformer).

We train ONE SentencePiece model on English + Arabic training text, so both
languages live in a single joint vocabulary. That is what lets a single network
answer in either language.

Why subwords and not whole words?
* Arabic is morphologically rich: 'وسيكتبونها' (and they will write it) is one
  word that packs conjunction + future + verb + subject + object. A word-level
  vocabulary would explode and most test words would be <unk>.
* Subwords split rare words into frequent pieces ('▁وسي' 'كتب' 'ونها'), so the
  model can still read and write words it never saw whole.
"""
from __future__ import annotations

from pathlib import Path

import sentencepiece as spm

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
SEP_PIECE = "<sep>"   # marks a turn boundary inside the dialogue history
LANG_PIECES = ["<en>", "<ar>"]  # optional language tags (used as decoder start hints)


def train_sentencepiece(texts: list[str], model_prefix: str | Path, vocab_size: int = 16000,
                        model_type: str = "unigram") -> None:
    """Train a SentencePiece model from an in-memory list of strings."""
    model_prefix = Path(model_prefix)
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(texts),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=1.0,         # keep every Arabic + Latin character
        pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        user_defined_symbols=[SEP_PIECE, *LANG_PIECES],
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
        num_threads=8,
    )


class SubwordTokenizer:
    """Thin wrapper that adds the special-token conventions our models expect."""

    def __init__(self, model_file: str | Path):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = PAD_ID, UNK_ID, BOS_ID, EOS_ID
        self.sep_id = self.sp.piece_to_id(SEP_PIECE)
        self.lang_id = {l[1:-1]: self.sp.piece_to_id(l) for l in LANG_PIECES}

    def __len__(self) -> int:
        return self.sp.get_piece_size()

    @property
    def vocab_size(self) -> int:
        return len(self)

    def encode_history(self, history: list[str], max_len: int) -> list[int]:
        """Encode dialogue turns as t1 <sep> t2 <sep> t3 </s>, keeping the most recent tokens.

        Truncation happens from the LEFT: the latest user message is the most
        important part of the context, so we drop the oldest tokens first.
        """
        ids: list[int] = []
        for i, turn in enumerate(history):
            if i > 0:
                ids.append(self.sep_id)
            ids.extend(self.sp.encode(turn))
        ids = ids[-(max_len - 1):]
        return ids + [self.eos_id]

    def encode_response(self, text: str, max_len: int) -> list[int]:
        """Encode a target as <s> tokens </s> (truncated from the right)."""
        ids = self.sp.encode(text)[: max_len - 2]
        return [self.bos_id] + ids + [self.eos_id]

    def decode(self, ids) -> str:
        specials = {self.pad_id, self.bos_id, self.eos_id}
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i not in specials:
                out.append(i)
        return self.sp.decode(out)

    def pieces(self, text: str) -> list[str]:
        return self.sp.encode(text, out_type=str)

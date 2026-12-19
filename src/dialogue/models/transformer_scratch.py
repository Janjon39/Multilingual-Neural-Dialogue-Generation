"""Model 2 - an encoder-decoder Transformer written from scratch (Vaswani et al., 2017).

Nothing here comes from nn.Transformer*, nn.MultiheadAttention or a pretrained
architecture. We only use basic PyTorch building blocks (nn.Linear, nn.Embedding,
nn.Dropout, tensor ops and autograd).

Map of the file (bottom-up):

    LayerNorm                    - normalise each token vector (mean 0, var 1) + learnable gain/bias
    scaled_dot_product_attention - softmax(Q K^T / sqrt(d_k) + mask) V
    MultiHeadAttention           - h parallel attentions on learned projections, concatenated
    PositionwiseFeedForward      - Linear -> GELU -> Linear, applied to every position independently
    PositionalEncoding           - sinusoids that inject word order (attention itself is order-blind)
    EncoderLayer                 - self-attention + FFN, each wrapped in residual + LayerNorm
    DecoderLayer                 - MASKED self-attention + cross-attention to encoder + FFN
    Encoder / Decoder            - embeddings + positions + N stacked layers
    Transformer                  - ties everything together, builds the masks, projects to vocab

Masks (True = may attend):
    padding mask  (B, 1, 1, S)  - hide <pad> keys from every query
    causal mask   (1, 1, T, T)  - lower-triangular: position t sees only positions <= t,
                                   so the decoder cannot cheat by looking at future words
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return self.gain * (x - mean) / torch.sqrt(var + self.eps) + self.bias


def scaled_dot_product_attention(q, k, v, mask=None, dropout: nn.Dropout | None = None):
    """q: (B, h, Tq, d_k)  k, v: (B, h, Tk, d_k)  mask: broadcastable to (B, h, Tq, Tk).

    Dividing by sqrt(d_k) keeps the dot products from growing with the dimension;
    without it the softmax saturates (one weight ~1, rest ~0) and gradients vanish.
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)                 # (B, h, Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """Run h attentions in parallel, each in its own d_k = d_model / h sub-space.

    Different heads can specialise (e.g. one tracks the previous word, another the
    emotion word in the user's message). Their outputs are concatenated and mixed
    by W_o.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_k = n_heads, d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.last_attn = None  # kept for visualisation

    def _split(self, x):  # (B, T, d_model) -> (B, h, T, d_k)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None, store_attn: bool = False):
        q, k, v = self._split(self.W_q(query)), self._split(self.W_k(key)), self._split(self.W_v(value))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        if store_attn:
            self.last_attn = attn.detach()
        B, _, T, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, self.h * self.d_k)  # concat heads
        return self.W_o(out)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.lin2(self.dropout(F.gelu(self.lin1(x))))


class PositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):  # x: (B, T, d_model)
        return x + self.pe[:, : x.size(1)]


class EncoderLayer(nn.Module):
    """Pre-LN residual blocks: x = x + Sublayer(LayerNorm(x)).

    The original paper used Post-LN (LayerNorm after the residual add). Pre-LN keeps
    an un-normalised 'residual highway' from input to output, which trains stably
    without a long learning-rate warm-up - helpful on a small dataset and a single GPU.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2 = LayerNorm(d_model), LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask, store_attn=False):
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, h, src_mask, store_attn))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)   # masked, over the reply so far
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)  # queries = reply, keys/values = history
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2, self.norm3 = LayerNorm(d_model), LayerNorm(d_model), LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, y, memory, tgt_mask, src_mask, store_attn=False):
        h = self.norm1(y)
        y = y + self.dropout(self.self_attn(h, h, h, tgt_mask, store_attn))
        h = self.norm2(y)
        y = y + self.dropout(self.cross_attn(h, memory, memory, src_mask, store_attn))
        y = y + self.dropout(self.ffn(self.norm3(y)))
        return y


class Encoder(nn.Module):
    def __init__(self, embedding, pos, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.embedding, self.pos = embedding, pos
        self.layers = nn.ModuleList(EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.norm = LayerNorm(d_model)  # final norm needed with Pre-LN
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(d_model)

    def forward(self, src, src_mask, store_attn=False):
        # Embeddings are scaled by sqrt(d_model) so they are not drowned by the
        # positional encodings (which have values in [-1, 1]).
        x = self.dropout(self.pos(self.embedding(src) * self.scale))
        for layer in self.layers:
            x = layer(x, src_mask, store_attn)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, embedding, pos, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.embedding, self.pos = embedding, pos
        self.layers = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(d_model)

    def forward(self, tgt, memory, tgt_mask, src_mask, store_attn=False):
        y = self.dropout(self.pos(self.embedding(tgt) * self.scale))
        for layer in self.layers:
            y = layer(y, memory, tgt_mask, src_mask, store_attn)
        return self.norm(y)


class Transformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 4, d_ff: int = 1024,
                 n_enc: int = 3, n_dec: int = 3, dropout: float = 0.1, max_len: int = 512,
                 pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        # One embedding matrix shared by encoder input, decoder input and the output
        # projection (three-way weight tying, as in the original paper). This works
        # because source and target use the same joint EN+AR vocabulary.
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model ** -0.5)
        pos = PositionalEncoding(d_model, max_len)
        self.encoder = Encoder(self.embedding, pos, n_enc, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(self.embedding, pos, n_dec, d_model, n_heads, d_ff, dropout)
        self.config = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, d_ff=d_ff,
                           n_enc=n_enc, n_dec=n_dec, dropout=dropout, max_len=max_len, pad_id=pad_id)

    # ---- masks ----------------------------------------------------------------------
    def make_src_mask(self, src):
        return src.ne(self.pad_id)[:, None, None, :]                    # (B, 1, 1, S)

    def make_tgt_mask(self, tgt):
        T = tgt.size(1)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt.device))
        pad = tgt.ne(self.pad_id)[:, None, None, :]                       # (B, 1, 1, T)
        return causal[None, None] & pad                                  # (B, 1, T, T)

    # ---- training ----------------------------------------------------------------
    def forward(self, src, tgt_in, store_attn: bool = False):
        """Teacher forcing in ONE parallel pass: thanks to the causal mask, every
        target position is predicted at once (unlike the GRU, which loops)."""
        src_mask = self.make_src_mask(src)
        memory = self.encoder(src, src_mask, store_attn)
        out = self.decoder(tgt_in, memory, self.make_tgt_mask(tgt_in), src_mask, store_attn)
        return out @ self.embedding.weight.T                              # (B, T, V)

    # ---- generation interface ---------------------------------------------------------
    def init_decode_state(self, src):
        src_mask = self.make_src_mask(src)
        return {"memory": self.encoder(src, src_mask), "src_mask": src_mask}

    def decode_step(self, state, ys):
        """Re-run the decoder on the whole prefix and return the last position's logits.

        (A KV-cache would avoid recomputing earlier positions; replies here are short,
        so the simpler version is fast enough.)
        """
        out = self.decoder(ys, state["memory"], self.make_tgt_mask(ys), state["src_mask"])
        return out[:, -1] @ self.embedding.weight.T, state

    @staticmethod
    def reorder_state(state, idx):
        return {"memory": state["memory"].index_select(0, idx),
                "src_mask": state["src_mask"].index_select(0, idx)}

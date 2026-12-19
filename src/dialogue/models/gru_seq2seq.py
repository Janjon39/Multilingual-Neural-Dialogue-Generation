r"""Model 1 - a recurrent sequence-to-sequence model with Bahdanau (additive) attention.

Pipeline for one example:

    history tokens --Embedding--> BiGRU encoder --> one vector per source token (memory)
                                                \-> final states -> decoder's initial state
    decoder, one step at a time:
        previous word --Embedding--+
                                   +--> GRU --> hidden s_t
        attention context c_{t-1} -+
        attention: score(s_t, every memory vector) -> softmax -> weights -> c_t
        [s_t ; c_t ; emb] -> small projection -> logits over the vocabulary

Why attention? Without it the whole history must be squeezed into the encoder's
final hidden state (a fixed-size bottleneck). Attention lets every decoding step
look back at *all* source positions and pick the relevant ones.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    def __init__(self, embedding: nn.Embedding, hidden: int, layers: int, dropout: float,
                 dec_hidden: int):
        super().__init__()
        self.embedding = embedding
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.GRU(embedding.embedding_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        # The decoder is unidirectional, so we map [forward ; backward] final states
        # of each layer to the decoder's hidden size.
        self.bridge = nn.Linear(2 * hidden, dec_hidden)
        self.layers = layers

    def forward(self, src: torch.Tensor, src_lens: torch.Tensor):
        emb = self.dropout(self.embedding(src))                          # (B, S, E)
        # Packing tells the GRU the real length of each sequence so it never
        # reads the padding tokens (and the backward direction starts at the
        # true last token instead of at a <pad>).
        packed = pack_padded_sequence(emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))  # (B, S, 2H)
        # h: (layers*2, B, H) -> (layers, B, 2H)
        h = h.view(self.layers, 2, h.size(1), h.size(2))
        h = torch.cat([h[:, 0], h[:, 1]], dim=-1)
        h0 = torch.tanh(self.bridge(h))                                  # (layers, B, Hd)
        return out, h0


class BahdanauAttention(nn.Module):
    """score(s, h_j) = v^T tanh(W_s s + W_h h_j)   (Bahdanau et al., 2015)."""

    def __init__(self, dec_hidden: int, enc_dim: int, attn_dim: int):
        super().__init__()
        self.W_s = nn.Linear(dec_hidden, attn_dim, bias=False)
        self.W_h = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def project_memory(self, memory: torch.Tensor) -> torch.Tensor:
        # W_h h_j does not depend on the decoding step, so compute it once.
        return self.W_h(memory)

    def forward(self, s: torch.Tensor, memory: torch.Tensor, memory_proj: torch.Tensor,
                src_mask: torch.Tensor):
        # s: (B, Hd)  memory: (B, S, 2H)  src_mask: (B, S) True for real tokens
        scores = self.v(torch.tanh(self.W_s(s).unsqueeze(1) + memory_proj)).squeeze(-1)  # (B, S)
        scores = scores.masked_fill(~src_mask, float("-inf"))  # never attend to <pad>
        weights = F.softmax(scores, dim=-1)                                              # (B, S)
        context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)                     # (B, 2H)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, embedding: nn.Embedding, enc_dim: int, hidden: int, layers: int,
                 dropout: float, attn_dim: int):
        super().__init__()
        self.embedding = embedding
        emb_dim = embedding.embedding_dim
        self.dropout = nn.Dropout(dropout)
        # Input feeding (Luong et al., 2015): the previous attention context is fed
        # back in with the word, so the decoder knows what it attended to last step.
        self.rnn = nn.GRU(emb_dim + enc_dim, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.attention = BahdanauAttention(hidden, enc_dim, attn_dim)
        # Project [s_t ; c_t ; emb] down to emb_dim and reuse the embedding matrix as
        # the output layer (weight tying) - far fewer parameters than a direct
        # (hidden + enc + emb) x |V| matrix, and it usually generalises better.
        self.pre_out = nn.Linear(hidden + enc_dim + emb_dim, emb_dim)
        self.enc_dim = enc_dim

    def step(self, y_prev, h, ctx_prev, memory, memory_proj, src_mask):
        emb = self.dropout(self.embedding(y_prev))                         # (B, E)
        rnn_in = torch.cat([emb, ctx_prev], dim=-1).unsqueeze(1)           # (B, 1, E+2H)
        out, h = self.rnn(rnn_in, h)
        s = out.squeeze(1)                                                 # (B, Hd)
        ctx, attn = self.attention(s, memory, memory_proj, src_mask)
        feat = torch.tanh(self.pre_out(self.dropout(torch.cat([s, ctx, emb], dim=-1))))
        logits = feat @ self.embedding.weight.T                            # (B, V)
        return logits, h, ctx, attn


class GRUSeq2Seq(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 256, hidden: int = 512, layers: int = 2,
                 dropout: float = 0.3, attn_dim: int = 256, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        # Small initial embeddings: the same matrix produces the output logits (weight
        # tying), and N(0, 1) entries would make the initial logits huge and the first
        # loss far above the uniform-guess value ln(|V|).
        nn.init.normal_(self.embedding.weight, mean=0.0, std=emb_dim ** -0.5)
        self.encoder = Encoder(self.embedding, hidden, layers, dropout, dec_hidden=hidden)
        self.decoder = Decoder(self.embedding, 2 * hidden, hidden, layers, dropout, attn_dim)
        self.config = dict(vocab_size=vocab_size, emb_dim=emb_dim, hidden=hidden, layers=layers,
                           dropout=dropout, attn_dim=attn_dim, pad_id=pad_id)

    # ---- training -----------------------------------------------------------------
    def forward(self, src, tgt_in, teacher_forcing: float = 1.0, return_attn: bool = False):
        """Run the decoder over the whole target.

        teacher_forcing = 1.0 feeds the gold previous token at every step (standard,
        fast to converge). Lower values sometimes feed the model's own prediction,
        which reduces the train/test mismatch known as *exposure bias*.
        """
        state = self.init_decode_state(src)
        B, T = tgt_in.shape
        logits_all, attn_all = [], []
        y = tgt_in[:, 0]
        for t in range(T):
            logits, state = self._step(state, y)
            logits_all.append(logits)
            if return_attn:
                attn_all.append(state["attn"])
            if t + 1 < T:
                if teacher_forcing >= 1.0 or torch.rand(()) < teacher_forcing:
                    y = tgt_in[:, t + 1]
                else:
                    y = logits.argmax(-1)
        logits = torch.stack(logits_all, dim=1)                            # (B, T, V)
        return (logits, torch.stack(attn_all, 1)) if return_attn else logits

    # ---- generation interface (shared with the Transformer, see decoding.py) -------
    def init_decode_state(self, src):
        src_mask = src.ne(self.pad_id)
        src_lens = src_mask.sum(1)
        memory, h0 = self.encoder(src, src_lens)
        return {
            "h": h0,
            "ctx": memory.new_zeros(src.size(0), memory.size(-1)),
            "memory": memory,
            "memory_proj": self.decoder.attention.project_memory(memory),
            "src_mask": src_mask,
            "attn": None,
        }

    def _step(self, state, y_prev):
        logits, h, ctx, attn = self.decoder.step(y_prev, state["h"], state["ctx"], state["memory"],
                                                 state["memory_proj"], state["src_mask"])
        return logits, {**state, "h": h, "ctx": ctx, "attn": attn}

    def decode_step(self, state, ys):
        """ys: (B, t) tokens generated so far. Returns next-token logits and new state."""
        return self._step(state, ys[:, -1])

    @staticmethod
    def reorder_state(state, idx):
        """Select / duplicate batch rows (used by beam search)."""
        return {
            "h": state["h"].index_select(1, idx),
            "ctx": state["ctx"].index_select(0, idx),
            "memory": state["memory"].index_select(0, idx),
            "memory_proj": state["memory_proj"].index_select(0, idx),
            "src_mask": state["src_mask"].index_select(0, idx),
            "attn": None if state["attn"] is None else state["attn"].index_select(0, idx),
        }

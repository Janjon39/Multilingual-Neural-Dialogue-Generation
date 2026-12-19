"""Autoregressive decoding strategies for the two from-scratch models.

Both models expose the same tiny interface:
    state          = model.init_decode_state(src)
    logits, state  = model.decode_step(state, ys)      # ys = tokens generated so far
    state          = model.reorder_state(state, idx)   # pick / duplicate batch rows

so every strategy below works for the GRU and the Transformer alike.

Strategies
----------
greedy   - always take the most likely next token. Fast, but short-sighted and
           prone to bland, generic replies ("I'm sorry to hear that.").
beam     - keep the `beam_size` best partial replies by total log-probability.
           Finds higher-probability sequences; in dialogue those are often *even
           more* generic, which is why we also apply a length penalty.
sampling - draw the next token at random from the (reshaped) distribution:
           temperature < 1 sharpens it, top-k keeps only the k best tokens,
           top-p (nucleus) keeps the smallest set whose probability sums to p.
           More diverse, sometimes less coherent.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _block_repeated_ngrams(logits, ys, n: int):
    """Forbid tokens that would repeat an n-gram already present in ys (in place)."""
    if n <= 0 or ys.size(1) < n:
        return logits
    for b in range(ys.size(0)):
        seq = ys[b].tolist()
        prefix = tuple(seq[-(n - 1):]) if n > 1 else ()
        banned = [seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix]
        if banned:
            logits[b, banned] = float("-inf")
    return logits


@torch.no_grad()
def greedy_or_sample(model, src, bos_id: int, eos_id: int, max_len: int = 40,
                     do_sample: bool = False, temperature: float = 1.0, top_k: int = 0,
                     top_p: float = 1.0, no_repeat_ngram: int = 0, min_len: int = 1):
    model.eval()
    B = src.size(0)
    state = model.init_decode_state(src)
    ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    for step in range(max_len):
        logits, state = model.decode_step(state, ys)
        logits = logits.float()
        if step < min_len:
            logits[:, eos_id] = float("-inf")
        logits = _block_repeated_ngrams(logits, ys, no_repeat_ngram)
        if do_sample:
            logits = logits / max(temperature, 1e-5)
            if top_k > 0:
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cum = F.softmax(sorted_logits, -1).cumsum(-1)
                remove = cum - F.softmax(sorted_logits, -1) > top_p  # keep the token that crosses p
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
            nxt = torch.multinomial(F.softmax(logits, -1), 1).squeeze(1)
        else:
            nxt = logits.argmax(-1)
        nxt = nxt.masked_fill(done, eos_id)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        done |= nxt.eq(eos_id)
        if done.all():
            break
    return ys[:, 1:]


@torch.no_grad()
def beam_search(model, src, bos_id: int, eos_id: int, beam_size: int = 5, max_len: int = 40,
                length_penalty: float = 1.0, no_repeat_ngram: int = 0, min_len: int = 1):
    """Batched beam search. Scores are normalised by length**length_penalty
    (GNMT-style); without it beam search strongly prefers very short replies."""
    model.eval()
    B, K, dev = src.size(0), beam_size, src.device
    state = model.init_decode_state(src)
    # Expand every source K times: rows [b*K, ..., b*K+K-1] belong to example b.
    state = model.reorder_state(state, torch.arange(B, device=dev).repeat_interleave(K))
    ys = torch.full((B * K, 1), bos_id, dtype=torch.long, device=dev)
    scores = torch.zeros(B, K, device=dev)
    scores[:, 1:] = float("-inf")  # at step 0 all beams are identical: keep only one
    finished = [[] for _ in range(B)]  # (normalised score, tokens)

    for step in range(max_len):
        logits, state = model.decode_step(state, ys)
        logp = F.log_softmax(logits.float(), -1)
        if step < min_len:
            logp[:, eos_id] = float("-inf")
        logp = _block_repeated_ngrams(logp, ys, no_repeat_ngram)
        V = logp.size(-1)
        cand = (scores.view(-1, 1) + logp).view(B, K * V)
        top_scores, top_idx = cand.topk(2 * K, dim=-1)  # 2K so we still have K alive after EOS
        beam_idx, tok_idx = top_idx // V, top_idx % V

        new_scores = torch.full((B, K), float("-inf"), device=dev)
        new_rows = torch.zeros(B, K, dtype=torch.long, device=dev)
        new_toks = torch.full((B, K), eos_id, dtype=torch.long, device=dev)
        for b in range(B):
            k = 0
            for s, bi, ti in zip(top_scores[b].tolist(), beam_idx[b].tolist(), tok_idx[b].tolist()):
                if s == float("-inf"):
                    break
                row = b * K + bi
                if ti == eos_id:
                    L = ys.size(1)  # tokens generated so far (+1 for EOS, -1 for BOS)
                    finished[b].append((s / (L ** length_penalty), ys[row, 1:].tolist()))
                else:
                    new_scores[b, k], new_rows[b, k], new_toks[b, k] = s, row, ti
                    k += 1
                if k == K:
                    break
        scores = new_scores
        flat_rows = new_rows.view(-1)
        ys = torch.cat([ys.index_select(0, flat_rows), new_toks.view(-1, 1)], dim=1)
        state = model.reorder_state(state, flat_rows)
        # Stop when every example already has K finished hypotheses that beat all live ones.
        if all(len(f) >= K for f in finished):
            best_live = (scores / ((ys.size(1)) ** length_penalty)).max(-1).values
            if all(max(x[0] for x in finished[b]) >= best_live[b].item() for b in range(B)):
                break

    results = []
    for b in range(B):
        if not finished[b]:  # nothing ended with EOS: take the best live beam
            k = scores[b].argmax().item()
            finished[b].append((0.0, ys[b * K + k, 1:].tolist()))
        results.append(max(finished[b], key=lambda x: x[0])[1])
    return results

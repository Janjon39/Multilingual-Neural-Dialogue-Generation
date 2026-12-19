"""Load the three trained models and generate replies (used by the demo app).

Every model is loaded on first use and then kept in memory, so the app starts fast and only pays for
the models it actually uses.
"""
from __future__ import annotations

import time

import torch

from .data import TURN_SEP, detect_lang
from .experiment import CKPT_DIR, MAX_TGT, STRATEGIES, generate, load_tokenizer
from .models.gru_seq2seq import GRUSeq2Seq
from .models.transformer_scratch import Transformer

MODELS = {
    "gru": "GRU seq2seq + attention",
    "transformer": "Transformer (from scratch)",
    "mt5": "mT5-small (fine-tuned)",
}
MAX_HISTORY = 3  # same context window as in training: the current message + one earlier exchange


class ModelHub:
    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._models = {}
        self._tok = None

    # ---- loading ---------------------------------------------------------------------
    def _load(self, name: str):
        if name in self._models:
            return self._models[name]
        if name in ("gru", "transformer"):
            if self._tok is None:
                self._tok = load_tokenizer()
            ckpt = torch.load(CKPT_DIR / f"{name}_final" / "best.pt", map_location=self.device, weights_only=False)
            cls = GRUSeq2Seq if name == "gru" else Transformer
            model = cls(**ckpt["config"])
            model.load_state_dict(ckpt["state_dict"])
            self._models[name] = model.to(self.device).eval()
        elif name == "mt5":
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            path = CKPT_DIR / "mt5_final" / "best"
            tok = AutoTokenizer.from_pretrained(path)
            model = AutoModelForSeq2SeqLM.from_pretrained(path).to(self.device).eval()
            self._models[name] = (model, tok)
        else:
            raise ValueError(f"unknown model {name!r}")
        return self._models[name]

    # ---- generation -------------------------------------------------------------------
    @torch.no_grad()
    def reply(self, name: str, history: list[str], strategy: str = "beam5", seed: int | None = None) -> dict:
        """Generate one reply. `history` is the list of turns, the user's latest message last."""
        history = [t.strip() for t in history if t and t.strip()][-MAX_HISTORY:]
        strat = STRATEGIES[strategy]
        model = self._load(name)
        if seed is not None:
            torch.manual_seed(seed)
        t0 = time.time()
        if name == "mt5":
            model, tok = model
            kw = dict(max_new_tokens=64)
            if strat["kind"] == "beam":
                kw.update(num_beams=strat["beam_size"], length_penalty=strat["length_penalty"],
                          no_repeat_ngram_size=strat["no_repeat_ngram"], early_stopping=True)
            elif strat["kind"] == "sample":
                kw.update(do_sample=True, top_p=strat["top_p"], temperature=strat["temperature"],
                          no_repeat_ngram_size=strat["no_repeat_ngram"])
            enc = tok([TURN_SEP.join(history)], max_length=192, truncation=True, return_tensors="pt").to(self.device)
            text = tok.batch_decode(model.generate(**enc, **kw), skip_special_tokens=True)[0]
        else:
            # generate() reseeds with seed=0 by default; pass a fresh seed so sampling varies between clicks
            text = generate(model, self._tok, [history], strat, self.device, max_len=MAX_TGT,
                            seed=seed if seed is not None else int(time.time() * 1000) % 2**31)[0]
        return {"reply": text, "seconds": time.time() - t0, "input_lang": detect_lang(history[-1]),
                "reply_lang": detect_lang(text)}

"""Restore epochs missing from a run's history.json, using the epoch lines printed in the executed notebook.

An early version of `train_model` stopped early before writing the last epoch to history.json. The epoch
was still trained and printed ("epoch 14 | train 3.512 | val 3.778 (ppl 43.7) | 109s"), so we parse it back.
The learning rate of a recovered epoch is recomputed from the same warm-up + cosine schedule.

Usage: python tools/recover_history.py notebooks/04_model2_transformer_scratch.ipynb transformer_final
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dialogue.training import warmup_cosine  # noqa: E402

LINE = re.compile(r"epoch\s+(\d+) \| train ([\d.]+) \| val ([\d.]+) \(ppl ([\d.]+)\) \| (\d+)s")


def main(nb_path, run):
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    text = "".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code"
                   for o in c.get("outputs", []) if o.get("output_type") == "stream")
    start = text.index(f"training {run}:")
    nxt = text.find("training ", start + 10)
    block = text[start: nxt if nxt != -1 else len(text)]
    printed = {int(m[0]): m for m in LINE.findall(block)}

    f = ROOT / "outputs" / "runs" / run / "history.json"
    data = json.loads(f.read_text())
    h, cfg = data["history"], data["config"]
    steps_per_epoch = None
    missing = sorted(e for e in printed if e not in h["epoch"])
    if not missing:
        print("nothing to recover")
        return
    # steps per epoch from the recorded lr is not stored, so derive it from the dataset size
    from dialogue.experiment import build_loaders, load_splits, load_tokenizer
    steps_per_epoch = len(build_loaders(load_splits(), load_tokenizer())["train"])
    total = cfg["epochs"] * steps_per_epoch
    for e in missing:
        _, tr, va, ppl, sec = printed[e]
        h["epoch"].append(e); h["train_loss"].append(float(tr)); h["val_loss"].append(float(va))
        h["val_ppl"].append(float(ppl)); h["time_s"].append(float(sec))
        h["lr"].append(cfg["lr"] * warmup_cosine(e * steps_per_epoch, cfg["warmup_steps"], total))
        print(f"recovered epoch {e}: train {tr} val {va}")
    data["recovered_epochs"] = missing
    f.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

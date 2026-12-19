"""Print training progress of all runs (reads history.json files)."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1] / "outputs"
for d in sorted(list((root / "checkpoints").glob("*")) + list((root / "runs").glob("*"))):
    f = d / "history.json"
    if not f.exists():
        continue
    try:
        h = json.loads(f.read_text())["history"]
    except Exception:
        continue
    done = (root / "runs" / d.name / "done.json").exists()
    print(f"{d.parent.name}/{d.name:22s} {'DONE' if done else 'running'} epochs={len(h['epoch'])} "
          f"val={[round(x, 3) for x in h['val_loss']]} sec/ep={round(sum(h['time_s']) / len(h['time_s']))}")

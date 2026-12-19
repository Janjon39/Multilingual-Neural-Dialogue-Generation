"""Print the text outputs of an executed notebook (for quick review)."""
import json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    for o in c.get("outputs", []):
        txt = None
        if o["output_type"] == "stream": txt = "".join(o["text"])
        elif "data" in o and "text/plain" in o["data"]: txt = "".join(o["data"]["text/plain"])
        elif o["output_type"] == "error": txt = "ERROR: " + o["ename"] + " " + o["evalue"]
        if txt: print(f"--- cell {i}\n{txt[:3000]}")

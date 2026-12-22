"""Score a trained organ on a file of {"input", "output"} lines, showing misses. Yours to copy and change.

    python predict.py organ data/test.jsonl
(a file whose rows have no "output" is scored by what the organ answers, and how many answers are exactly REFUSE)
"""
import json
import sys

import torch

from tinylm import TinyLM, TinyLMConfig
from train import answers, load, pick_device

if len(sys.argv) != 3:
    raise SystemExit("usage: python predict.py ORGAN_FOLDER FILE.jsonl")
organ, path = sys.argv[1], sys.argv[2]
ckpt = torch.load(f"{organ}/organ.pt", map_location="cpu", weights_only=True)
device = pick_device()
model = TinyLM(TinyLMConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model_state_dict"])
text = open(path, encoding="utf-8").read()
raw = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
if raw and not all("output" in d for d in raw):
    # requests without answers: show what the organ answers; the organ refuses by answering exactly REFUSE
    got = answers(model, [d["input"] for d in raw], device)
    refused = sum(g.strip() == "REFUSE" for g, _ in got)
    print(f"{len(raw)} requests without expected answers; the organ answered exactly REFUSE to {refused}")
    for d, (g, p) in list(zip(raw, got))[:8]:
        print(json.dumps({"input": d["input"], "got": g, "logprob": round(p, 3)}))
    raise SystemExit
rows = load(path)
got = answers(model, [q for q, _ in rows], device)
misses = [(q, x, g, p) for (q, x), (g, p) in zip(rows, got) if g != x]
print(f"exact match: {len(rows) - len(misses)}/{len(rows)}")
print(f"mean log probability: lowest {min(p for _, p in got):.3f}, highest {max(p for _, p in got):.3f}")
for q, x, g, p in misses[:8]:
    print(json.dumps({"input": q, "expected": x, "got": g, "logprob": round(p, 3)}))

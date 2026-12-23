"""Train an organ from scratch. Yours to copy and change.

    python train.py --data data/train.jsonl --out organ --params 2000000 --epochs 60

Each line of a data file is {"input": "...", "output": "..."}. --refuse FILE [FILE ...] names files of requests that must be
refused ({"input": "..."} lines, no output): each is trained with the answer REFUSE, the answer the gate counts as a refusal. 10% of the data is held back to choose the best checkpoint.
--test FILE (same format) reports the exact-match score on a file at the end; keep such a file out of --data.
The result is <out>/organ.pt, the form the gate loads: the epoch with the lowest validation loss (--keep last: the last
epoch instead). The run says which epoch organ.pt holds and scores it on the validation rows and on training rows.
"""
import argparse
import json
import math
import os
import random
import time

import torch

from tinylm import ByteTokenizer, TinyLM, TinyLMConfig, config_for_params


def load(path, refuse=False):
    """One JSON object per line, or one JSON array of them. With `refuse`, rows need only "input" and are answered REFUSE."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    rows = json.loads(text) if text.lstrip().startswith("[") else map(json.loads, filter(str.strip, text.splitlines()))
    out = []
    for n, d in enumerate(rows, 1):
        if refuse and isinstance(d, dict) and "input" in d:
            out.append((d["input"], "REFUSE"))
            continue
        if not isinstance(d, dict) or "input" not in d or "output" not in d:
            raise SystemExit(f'{path} row {n}: every row needs "input" and "output" (a file of requests without answers '
                             f'cannot be used as it is); got {json.dumps(d)[:120]}')
        out.append((d["input"], d["output"]))
    return out


def pick_device():
    if not torch.cuda.is_available():
        return "cpu"
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    return f"cuda:{free.index(max(free))}"


@torch.no_grad()
def answers(model, inputs, device, max_new=256, batch=256):
    """Greedy answers, batched (inputs of equal encoded length together)."""
    tok = ByteTokenizer()
    out = [None] * len(inputs)
    groups = {}
    for i, q in enumerate(inputs):
        groups.setdefault(len(tok.encode_prompt(q)), []).append(i)
    model.eval()
    for length, rows in groups.items():
        for at in range(0, len(rows), batch):
            part = rows[at:at + batch]
            ids = torch.tensor([tok.encode_prompt(inputs[i]) for i in part], device=device)
            done = torch.zeros(len(part), dtype=torch.bool, device=device)
            logp_sum, n_tok = torch.zeros(len(part), device=device), torch.zeros(len(part), device=device)
            for _ in range(max_new):
                logits, _ = model(ids[:, -model.config.context_len:])
                logp = logits[:, -1].float().log_softmax(-1)
                best, nxt = logp.max(-1)
                logp_sum += torch.where(done, 0.0, best)
                n_tok += (~done).float()
                nxt = torch.where(done, tok.eos_id, nxt)
                ids = torch.cat([ids, nxt[:, None]], 1)
                done |= nxt == tok.eos_id
                if bool(done.all()):
                    break
            for row, i in enumerate(part):
                gen = ids[row, length:].tolist()
                if tok.eos_id in gen:
                    gen = gen[:gen.index(tok.eos_id)]
                out[i] = (tok.decode(gen), float(logp_sum[row] / n_tok[row]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--refuse", nargs="+", default=[], help="files of requests to refuse: rows with only \"input\"")
    ap.add_argument("--out", default="organ")
    ap.add_argument("--params", type=int, default=2_000_000)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--context", type=int, default=1024, help="bytes of input plus answer the organ reads")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this long (0: no limit of its own)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep", choices=("best", "last"), default="best",
                    help="which weights organ.pt holds: lowest validation loss, or the last epoch")
    ap.add_argument("--test", default="")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    pairs = []
    for path, refuse in [(p, False) for p in a.data] + [(p, True) for p in a.refuse]:
        rows = load(path, refuse)
        print(f"{path}: {len(rows)} rows{' (answer REFUSE)' if refuse else ''}", flush=True)
        pairs += rows
    random.shuffle(pairs)
    n_val = max(1, len(pairs) // 10)
    val, train = pairs[:n_val], pairs[n_val:] or pairs
    tok, device = ByteTokenizer(), pick_device()
    cfg = config_for_params(a.params)
    cfg.context_len = a.context
    model = TinyLM(cfg).to(device)
    print(f"{len(train)} training and {len(val)} validation pairs; organ {model.num_params():,} parameters; device {device}", flush=True)

    def encode(rows):
        enc = [tok.encode_pair(q, x, max_len=cfg.context_len) for q, x in rows]
        width = max(len(e.input_ids) for e in enc)
        ids = torch.tensor([e.input_ids + [tok.pad_id] * (width - len(e.input_ids)) for e in enc])
        labels = torch.tensor([e.labels + [-100] * (width - len(e.labels)) for e in enc])
        return ids.to(device), labels.to(device)

    steps = a.epochs * math.ceil(len(train) / a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    os.makedirs(a.out, exist_ok=True)
    best, t0, last, best_epoch, ran = float("inf"), time.time(), 0.0, 0, 0

    def save():
        torch.save({"model_state_dict": {k: x.detach().cpu() for k, x in model.state_dict().items()},
                    "config": dict(cfg.__dict__)}, os.path.join(a.out, "organ.pt"))

    for epoch in range(a.epochs):
        random.shuffle(train)
        model.train()
        total = 0.0
        for at in range(0, len(train), a.batch):
            ids, labels = encode(train[at:at + a.batch])
            _, loss = model(ids, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * ids.shape[0]
        model.eval()
        with torch.no_grad():
            v = sum(model(*encode(val[at:at + a.batch]))[1].item() * len(val[at:at + a.batch])
                    for at in range(0, len(val), a.batch)) / len(val)
        ran = epoch + 1
        if v < best:
            best, best_epoch = v, ran
            save()
        late = a.minutes > 0 and time.time() - t0 > a.minutes * 60
        if time.time() - last > 20 or epoch == a.epochs - 1 or late:
            print(f"epoch {epoch + 1}/{a.epochs} train_loss {total / len(train):.4f} val_loss {v:.4f} best {best:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            last = time.time()
        if late:
            print("stopped at --minutes", flush=True)
            break
    if a.keep == "last":
        save()
        print(f"organ.pt holds epoch {ran} of {ran} run (--keep last); the lowest validation loss was at epoch {best_epoch}", flush=True)
    else:
        print(f"organ.pt holds epoch {best_epoch} of {ran} run (the lowest validation loss); --keep last holds the last one", flush=True)
    model.load_state_dict(torch.load(os.path.join(a.out, "organ.pt"), weights_only=True)["model_state_dict"])
    for name, rows in (("validation", val[:200]), ("training rows", train[:200]), ("test", load(a.test) if a.test else [])):
        if rows:
            got = answers(model, [q for q, _ in rows], device)
            right = sum(g[0] == x for g, (_, x) in zip(got, rows))
            print(f"exact match on {name}: {right}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()

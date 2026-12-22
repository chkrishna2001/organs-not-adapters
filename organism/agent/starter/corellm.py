"""Ask yourself (the core model) from a script: each prompt is answered on its own, with no memory of this conversation.

    from corellm import ask_many
    replies = ask_many(["...prompt 1...", "...prompt 2..."], max_tokens=64, temperature=0.0)

Prompts are answered in parallel, so send them as one list (up to 2000 per call).
"""
import json
import os

_pipes = None


def ask_many(prompts, max_tokens=64, temperature=0.0):
    global _pipes
    if _pipes is None:
        _pipes = (os.fdopen(int(os.environ["ORG_CORE_REQUEST_FD"]), "w", encoding="utf-8"),
                  os.fdopen(int(os.environ["ORG_CORE_REPLY_FD"]), "r", encoding="utf-8"))
    out, back = _pipes
    texts = []
    for at in range(0, len(prompts), 64):
        out.write(json.dumps({"prompts": list(prompts[at:at + 64]), "max_tokens": max_tokens,
                              "temperature": temperature}) + "\n")
        out.flush()
        reply = json.loads(back.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        texts += reply["texts"]
        print(f"[core] {len(texts)}/{len(prompts)} replies", flush=True)
    return texts


def ask(prompt, max_tokens=64, temperature=0.0):
    return ask_many([prompt], max_tokens, temperature)[0]

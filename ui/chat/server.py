"""Web server of the chat demo: serves the page at once, then loads the core in the main thread and works there.

    python ui/chat/server.py                 # the 7B (vLLM, two GPUs); see notebooks/organism_chat_demo.ipynb
    python ui/chat/server.py --scripted      # no model: a scripted core, to try the page on a CPU (answers are stubbed)

Environment: ORGANISM_CHAT_CODE (the access code; made and printed when unset), ORGANISM_CHAT_PORT (8000),
ORGANISM_CHAT_OUT (runs/chat_demo). The page keeps all state here, so a reload or a second device shows the same session.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402

from ui.chat.engine import Session  # noqa: E402
from ui.chat.state import ChatState  # noqa: E402
from ui.chat.user import BadInput  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE_LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"
MAX_WRONG_PER_MINUTE = 20


def make_code() -> str:
    return "-".join("".join(secrets.choice(CODE_LETTERS) for _ in range(4)) for _ in range(3))


def build_app(session: Session, state: ChatState, code: str) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    wrong: deque = deque()

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.url.path != "/api/health":
            now = time.time()
            while wrong and now - wrong[0] > 60:
                wrong.popleft()
            if len(wrong) >= MAX_WRONG_PER_MINUTE:
                return JSONResponse({"error": "Too many wrong codes. Wait a minute."}, status_code=429)
            if not hmac.compare_digest(request.headers.get("x-code", "").encode(), code.encode()):
                wrong.append(now)
                return JSONResponse({"error": "Wrong access code."}, status_code=401)
        return await call_next(request)

    def refuse(exc: Exception) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse((HERE / "static" / "index.html").read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @app.get("/api/health")
    async def health():
        return {"ok": True}

    @app.get("/api/view")
    async def view(since: int = 0, epoch: str = ""):
        return {**state.view(since, epoch), "side": session.side()}

    @app.get("/api/samples")
    async def samples():
        out = []
        for f in sorted((HERE / "sample").glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("scripted", False) == (session.mode == "scripted"):
                out.append(d)
        return out

    @app.post("/api/task")
    async def task(request: Request):
        try:
            session.submit_task(await request.json())
        except (BadInput, ValueError) as exc:
            return refuse(exc)
        return {"ok": True}

    @app.post("/api/reply")
    async def reply(request: Request):
        body = await request.json()
        if not state.reply(str(body.get("id")), dict(body.get("value") or {})):
            return refuse(ValueError("That card is no longer open."))
        return {"ok": True}

    @app.post("/api/query")
    async def query(request: Request):
        text = str((await request.json()).get("text", "")).strip()[:2000]
        if not text:
            return refuse(ValueError("Type a request first."))
        try:
            session.submit_query(text)
        except BadInput as exc:
            return refuse(exc)
        return {"ok": True}

    @app.post("/api/stop")
    async def stop():
        session.stop()
        return {"ok": True}

    @app.post("/api/reset")
    async def reset():
        session.reset()
        return {"ok": True}

    return app


def serve_in_thread(app: FastAPI, port: int) -> None:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()


def _dir_bytes(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file() and not f.is_symlink():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def load_real_core(state: ChatState):
    """Download (with sizes shown), verify and load the 7B. Returns the context manager and the core."""
    from huggingface_hub import HfApi, constants
    from organism.core import core_config as cc

    original = cc.load_core_config

    def demo_config(key=None, path=cc.CORE_CONFIG_PATH):
        cfg = original(key, path)
        if cfg.backend == "vllm":   # as the Ep116 entrypoint: room for organs and for long reasoned prompts
            cfg = replace(cfg, gpu_memory_utilization=0.75, parallel_batches=24, max_model_len=16384)
        return cfg

    cc.load_core_config = demo_config
    cfg = demo_config()
    state.emit("system", "Loading the core", f"{cfg.model_name}, frozen. First the weights are downloaded, then their "
               "checksums are checked, then it is loaded onto the GPUs. This takes several minutes.")
    total = None
    try:
        info = HfApi().model_info(cfg.model_name, files_metadata=True)
        total = sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))
    except Exception as exc:  # noqa: BLE001 -- only the total is missing from the progress line
        print(f"could not read the model size: {exc!r}", flush=True)
    cache = Path(constants.HF_HUB_CACHE) / ("models--" + cfg.model_name.replace("/", "--"))
    done = threading.Event()

    def watch() -> None:
        while not done.wait(3):
            got = _dir_bytes(cache) / 1e9 if cache.exists() else 0.0
            state.set_status("downloading core weights", f"{got:.1f} GB" + (f" of {total / 1e9:.1f} GB" if total else ""))

    threading.Thread(target=watch, daemon=True).start()
    state.set_status("downloading core weights")
    try:
        cc.snapshot_dir(cfg.model_name)
    finally:
        done.set()
    state.emit("system", "Weights downloaded", "Checking checksums and loading onto the GPUs.")
    state.set_status("checking checksums and loading the core", "about 5 minutes")
    context = cc.verified_core(log=lambda event, **kw: print(f"{event}: {kw.get('model_name', '')}", flush=True))
    core = context.__enter__()
    core.generate_goes_through_many = cfg.backend == "vllm"
    return context, core


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripted", action="store_true", help="no model: a scripted core, to try the page (CPU)")
    ap.add_argument("--scripted-real-gate", action="store_true", help="with --scripted: the real gate judges the CPU organ")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ORGANISM_CHAT_PORT", "8000")))
    ap.add_argument("--out", default=os.environ.get("ORGANISM_CHAT_OUT", "runs/chat_demo"))
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)      # organ config paths are repo-relative
    code = os.environ.get("ORGANISM_CHAT_CODE") or make_code()
    state = ChatState()
    session = Session(state, out, device="cpu", mode="scripted" if args.scripted else "real")
    serve_in_thread(build_app(session, state, code), args.port)
    print(f"chat server on http://127.0.0.1:{args.port}", flush=True)
    if not os.environ.get("ORGANISM_CHAT_CODE"):
        print(f"access code: {code}", flush=True)
    setup = Path(os.environ.get("ORGANISM_CHAT_SETUP", ""))
    if setup.is_file():
        state.emit("system", "Set-up done", setup.read_text(encoding="utf-8"))
    context = None
    try:
        if args.scripted:
            from ui.chat import scripted

            state.emit("error", "SCRIPTED CORE: this is not a real model",
                       "Its asks and decisions follow a fixed script and organ answers are stubbed. It only shows how "
                       "the page works. Use the sample task “swap”.")
            core, session.run_kwargs = scripted.build(real_gate=args.scripted_real_gate)
        else:
            import torch

            session.device = "cuda" if torch.cuda.is_available() else "cpu"
            if session.device != "cuda":
                raise RuntimeError("no GPU: the 7B and the organ training need two T4 GPUs. On Kaggle choose "
                                   "Settings > Accelerator > GPU T4 x2. To try only the page, run with --scripted.")
            context, core = load_real_core(state)
            session.check_weights = core.assert_weights_unchanged
        session.ready(core)
        state.emit("system", "Ready", "Start a task with “New task”, or load a sample from it.")
        state.set_status("ready")
        session.work()
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001 -- shown on the page, which stays up so it can be read
        import traceback

        state.emit("error", "The core could not be started", repr(exc), detail=traceback.format_exc()[-3000:])
        state.set_status("failed", "see the message in the chat")
        traceback.print_exc()
        while True:
            time.sleep(3600)
    finally:
        if context is not None:
            context.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())

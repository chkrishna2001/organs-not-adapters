"""The chat's web server: serves the page at once, then loads the core and works in the main thread.

    python -m organism.demo.server                 # on a GPU machine as root: the 4-bit 7B core, the real sandbox
    python -m organism.demo.server --scripted      # a scripted core instead of the model (CPU; see organism/demo/scripted.py)

The page keeps no state: everything lives in `DemoState`, so a reload or a second device shows the same chat. The link is
public (a tunnel), so every API call needs the access code.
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
import traceback
from collections import deque
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from organism.demo import gpu, person, tasks
from organism.demo.engine import Engine
from organism.demo.state import DemoState

HERE = Path(__file__).resolve().parent
CODE_LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"
MAX_WRONG_PER_MINUTE = 20
MAX_REQUEST_CHARS = 400


def make_code() -> str:
    return "-".join("".join(secrets.choice(CODE_LETTERS) for _ in range(4)) for _ in range(3))


def page() -> str:
    """The page, with the copy-ready example prompt (the same file the notebooks show) put into its script."""
    html = (HERE / "static" / "index.html").read_text(encoding="utf-8")
    prompt = (HERE / "static" / "example_prompt.txt").read_text(encoding="utf-8")
    return html.replace("__EXAMPLE_PROMPT__", json.dumps(prompt).replace("</", "<\\/"))


def build_app(state: DemoState, engine_box: list, code: str, notice: str, offer: tuple = None) -> FastAPI:
    """`engine_box` is empty until the core has loaded; the page shows the loading progress meanwhile."""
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

    def refuse(message: str) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=400)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(page(),
                            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @app.get("/api/health")
    async def health():
        return {"ok": True}

    @app.get("/api/view")
    async def view(since: int = 0, epoch: str = ""):
        return {**state.view(since, epoch), "ready": bool(engine_box), "tasks": tasks.listing(offer), "notice": notice}

    @app.post("/api/build")
    async def build(request: Request):
        name = str((await request.json()).get("task", ""))
        if not engine_box:
            return refuse("The core is still loading.")
        try:
            started = engine_box[0].build(name)
        except ValueError as exc:
            return refuse(str(exc))
        return {"ok": True} if started else refuse(f"Busy: {state.busy}. Wait for it, or press Stop.")

    @app.post("/api/own")
    async def own(request: Request):
        form = await request.json()
        if not engine_box:
            return refuse("The core is still loading.")
        try:
            spec = person.make_task(*(form.get(k, "") for k in ("title", "description", "requests")))
        except person.SpecError as exc:
            return refuse(str(exc))
        return {"ok": True} if engine_box[0].build_own(spec) else refuse(f"Busy: {state.busy}. Wait for it, or press Stop.")

    async def reply(request: Request, act):
        """A person's answer to a question of the flow."""
        form = await request.json()
        if not engine_box:
            return refuse("The core is still loading.")
        try:
            done = act(engine_box[0], form)
        except ValueError as exc:            # SpecError is one
            return refuse(str(exc))
        return {"ok": True} if done else refuse(f"Busy: {state.busy}. Wait for it, or press Stop.")

    @app.post("/api/missing")
    async def missing(request: Request):
        return await reply(request, lambda e, f: e.missing(str(f.get("id", "")), str(f.get("choice", "")), str(f.get("text", ""))))

    @app.post("/api/mark")
    async def mark(request: Request):
        return await reply(request, lambda e, f: e.mark(str(f.get("id", "")), list(f.get("wrong") or [])))

    @app.post("/api/keep")
    async def keep(request: Request):
        form = await request.json()
        if not engine_box:
            return refuse("The core is still loading.")
        if not isinstance(form.get("yes"), bool):
            return refuse("Say yes or no.")
        try:
            engine_box[0].keep(str(form.get("id", "")), form["yes"])
        except ValueError as exc:
            return refuse(str(exc))
        return {"ok": True}

    @app.post("/api/examples")
    async def examples(request: Request):
        return await reply(request, lambda e, f: e.examples(str(f.get("id", "")), f))

    @app.post("/api/approve")
    async def approve(request: Request):
        form = await request.json()
        if not engine_box:
            return refuse("The core is still loading.")
        if not isinstance(form.get("yes"), bool):
            return refuse("Say yes or no.")
        try:
            done = engine_box[0].decide(str(form.get("id", "")), form["yes"])
        except ValueError as exc:
            return refuse(str(exc))
        return {"ok": True} if done else refuse(f"Busy: {state.busy}. Wait for it, or press Stop.")

    @app.post("/api/anyway")
    async def anyway(request: Request):
        form = await request.json()
        if not engine_box:
            return refuse("The core is still loading.")
        try:
            done = engine_box[0].anyway(str(form.get("id", "")))
        except ValueError as exc:
            return refuse(str(exc))
        return {"ok": True} if done else refuse(f"Busy: {state.busy}. Wait for it, or press Stop.")

    @app.post("/api/provide")
    async def provide(request: Request):
        form = await request.json()
        if not engine_box:
            return refuse("The core is still loading.")
        try:
            engine_box[0].provide(str(form.get("kind", "")), str(form.get("text", "")))
        except ValueError as exc:
            return refuse(str(exc))
        return {"ok": True}

    @app.post("/api/query")
    async def query(request: Request):
        text = str((await request.json()).get("text", "")).strip()
        if not text:
            return refuse("Type a request first.")
        if not engine_box:
            return refuse("The core is still loading.")
        if len(text) > MAX_REQUEST_CHARS:
            return refuse(f"At most {MAX_REQUEST_CHARS} characters.")
        return {"ok": True} if engine_box[0].ask(text) else refuse(f"Busy: {state.busy}. Wait for it, or press Stop.")

    @app.post("/api/stop")
    async def stop():
        if engine_box:
            engine_box[0].stop()
        return {"ok": True}

    return app


def serve_in_thread(app: FastAPI, port: int, host: str = "127.0.0.1") -> None:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()


def lock_paths(hf_home: str) -> list:
    """Private folders the sandbox user must not read: this code (it holds the held-out generators), the home folders, the
    model cache, and the notebook hosts' own work folders."""
    repo = str(Path(__file__).resolve().parents[2])
    return [repo, "/root", hf_home, "/kaggle", "/kaggle/src", "/kaggle/working", "/kaggle/input", "/content"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripted", action="store_true", help="a scripted core, not the model (a stand-in for trying the page)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ORGANISM_DEMO_PORT", "8000")))
    ap.add_argument("--out", default=os.environ.get("ORGANISM_DEMO_OUT", "runs/demo"))
    ap.add_argument("--jail", default="/srv/orgjail")
    ap.add_argument("--given", default="", help="what the user hands over at the start: examples,refusals,inputs (default: the "
                    "evidence run's 300,100,500; the core can ask for more)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 where a platform's proxy must reach it (the page needs the access code)")
    ap.add_argument("--core-url", default="", help="use a core served by an OpenAI-compatible server (e.g. a 70B on a bigger GPU) "
                    "instead of loading one here; the key is read from the first line of stdin")
    ap.add_argument("--core-model", default="", help="the model name that server answers to")
    ap.add_argument("--core-label", default="", help="what the page says the core is, e.g. 'Llama 3.3 70B Instruct (4-bit AWQ)'")
    ap.add_argument("--offer", default="chosen", choices=("chosen", "all"), help="all: every learnable task (the screening)")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    code = os.environ.get("ORGANISM_DEMO_CODE") or make_code()
    state, box = DemoState(), []
    core_now = gpu.BY_KEY[os.environ.get("ORGANISM_DEMO_CORE", "") or gpu.DEFAULT_KEY]
    remote_key = sys.stdin.readline().strip() if args.core_url else ""
    notice = (f"The core here is {args.core_label or args.core_model}, served by a separate server: its weights are not checked "
              "by this demo. The gate is the demo's own, not the pre-registered evidence." if args.core_url else
              "SCRIPTED CORE: no model is running; its steps follow a fixed script." if args.scripted else
              f"The core here is {core_now.label}. {core_now.tested} The gate is the demo's own, not the pre-registered "
              "evidence.")
    serve_in_thread(build_app(state, box, code, notice, tasks.CANDIDATES if args.offer == "all" else None), args.port, args.host)
    print(f"demo server on http://127.0.0.1:{args.port}", flush=True)
    if not os.environ.get("ORGANISM_DEMO_CODE"):
        print(f"access code: {code}", flush=True)
    context = None
    try:
        # not asked of torch: a parent that has touched CUDA cannot fork vLLM's engine process (the launcher has checked for a GPU)
        device = "cpu" if args.scripted else "cuda"
        hf_home = os.environ.get("HF_HOME", "/root/.cache/huggingface")
        if args.scripted:
            from organism.demo import scripted

            core, check_core, secrets_ = scripted.ScriptedCore(), (lambda: None), []
            state.emit("error", "SCRIPTED CORE: not a model", "Its steps and its YES/NO routing follow a fixed script. It only "
                       "shows how the page works.")
        elif args.core_url:
            from organism.demo import remote_core

            core, check_core, secrets_ = remote_core.RemoteChatCore(args.core_url, args.core_model, remote_key), (lambda: None), []
            state.set_status("waking the core's server")
            core.wait_ready(lambda text: state.set_status("waking the core's server", text))
            state.emit("system", "The core", f"{args.core_label or args.core_model}, answering from a separate server. Its weights "
                       "are on that server and are not checked here. It is not the model of the evidence run.")
        else:
            from organism.demo import core as core_mod

            context, core, raw = core_mod.load(state)
            check_core, secrets_ = raw.assert_weights_unchanged, sorted(raw._snapshot.glob("*.safetensors"))
        engine = Engine(state, core, out, Path(args.jail), device, lock=lock_paths(hf_home),
                        secret_files=secrets_, secret_strings=[remote_key] if remote_key else [], check_core=check_core,
                        given=tuple(int(x) for x in args.given.split(",")) if args.given else None)
        if not engine.prepare():
            raise RuntimeError("the sandbox or its tools failed their check; no organ is built without them (see above)")
        box.append(engine)
        state.emit("system", "Ready", "Give the core a task. It says what the task leaves out and answers a few requests for you to check; only if that fails does it ask for examples and propose a build.")
        state.set_status("ready")
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001 -- shown on the page, which stays up so it can be read
        state.emit("error", "The demo could not start", repr(exc), detail=traceback.format_exc()[-3000:])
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

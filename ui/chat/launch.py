"""Sets up a Kaggle T4 x2 session, starts the chat server and opens a free Cloudflare quick tunnel to it, saying what it
is doing at every step. Run by notebooks/organism_chat_demo.ipynb.

    python ui/chat/launch.py                                        # on Kaggle: the 7B
    python ui/chat/launch.py --scripted --no-install --no-tunnel    # anywhere: the page with a scripted core

The link is public, so the page asks for the access code printed here. Stopping the cell stops the server and the tunnel.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CLOUDFLARED = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
TUNNEL_URL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
CORE_KEY = "qwen2.5-7b"
T0 = time.time()


def say(text: str) -> None:
    s = int(time.time() - T0)
    print(f"[{s // 60:02d}:{s % 60:02d}] {text}", flush=True)


def run(cmd: list[str], what: str) -> None:
    """A set-up command with its output, and a line every 20 s while it says nothing."""
    say(f"{what} ...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail: deque = deque(maxlen=30)
    last = [time.time()]
    started = time.time()

    def beat() -> None:
        while proc.poll() is None:
            time.sleep(1)
            if time.time() - last[0] >= 20 and proc.poll() is None:
                last[0] = time.time()
                say(f"  still working: {what} ({int(time.time() - started)} s)")

    threading.Thread(target=beat, daemon=True).start()
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            tail.append(line)
            last[0] = time.time()
            print("      " + line[:200], flush=True)
    if proc.wait() != 0:
        raise SystemExit(f"FAILED: {what} (exit code {proc.returncode}). Its last lines are above.")
    say(f"done: {what} ({int(time.time() - started)} s)")


def check_gpus() -> list[str]:
    say("checking for two GPUs ...")
    try:
        got = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        got = []
    if len(got) < 2:
        raise SystemExit(f"FAILED: found {len(got)} GPU(s), the demo needs 2. On Kaggle open Settings > Accelerator, "
                         "choose 'GPU T4 x2', and run the notebook again.")
    for g in got:
        say("  " + g.split(" (UUID")[0])
    return got


def install() -> None:
    py = sys.executable
    run([py, "-m", "pip", "install", "-q", "uv"], "installing uv")
    run([py, "-m", "uv", "pip", "install", "--python", py, "vllm"], "installing vLLM (the slowest part of set-up)")
    run([py, "-m", "uv", "pip", "uninstall", "--python", py, "torchaudio"], "removing torchaudio (it clashes with vLLM's torch)")
    run([py, "-m", "uv", "pip", "install", "--python", py, "sentence-transformers", "pyyaml", "typer", "fastapi", "uvicorn"],
        "installing the project's other packages")


def fetch_cloudflared(where: Path) -> Path:
    path = where / "cloudflared"
    if not path.exists():
        say("downloading cloudflared (Cloudflare's tunnel program) ...")
        urllib.request.urlretrieve(CLOUDFLARED, path)  # noqa: S310 -- a fixed https address
        path.chmod(0o755)
        say(f"done: cloudflared ({path.stat().st_size / 1e6:.0f} MB)")
    return path


def healthy(base: str) -> bool:
    try:
        req = urllib.request.Request(base + "/api/health", headers={"User-Agent": "organism-chat-demo"})
        with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310
            return r.status == 200
    except OSError:
        return False


def follow(path: Path, stop: threading.Event) -> None:
    """Prints the server's lines in the cell as they are written."""
    pos = 0
    while True:
        try:
            with open(path, "rb") as fh:
                fh.seek(pos)
                new = fh.read()
            cut = new.rfind(b"\n") + 1
            if cut:
                pos += cut
                for line in new[:cut].decode("utf-8", "replace").splitlines():
                    print("  server | " + line[:400], flush=True)
        except OSError:
            pass
        if stop.wait(1):
            return


def open_tunnel(binary: Path, port: int) -> tuple[subprocess.Popen, str]:
    say("opening a Cloudflare quick tunnel (free, no account) ...")
    proc = subprocess.Popen([str(binary), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    found: list[str] = []
    tail: deque = deque(maxlen=20)

    def drain() -> None:       # read for as long as it runs, or its pipe fills and it blocks
        for line in proc.stdout:
            tail.append(line.rstrip())
            m = TUNNEL_URL.search(line)
            if m and not found and m.group(0) != "https://api.trycloudflare.com":
                found.append(m.group(0))

    threading.Thread(target=drain, daemon=True).start()
    until = time.time() + 90
    while not found and proc.poll() is None and time.time() < until:
        time.sleep(0.5)
    if not found:
        proc.terminate()
        raise SystemExit("FAILED: no tunnel address from cloudflared. Its last lines:\n" + "\n".join(tail))
    say(f"tunnel address: {found[0]} (checking that it answers) ...")
    for _ in range(30):
        if healthy(found[0]):
            say("the address answers")
            break
        time.sleep(2)
    else:
        say("the address does not answer from here yet; try it in your browser in a minute")
    return proc, found[0]


def announce(url: str, code: str, url_file: str) -> None:
    link = f"{url}/#code={code}"
    print("\n" + "=" * 78 + f"\n  OPEN THE CHAT:  {link}\n  address:        {url}\n  access code:    {code}\n"
          "  Keep this cell running. Anyone with the link AND the code can use your session.\n" + "=" * 78 + "\n", flush=True)
    if url_file:
        Path(url_file).write_text(f"{url}\n{code}\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripted", action="store_true", help="no model: a scripted core, to try the page")
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--no-tunnel", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--work", default="/kaggle/working" if Path("/kaggle/working").is_dir() else str(REPO / "runs"))
    ap.add_argument("--url-file", default="", help="also write the address and code here (two lines)")
    args = ap.parse_args()
    work = Path(args.work).resolve()
    out = work / "demo_runs"
    out.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    if healthy(base):
        raise SystemExit(f"FAILED: something already answers on port {args.port}. Stop the other cell (or restart the "
                         "session) and run again.")

    setup = []
    if not args.scripted:
        gpus = check_gpus()
        setup.append(f"GPUs: {len(gpus)}")
    if not args.no_install:
        t = time.time()
        install()
        setup.append(f"packages installed with uv in {int(time.time() - t)} s")
    binary = None if args.no_tunnel else fetch_cloudflared(work)
    setup_file = out / "setup.txt"
    setup_file.write_text("; ".join(setup) or "nothing to set up", encoding="utf-8")

    from ui.chat.server import make_code      # after the install: it needs fastapi

    code = os.environ.get("ORGANISM_CHAT_CODE") or make_code()
    env = {**os.environ, "ORGANISM_CHAT_CODE": code, "ORGANISM_CHAT_SETUP": str(setup_file), "ORGANISM_CHAT_OUT": str(out),
           "ORGANISM_CORE_MODEL": os.environ.get("ORGANISM_CORE_MODEL", CORE_KEY), "PYTHONUNBUFFERED": "1",
           "PYTHONPATH": os.pathsep.join(x for x in (str(REPO), str(REPO / "scripts"), os.environ.get("PYTHONPATH", "")) if x)}
    cmd = [sys.executable, "-u", str(REPO / "ui" / "chat" / "server.py"), "--port", str(args.port)]
    if args.scripted:
        cmd.append("--scripted")
    log = out / "server.log"
    say("starting the chat server ...")
    stop = threading.Event()
    server = tunnel = None
    try:
        with open(log, "wb") as fh:
            server = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
        follower = threading.Thread(target=follow, args=(log, stop), daemon=True)
        follower.start()
        until = time.time() + 180
        while not healthy(base):
            if server.poll() is not None or time.time() > until:
                time.sleep(1.5)
                raise SystemExit("FAILED: the chat server did not start. See the server lines above.")
            time.sleep(1)
        say("the chat server is up; the core now loads behind it (the page shows that progress too)")
        url = base
        if binary is not None:
            tunnel, url = open_tunnel(binary, args.port)
        announce(url, code, args.url_file)
        while server.poll() is None:
            time.sleep(2)
            if tunnel is not None and tunnel.poll() is not None:
                say("the tunnel stopped; opening a new one (the address changes, the code does not)")
                tunnel, url = open_tunnel(binary, args.port)
                announce(url, code, args.url_file)
        time.sleep(1.5)
        say(f"the chat server ended (exit code {server.returncode}). See the lines above.")
        return server.returncode
    except KeyboardInterrupt:
        say("stopping")
        return 0
    finally:
        stop.set()
        for proc in (tunnel, server):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    sys.exit(main())

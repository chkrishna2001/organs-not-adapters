"""Local watcher for one Kaggle kernel that does not give up: no time budget, every error (network, API, a sleeping
computer) is logged and polled again. It ends only after two successive polls report a terminal kernel status, then
pulls the results (retrying until that works) and writes a sentinel file. It never touches the kernel.

Tokens come from the environment (set them in your own shell):

    $env:KAGGLE_API_TOKEN = "<your Kaggle token>"; $env:HF_TOKEN = "<your HF token>"
    python scripts/watch_kaggle_kernel.py <owner>/<slug> <hf-repo> <out-dir> <log-file> <done-file>

Stuck in the queue (2026-12-09): Kaggle can leave a kernel QUEUED for hours while the same code pushed under a
new name starts at once, and neither the CLI nor the web page can cancel a queued kernel. With --requeue-minutes and
--repush, a kernel the API still reports QUEUED that long after its push is deleted (it never started, so nothing ran
and nothing is lost) and the push command is run again with "{r}" replaced by "-r1", "-r2", ...; the watcher then
follows <owner>/<slug>-rN and <hf-repo>-rN. The push command must give the new kernel that slug (and, through it, that
HF repo) and mint a fresh token. Every step is logged, so each attempt can be recorded.

    --requeue-minutes 20 --repush "{python} scripts/kaggle_push_dev_population.py --timeout-sec 4200 --slug-suffix -5{r} --owner <owner>"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Infrastructure sits next to the repo; from a worktree (<repo>/.claude/worktrees/<name>/scripts) it is further up.
KAGGLE_CTL = next((p / "Infrastructure" / "kaggle" / "kaggle_ctl.py" for p in Path(__file__).resolve().parents
                   if (p / "Infrastructure" / "kaggle" / "kaggle_ctl.py").exists()),
                  Path(__file__).resolve().parents[2] / "Infrastructure" / "kaggle" / "kaggle_ctl.py")
TERMINAL = ("complete", "error", "cancelled", "cancel_acknowledged", "cancelacknowledged")
POLL_S = 120
CALL_TIMEOUT_S = 180
HF_STATE = r"""
import json, os, sys
from huggingface_hub import hf_hub_download
p = hf_hub_download(sys.argv[1], "kaggle_state.json", token=os.environ["HF_TOKEN"], force_download=True)
print(open(p, encoding="utf-8").read())
"""


def run(cmd: list[str]) -> tuple[int, str]:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=CALL_TIMEOUT_S,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return r.returncode, (r.stdout + r.stderr).strip()


def kernel_status(kernel: str) -> str | None:
    """The status word of `kaggle_ctl.py status`, or None if the poll failed."""
    code, text = run([sys.executable, str(KAGGLE_CTL), "status", kernel])
    for line in text.splitlines():
        if code == 0 and line.startswith(f"{kernel}: "):
            return line.split(": ", 1)[1].strip().split(".")[-1].lower()
    raise RuntimeError(f"status failed (rc {code}): {text[-300:]}")


def hf_state(repo: str) -> str:
    try:
        code, text = run([sys.executable, "-c", HF_STATE, repo])
        if code != 0:
            return f"unreadable (rc {code})"
        s = json.JSONDecoder().raw_decode(text[text.index("{"):])[0]  # warnings may follow on stderr
        age = time.time() - float(s.get("updated_at") or 0)
        return f"status={s.get('status')} age={age:.0f}s"
    except Exception as exc:  # noqa: BLE001
        return f"unreadable ({type(exc).__name__})"


def fresh_hf_status(state: str, since: float) -> str | None:
    """The status word of an hf_state() line written after `since` (less 5 minutes), else None. A kernel started by hand
    on kaggle.com writes there while the API may still say it is queued."""
    m = re.match(r"status=(\S+) age=(-?\d+)s", state)
    return m.group(1) if m and int(m.group(2)) < time.time() - since + 300 else None


REPO_ROOT = Path(__file__).resolve().parents[1]
PUSH_TIMEOUT_S = 900


def repush_command(template: str, n: int) -> list[str]:
    """The push command of attempt n: "{python}" is this interpreter, "{r}" the suffix "-rN". Split on spaces (paths in
    it must not contain any)."""
    return [sys.executable if part == "{python}" else part.replace("{r}", f"-r{n}") for part in template.split()]


def requeue(kernel: str, hf_repo: str, template: str, n: int, log) -> tuple[str, str] | None:
    """Delete a kernel stuck in the queue and push the same code again as <slug>-rN. Returns the new (kernel, hf_repo),
    or None if anything failed (the watcher then keeps following the old kernel, if it still exists)."""
    status = kernel_status(kernel)  # once more, just before deleting: it may have started since the last poll
    if status != "queued":
        log(f"requeue {n}: not deleted, the kernel is now {status}")
        return None
    code, text = run([sys.executable, "-m", "kaggle", "kernels", "delete", "-y", kernel])
    log(f"requeue {n}: delete {kernel} rc {code}: {text[-300:]}")
    if code != 0 or "deleted" not in text.lower():
        return None
    cmd = repush_command(template, n)
    log(f"requeue {n}: pushing again: {' '.join(cmd[1:])}")
    r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=PUSH_TIMEOUT_S, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    new_kernel, new_hf = f"{kernel}-r{n}", f"{hf_repo}-r{n}"
    staged = REPO_ROOT / f".kaggle_push_{new_kernel.split('/', 1)[1]}"
    if staged.exists():  # it holds the minted token
        shutil.rmtree(staged, ignore_errors=True)
    tail = "\n".join(line for line in (r.stdout + r.stderr).splitlines() if "token" not in line.lower() or "minted" in line)
    log(f"requeue {n}: push rc {r.returncode}: {tail[-600:]}")
    if r.returncode != 0 or f"pushed {new_kernel} " not in r.stdout:
        return None
    return new_kernel, new_hf


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("kernel", "hf_repo", "out_dir", "log_file", "done_file"):
        ap.add_argument(name)
    ap.add_argument("--queued-minutes", type=float, help="end with 'still-queued' if the kernel has not left the queue "
                    "after this long (to be set short of the life of the token embedded in it)")
    ap.add_argument("--requeue-minutes", type=float, help="delete and push again a kernel still QUEUED this long after "
                    "its push (needs --repush)")
    ap.add_argument("--repush", help='push command template with "{r}" in the slug suffix; see the module docstring')
    ap.add_argument("--requeue-max", type=int, default=3, help="pushes again at most this many times")
    a = ap.parse_args()
    if bool(a.requeue_minutes) != bool(a.repush) or (a.repush and "{r}" not in a.repush):
        ap.error('--requeue-minutes and --repush go together, and --repush needs "{r}" in the slug suffix')
    started = time.time()
    requeues = 0

    def log(text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(a.log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log(f"watching {a.kernel} (pid {os.getpid()})")
    if not KAGGLE_CTL.exists():
        log(f"done: kaggle_ctl.py not found at {KAGGLE_CTL}")
        Path(a.done_file).write_text("no-kaggle-ctl", encoding="utf-8")
        return
    if not os.environ.get("HF_TOKEN"):  # without it no live progress and no pull from HF (2026-12-08)
        log("WARNING: HF_TOKEN is not set: live progress and the HF pull will fail; start it with "
            "HF_TOKEN set")
    terminal_polls = hf_ended_polls = 0
    while True:
        try:
            try:
                status = kernel_status(a.kernel)
            except Exception as exc:  # noqa: BLE001  -- a kernel saved but never started has no status; HF still counts
                status = "unknown"
                log(f"status unreadable: {exc}"[-200:])
            terminal_polls = terminal_polls + 1 if status in TERMINAL else 0
            state = hf_state(a.hf_repo)
            log(f"kaggle={status} hf {state}")
            ran = fresh_hf_status(state, started)
            hf_ended_polls = hf_ended_polls + 1 if ran in ("finished", "error") else 0
            if terminal_polls >= 2:
                break
            if hf_ended_polls >= 2:
                status = f"hf-{ran}"
                break
            if (status == "queued" and not ran and a.requeue_minutes and requeues < a.requeue_max
                    and time.time() - started > a.requeue_minutes * 60):
                requeues += 1
                new = requeue(a.kernel, a.hf_repo, a.repush, requeues, log)
                if new:
                    a.kernel, a.hf_repo = new
                    started = time.time()  # a fresh push and a fresh token
                    log(f"watching {a.kernel} (attempt {requeues + 1}), HF {a.hf_repo}")
                    terminal_polls = hf_ended_polls = 0
                    continue
            if status in ("queued", "unknown") and not ran and a.queued_minutes and time.time() - started > a.queued_minutes * 60:
                Path(a.done_file).write_text("still-queued", encoding="utf-8")
                log(f"done: still queued after {a.queued_minutes:g} minutes; its token is close to expiry")
                return
        except BaseException as exc:  # noqa: BLE001  -- keep going whatever one poll does
            if isinstance(exc, KeyboardInterrupt):
                raise
            log(f"poll failed, trying again: {exc!r}"[:500])
        time.sleep(POLL_S if terminal_polls == 0 else 30)
    while True:
        try:
            code, text = run([sys.executable, str(KAGGLE_CTL), "pull-results", a.kernel, "--hf-repo", a.hf_repo,
                              "--out-dir", a.out_dir])
            log(f"pull-results rc {code}: {text[-600:]}")
            if code == 0 and (Path(a.out_dir) / "hf").exists():
                break
        except Exception as exc:  # noqa: BLE001
            log(f"pull failed, trying again: {exc!r}"[:500])
        time.sleep(60)
    Path(a.done_file).write_text(status, encoding="utf-8")
    log(f"done: kernel {status}")


if __name__ == "__main__":
    main()

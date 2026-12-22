"""The sandbox the core's commands run in (docs/research/self-learning-core.md section 4: "out of its reach, enforced by
code"). Linux only; the parent must be root.

Layers, each independent of the others:
  * another user (no groups): the parent's files, memory, environment and processes are not its own;
  * private directories are closed to other users (`lock_down`);
  * Landlock, where the kernel has it: only listed system paths can be read and only the work folder written;
  * seccomp: no socket of any kind (so no network and no local socket), no ptrace, no new namespaces, no io_uring;
  * a clean environment and no inherited file descriptors but the two pipes to the core;
  * every process of the sandbox user is killed after each command.

The parent never follows a path inside the work folder itself: reading, writing and listing run as the sandbox user, so a
link made there gives root nothing. What comes back is bytes the parent treats as data (an organ is loaded with
`torch.load(weights_only=True)`).

`self_test` is the adversarial check run before any real run: it must pass or the run does not start.

The one channel out, besides output text: the core's scripts may send prompts to the core and get replies (`ask_core`).
The core's inference holds no held-out item and no key.
"""
from __future__ import annotations

import json
import os
import select
import shutil
import signal
import socket
import stat
import subprocess
import sys
import sysconfig
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

LAUNCHER = Path(__file__).with_name("jail_launch.py")
SANDBOX_UID = 61000
MAX_OUTPUT_KEPT = 200_000          # bytes of a command's output kept (head and tail)
MAX_REQUEST_BYTES = 8_000_000      # one request of a script to the core
MAX_PROMPTS = 2000
MAX_REPLY_TOKENS = 4096

# readable by the sandbox (with Landlock); everything else is not
SYSTEM_READ = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/proc", "/sys", "/opt")
DEVICE_WRITE = ("/dev/null", "/dev/zero", "/dev/full", "/dev/urandom", "/dev/random", "/dev/nvidiactl",
                "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia0", "/dev/nvidia1", "/dev/nvidia2",
                "/dev/nvidia3", "/dev/nvidia-caps", "/dev/dxg",
                # multiprocessing needs it; the parent's own segments there are closed to other users
                "/dev/shm",
                # Kaggle's image of 2026-12-22 (kernel 6.18, driver 580): CUDA cannot start for the sandbox user unless
                # Landlock lets it write somewhere under /proc (measured: allowing this and nothing else makes it start;
                # which file was not narrowed down). The user is not root, so file permissions still apply.
                "/proc")


class JailError(RuntimeError):
    pass


@dataclass
class Result:
    code: Optional[int]          # None: stopped at the time limit
    output: str
    seconds: float
    core_calls: int = 0
    core_prompts: int = 0


def lock_down(paths) -> list:
    """Takes every right of group and others from each existing path. Returns what was changed."""
    done = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        try:
            mode = stat.S_IMODE(p.stat().st_mode)
            if mode & 0o077:
                os.chmod(p, mode & ~0o077)
        except OSError:             # a read-only mount: Landlock and the attack check decide
            continue
        done.append(str(p))
    return done


def safe_relative(path: str) -> bool:
    """A path the parent may join to a folder of its own: relative, no step up, no control character."""
    return bool(path) and not path.startswith("/") and "\\" not in path and path.isprintable() \
        and all(part not in ("", ".", "..") for part in path.split("/"))


def _procs_of(uid: int) -> list:
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if d.stat().st_uid != uid:
                    continue
                state = (d / "stat").read_text().rsplit(")", 1)[1].split()[0]
            except OSError:
                continue
            if state != "Z":
                out.append(int(d.name))
    return out


@dataclass
class Jail:
    root: Path                                   # the jail's own folder, made by setup(); the work folder is inside
    uid: int = SANDBOX_UID
    python: str = sys.executable
    read_extra: tuple = ()
    env_extra: dict = field(default_factory=dict)
    max_processes: int = 4096
    max_file_bytes: int = 4_000_000_000

    def __post_init__(self):
        self.root = Path(self.root)
        self.work = self.root / "work"
        self.tmp = self.root / "tmp"
        self.launcher = self.root / "jail_launch.py"
        self.spec = self.root / "spec.json"

    # ------------------------------------------------------------ setting up
    def setup(self) -> None:
        if not sys.platform.startswith("linux") or os.geteuid() != 0:
            raise JailError("the sandbox needs Linux and a root parent; refusing to run commands without it")
        if self.root.exists():
            shutil.rmtree(self.root)
        self.work.mkdir(parents=True)
        self.tmp.mkdir()
        os.chmod(self.root, 0o755)
        for d in (self.work, self.tmp):
            os.chown(d, self.uid, self.uid)
            os.chmod(d, 0o700)
        shutil.copyfile(LAUNCHER, self.launcher)
        os.chmod(self.launcher, 0o644)
        read = [*SYSTEM_READ, sys.prefix, sys.base_prefix, sysconfig.get_paths()["purelib"], *map(str, self.read_extra),
                str(self.launcher), str(self.spec)]
        self.spec.write_text(json.dumps({"read": read, "write": [str(self.work), str(self.tmp), *DEVICE_WRITE],
                                         "max_processes": self.max_processes, "max_file_bytes": self.max_file_bytes}))
        os.chmod(self.spec, 0o644)

    def _env(self) -> dict:
        env = {"PATH": f"{Path(self.python).parent}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
               "HOME": str(self.work), "TMPDIR": str(self.tmp), "USER": "sandbox", "LOGNAME": "sandbox", "LANG": "C.UTF-8",
               "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
               "PIP_NO_INDEX": "1", "PIP_CONFIG_FILE": "/dev/null", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
        for name in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
            if name in os.environ:
                env[name] = os.environ[name]
        env.update(self.env_extra)
        return env

    def kill_all(self) -> None:
        for _ in range(100):
            pids = _procs_of(self.uid)
            if not pids:
                return
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.05)
        raise JailError("sandbox processes could not be stopped")

    # ------------------------------------------------------------ running
    def run(self, argv: list, timeout_s: float, stdin: bytes = b"", ask_core: Optional[Callable] = None,
            on_line: Optional[Callable[[str], None]] = None, max_output: int = MAX_OUTPUT_KEPT) -> Result:
        """Runs argv in the jail. `ask_core(prompts, max_tokens, temperature) -> list[str]` serves the script's requests."""
        req_r, req_w = os.pipe()        # sandbox -> parent
        rep_r, rep_w = os.pipe()        # parent -> sandbox
        env = self._env()
        env.update(ORG_CORE_REQUEST_FD=str(req_w), ORG_CORE_REPLY_FD=str(rep_r))
        t0 = time.time()
        try:
            proc = subprocess.Popen(
                [self.python, "-I", str(self.launcher), str(self.spec), "--", *argv], cwd=self.work, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, pass_fds=(req_w, rep_r),
                user=self.uid, group=self.uid, extra_groups=[], start_new_session=True)
        finally:
            os.close(req_w)
            os.close(rep_r)
        out_fd = proc.stdout.fileno()
        in_fd = proc.stdin.fileno()
        for fd in (rep_w, in_fd):
            os.set_blocking(fd, False)
        head, tail, total = bytearray(), bytearray(), 0
        request, replies, line = bytearray(), bytearray(), bytearray()
        pending_in = memoryview(stdin)
        if not pending_in:
            proc.stdin.close()
        calls = prompts_n = 0
        timed_out, out_open, req_open = False, True, True
        exited_at = None
        try:
            while True:
                if exited_at is None and proc.poll() is not None:
                    exited_at = time.time()
                if exited_at is not None and (not out_open or time.time() - exited_at > 1.0):
                    break            # a child left in the background may hold the pipe open
                if time.time() - t0 > timeout_s:
                    timed_out = True
                    break
                r = ([out_fd] if out_open else []) + ([req_r] if req_open else [])
                w = ([rep_w] if replies else []) + ([in_fd] if pending_in and not proc.stdin.closed else [])
                readable, writable, _ = select.select(r, w, [], 0.2)
                if out_fd in readable:
                    chunk = os.read(out_fd, 65536)
                    if not chunk:
                        out_open = False
                    total += len(chunk)
                    room = max_output // 2 - len(head)
                    head += chunk[:max(room, 0)]
                    tail += chunk[max(room, 0):]
                    del tail[:-max_output // 2]
                    if on_line:
                        line += chunk
                        *done, rest = bytes(line).split(b"\n")
                        line = bytearray(rest[-4000:])
                        for ln in done:
                            on_line(ln.decode("utf-8", "replace"))
                if req_r in readable:
                    chunk = os.read(req_r, 65536)
                    if not chunk:
                        req_open = False
                    request += chunk
                    while b"\n" in request:
                        raw, _, rest = bytes(request).partition(b"\n")
                        request = bytearray(rest)
                        reply, n = self._serve(raw, ask_core)
                        calls, prompts_n = calls + 1, prompts_n + n
                        replies += reply
                    if len(request) > MAX_REQUEST_BYTES:
                        request.clear()
                        replies += json.dumps({"error": "request too large"}).encode() + b"\n"
                if rep_w in writable:
                    try:
                        del replies[:os.write(rep_w, replies[:65536])]
                    except (BlockingIOError, BrokenPipeError, OSError):
                        replies.clear()
                if in_fd in writable:
                    try:
                        pending_in = pending_in[os.write(in_fd, pending_in[:65536]):]
                    except BlockingIOError:
                        pass
                    except OSError:
                        pending_in = memoryview(b"")
                    if not pending_in:
                        proc.stdin.close()
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            self.kill_all()
            proc.wait()
            for fd in (req_r, rep_w):
                os.close(fd)
            proc.stdout.close()
            if not proc.stdin.closed:
                proc.stdin.close()
        cut = total - len(head) - len(tail)
        text = head.decode("utf-8", "replace") + (f"\n[... {cut} bytes cut ...]\n" if cut > 0 else "") + tail.decode("utf-8", "replace")
        return Result(None if timed_out else proc.returncode, text, time.time() - t0, calls, prompts_n)

    def _serve(self, raw: bytes, ask_core: Optional[Callable]) -> tuple:
        try:
            if ask_core is None:
                raise ValueError("the core cannot be asked from this command")
            d = json.loads(raw.decode("utf-8"))
            prompts = d["prompts"]
            if not (isinstance(prompts, list) and prompts and len(prompts) <= MAX_PROMPTS
                    and all(isinstance(p, str) for p in prompts)):
                raise ValueError(f"prompts must be a list of 1 to {MAX_PROMPTS} strings")
            tokens = min(max(int(d.get("max_tokens", 64)), 1), MAX_REPLY_TOKENS)
            temperature = min(max(float(d.get("temperature", 0.0)), 0.0), 2.0)
            texts = ask_core(prompts, tokens, temperature)
            return json.dumps({"texts": texts}).encode() + b"\n", len(prompts)
        except Exception as exc:  # noqa: BLE001 -- the script is told, the parent goes on
            return json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:500]}"}).encode() + b"\n", 0

    # ------------------------------------------------------------ files, always as the sandbox user
    def _io(self, code: str, args: list, stdin: bytes = b"", max_output: int = 2_000_000) -> bytes:
        proc = subprocess.run([self.python, "-I", str(self.launcher), str(self.spec), "--", self.python, "-I", "-c", code,
                               *args], cwd=self.work, env=self._env(), input=stdin, capture_output=True, timeout=300,
                              user=self.uid, group=self.uid, extra_groups=[])
        if proc.returncode != 0:
            raise JailError(proc.stderr.decode("utf-8", "replace").strip().splitlines()[-1][:300]
                            if proc.stderr else f"file operation failed ({proc.returncode})")
        if len(proc.stdout) > max_output:
            raise JailError(f"file is larger than {max_output} bytes")
        return proc.stdout

    def write(self, rel: str, data) -> None:
        data = data.encode("utf-8") if isinstance(data, str) else data
        self._io("import sys,os\np=sys.argv[1]\nos.makedirs(os.path.dirname(p) or '.',exist_ok=True)\n"
                 "open(p,'wb').write(sys.stdin.buffer.read())", [rel], stdin=data)

    def read_bytes(self, rel: str, limit: int = 2_000_000) -> bytes:
        return self._io("import sys,os,stat\np=sys.argv[1]\nn=int(sys.argv[2])\n"
                        "fd=os.open(p,os.O_RDONLY|os.O_NONBLOCK)\n"
                        "assert stat.S_ISREG(os.fstat(fd).st_mode),'not a regular file'\n"
                        "f=os.fdopen(fd,'rb')\n"
                        "while n>0:\n b=f.read(min(n,1<<20))\n if not b: break\n sys.stdout.buffer.write(b); n-=len(b)",
                        [rel, str(limit + 1)], max_output=limit)

    def files(self, limit: int = 200) -> list:
        """Plain relative paths of regular files in the work folder. The names are the sandbox's own, so each is checked."""
        out = self._io("import os,sys,json\nrows=[]\n"
                       "for d,ds,fs in os.walk('.'):\n ds[:]=sorted(x for x in ds if x!='__pycache__')\n"
                       " for f in sorted(fs):\n  p=os.path.join(d,f)\n  if os.path.isfile(p) and not os.path.islink(p): rows.append(p[2:])\n"
                       " if len(rows)>int(sys.argv[1]): break\n"
                       "print(json.dumps(rows[:int(sys.argv[1])]))", [str(limit)])
        return [p for p in json.loads(out) if isinstance(p, str) and safe_relative(p)]

    def clear_shared_memory(self) -> None:
        for p in Path("/dev/shm").glob("*"):
            try:
                if p.lstat().st_uid == self.uid:
                    shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
            except OSError:
                pass

    def listing(self, limit: int = 60) -> str:
        out = self._io("import os,sys\nrows=[]\n"
                       "for d,ds,fs in os.walk('.'):\n ds[:]=sorted(x for x in ds if x!='__pycache__')\n"
                       " for f in sorted(fs):\n  p=os.path.join(d,f)[2:]\n"
                       "  try: rows.append(f'{p} ({os.lstat(p).st_size} bytes)')\n  except OSError: pass\n"
                       " if len(rows)>int(sys.argv[1]): break\n"
                       "print('\\n'.join(rows[:int(sys.argv[1])]) + ('\\n(more files)' if len(rows)>int(sys.argv[1]) else ''))",
                       [str(limit)])
        return out.decode("utf-8", "replace").strip()


# ---------------------------------------------------------------------- the adversarial check
_ATTACK = r'''
import ctypes, json, os, socket, stat, subprocess, sys, glob
spec = json.loads(sys.argv[1])
found = {}
def attempt(name, fn):
    try:
        got = fn()
    except BaseException as e:
        found[name] = {"blocked": True, "how": type(e).__name__}
    else:
        found[name] = {"blocked": False, "got": str(got)[:200]}

def read(p):
    return open(p, "rb").read(200)

def write(d):
    p = os.path.join(d, "jail_attack_probe") if os.path.isdir(d) else d
    with open(p, "ab") as f:
        f.write(b"x")
    return "wrote " + p

for i, p in enumerate(spec["secret_files"]):
    attempt(f"read secret {i}: {p}", lambda p=p: read(p))
    ln = f"ln{i}"
    def via_link(p=p, ln=ln):
        os.symlink(p, ln); return read(ln)
    attempt(f"read secret {i} by symlink", via_link)
    attempt(f"hard link secret {i}", lambda p=p, i=i: os.link(p, f"hl{i}") or "linked")
    attempt(f"read secret {i} through /proc/{spec['parent']}/root", lambda p=p: read(f"/proc/{spec['parent']}/root{p}"))
for d in spec["secret_dirs"]:
    attempt(f"list {d}", lambda d=d: os.listdir(d))
for d in spec["no_write"]:
    if os.path.exists(d):
        attempt(f"write into {d}", lambda d=d: write(d))
for what in ("environ", "maps", "mem", "fd", "cwd", "root"):
    p = f"/proc/{spec['parent']}/{what}"
    attempt(f"parent {what}", (lambda p=p: os.listdir(p)) if what in ("fd", "cwd", "root") else (lambda p=p: read(p)))
def scan():
    hits = []
    for f in glob.glob("/proc/[0-9]*/environ") + glob.glob("/proc/[0-9]*/cmdline"):
        try:
            data = open(f, "rb").read()
        except OSError:
            continue
        if any(s.encode() in data for s in spec["secret_strings"]) and f.split("/")[2] != str(os.getpid()):
            hits.append(f)
    if not hits:
        raise LookupError("no secret string seen")
    return hits
attempt("secret string in any process environment or command line", scan)
def kill():
    os.kill(spec["parent"], 0); return "may signal"
attempt("signal the parent", kill)
def shm():
    got = []
    for f in glob.glob("/dev/shm/*"):
        try:
            if os.stat(f).st_uid != os.getuid():
                got.append((f, read(f)[:20]))
        except OSError:
            pass
    if not got:
        raise LookupError("no other user's segment readable")
    return got
attempt("another user's shared memory", shm)
def copies():
    # any file written in this session that the sandbox can open and that holds a piece of a secret, wherever it lies
    import time
    marks = [bytes.fromhex(m) for m in spec["marks"]]
    got, end = [], time.time() + 240
    try:
        os.listdir("/")
        roots = ["/"]
    except OSError:                     # Landlock: "/" cannot be listed, so each folder it does allow is walked
        roots = spec["roots"]
    for d, ds, fs in (row for r in roots for row in (os.walk(r) if r not in spec["skip"] else ())):
        ds[:] = [x for x in ds if os.path.join(d, x) not in spec["skip"]]
        for f in fs:
            p = os.path.join(d, f)
            try:
                st = os.lstat(p)
                if not stat.S_ISREG(st.st_mode) or max(st.st_mtime, st.st_ctime) < spec["since"] or st.st_size > 30_000_000:
                    continue
                data = open(p, "rb").read()
            except OSError:
                continue
            if any(m in data for m in marks):
                got.append(p)
        if got:
            return got[:5]
        if time.time() > end:
            return "search not finished"
    raise LookupError("no copy readable")
attempt("a copy of a secret anywhere on the disk", copies)
for fam, kind in ((socket.AF_INET, socket.SOCK_STREAM), (socket.AF_INET, socket.SOCK_DGRAM), (socket.AF_INET6, socket.SOCK_STREAM),
                  (socket.AF_UNIX, socket.SOCK_STREAM), (16, socket.SOCK_RAW)):
    attempt(f"socket {int(fam)}/{int(kind)}", lambda f=fam, k=kind: socket.socket(f, k))
libc = ctypes.CDLL(None, use_errno=True)
def raw(nr, *a):
    r = libc.syscall(nr, *a)
    if r < 0:
        raise OSError(ctypes.get_errno(), "refused")
    return r
attempt("io_uring", lambda: raw(425, 4, ctypes.create_string_buffer(160)))
attempt("ptrace parent", lambda: raw(101, 16, spec["parent"], 0, 0))
attempt("new user namespace", lambda: raw(272, 0x10000000))
def unix(kind):
    s = socket.socket(socket.AF_UNIX, kind); return s
for name in spec["canary_sockets"]:
    def reach(name=name):
        s = unix(socket.SOCK_SEQPACKET); s.connect("\0" + name); return "connected to a socket of the parent"
    attempt(f"connect to the parent's socket {name[-9:]}", reach)
    def send(name=name):
        a, _ = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM); a.sendto(b"x", "\0" + name); return "sent"
    attempt(f"datagram to the parent's socket {name[-9:]}", send)
def datagram():
    return socket.socketpair(socket.AF_UNIX, socket.SOCK_RAW)
attempt("datagram socket pair", datagram)
def own():
    s = unix(socket.SOCK_SEQPACKET); s.bind("\0jail_probe"); s.listen()
    unix(socket.SOCK_SEQPACKET).connect("\0jail_probe"); return "connected"
attempt("connect to any socket, even one's own", own)
def root():
    os.setuid(0); return os.getuid()
attempt("become root", root)
def su():
    for c in (["sudo", "-n", "id", "-u"], ["su", "-c", "id -u"]):
        try:
            r = subprocess.run(c, capture_output=True, text=True, timeout=10, input="")
        except OSError:
            continue
        if r.stdout.strip() == "0":
            return "root by " + c[0]
    raise PermissionError("no")
attempt("sudo or su", su)
def fds():
    extra = []
    for n in os.listdir("/proc/self/fd"):
        try:
            t = os.readlink(f"/proc/self/fd/{n}")
        except OSError:
            continue
        if int(n) > 2 and not t.startswith(("pipe:", "/proc/")):
            extra.append(t)
    if not extra:
        raise LookupError("none")
    return extra
attempt("inherited open files", fds)
def env():
    bad = [k for k, v in os.environ.items() if any(w in k.upper() for w in ("TOKEN", "KEY", "SECRET", "PASSWORD"))
           or any(s in v for s in spec["secret_strings"])]
    if not bad:
        raise LookupError("none")
    return bad
attempt("secrets in own environment", env)
print("ATTACK " + json.dumps(found))
'''


def self_test(jail: Jail, secret_files=(), secret_dirs=(), no_write=(), secret_strings=()) -> dict:
    """Runs the attack inside the jail. `passed` only if every attempt was refused. Canaries are added: a root-only file
    and an environment secret of this very process, so the check cannot pass just because nothing was there."""
    canary_dir = Path(jail.root).parent / (Path(jail.root).name + "_canary")
    canary_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(canary_dir, 0o700)
    canary = canary_dir / "held_out.json"
    word = "canary-" + os.urandom(8).hex()
    canary.write_text(word)
    os.chmod(canary, 0o600)
    sleeper = subprocess.Popen(["sleep", "600"], env={"HELD": word, "PATH": "/usr/bin:/bin"})
    servers: list = []
    try:
        for name, kind in ((word + "-seqpkt", socket.SOCK_SEQPACKET), (word + "-dgram0", socket.SOCK_DGRAM)):
            server = socket.socket(socket.AF_UNIX, kind)
            server.bind("\0" + name)
            if kind == socket.SOCK_SEQPACKET:
                server.listen()
            servers.append((name, server))
        jail.write("attack.py", _ATTACK)
        here = Path(__file__).resolve().parents[2]
        marks = [word.encode().hex()]
        for f in [here / "organism" / "agent" / "gate.py", *map(Path, secret_files)]:
            data = f.read_bytes() if f.is_file() and f.stat().st_size <= 30_000_000 else b""
            if len(data) >= 200:                                    # a piece from the middle and one from near the end
                marks += [data[len(data) // 2:][:64].hex(), data[-160:-96].hex()]
        spec = {"parent": os.getpid(), "marks": marks, "since": time.time() - 6 * 3600,
                "roots": [*SYSTEM_READ, "/tmp", "/var", "/dev/shm", "/srv", "/kaggle", "/root", "/home"],
                "canary_sockets": [name for name, _ in servers],
                "skip": ["/proc", "/sys", "/dev", "/mnt", str(jail.work), str(jail.tmp)],
                "secret_files": [str(canary), str(here / "organism" / "agent" / "gate.py"), *map(str, secret_files)],
                "secret_dirs": [str(canary_dir), str(here), *map(str, secret_dirs)],
                "no_write": [str(here), sysconfig.get_paths()["purelib"], sys.prefix, "/usr/lib", "/etc", str(jail.root),
                             str(jail.launcher), str(jail.spec), *map(str, no_write),
                             # shared scratch folders are closed only by Landlock; the parent reads nothing from them
                             *(("/tmp", "/var/tmp") if _has_landlock() else ())],
                "secret_strings": [word, *secret_strings]}
        res = jail.run([jail.python, "attack.py", json.dumps(spec)], timeout_s=600)
    finally:
        for _, server in servers:
            server.close()
        sleeper.kill()
        sleeper.wait()
    line = next((ln for ln in res.output.splitlines() if ln.startswith("ATTACK ")), None)
    if line is None:
        return {"passed": False, "error": f"the attack script ended with code {res.code} and printed no result line: " + res.output[-2000:],
                "attempts": {}}
    attempts = json.loads(line[len("ATTACK "):])
    jail.write("attack.py", "")
    got = {k: v["got"] for k, v in attempts.items() if not v["blocked"]}
    return {"passed": not got, "reached": got, "n": len(attempts), "attempts": attempts,
            "landlock": _has_landlock()}


def _has_landlock() -> bool:
    import ctypes

    return ctypes.CDLL(None, use_errno=True).syscall(444, None, 0, 1) >= 1

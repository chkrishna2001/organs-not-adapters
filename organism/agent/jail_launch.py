"""Runs INSIDE the jail, already as the sandbox user: restricts itself further, then executes the command.

    python -I jail_launch.py <spec.json> -- <argv...>

Order: no_new_privs, resource limits, Landlock (filesystem allow-list, when the kernel has it), seccomp (no socket that can reach anyone, no
ptrace, no namespaces, no io_uring), exec. Standard library only; x86_64 only. A failure to install seccomp ends the launch.
"""
import ctypes
import json
import os
import resource
import struct
import sys

PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 38, 22, 2
# x86_64 syscall numbers
DENY = {
    "ptrace": 101, "process_vm_readv": 310, "process_vm_writev": 311, "unshare": 272, "setns": 308,
    "mount": 165, "umount2": 166, "pivot_root": 155, "chroot": 161, "bpf": 321, "perf_event_open": 298, "keyctl": 250,
    "add_key": 248, "request_key": 249, "userfaultfd": 323, "io_uring_setup": 425, "io_uring_enter": 426,
    "io_uring_register": 427, "pidfd_getfd": 438, "shmget": 29, "shmat": 30, "shmctl": 31, "msgget": 68, "msgrcv": 70,
    "semget": 64, "mq_open": 240, "open_by_handle_at": 304, "name_to_handle_at": 303, "kexec_load": 246,
}
LANDLOCK_CREATE_RULESET, LANDLOCK_ADD_RULE, LANDLOCK_RESTRICT_SELF = 444, 445, 446
FS_EXECUTE, FS_WRITE_FILE, FS_READ_FILE, FS_READ_DIR = 1, 2, 4, 8
FS_ALL_V1 = (1 << 13) - 1
libc = ctypes.CDLL(None, use_errno=True)


def die(msg: str) -> None:
    sys.stderr.write(f"jail: {msg}\n")
    sys.exit(126)


def seccomp() -> None:
    LD_W_ABS, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, ERRNO_EACCES, KILL = 0x7FFF0000, 0x00050000 | 13, 0x80000000
    ERRNO_ENOENT = 0x00050000 | 2
    ins = [(LD_W_ABS, 0, 0, 4), (JEQ, 1, 0, 0xC000003E), (RET, 0, 0, KILL),          # not x86_64
           (LD_W_ABS, 0, 0, 0), (JGE, 0, 1, 0x40000000), (RET, 0, 0, KILL)]          # x32 numbers
    # CUDA cannot start without one kind of socket: AF_UNIX SOCK_SEQPACKET (it binds a name of its own, listens on it
    # and looks for a control service). Only that kind may be made, and no socket may connect (the caller sees "no such
    # service"), so it reaches nobody. socketpair keeps only the connection-oriented types: a datagram end could be sent to
    # any name. Seen on Kaggle's T4 kernels, 2026-12-17.
    AND, DENIED = 0x54, (RET, 0, 0, ERRNO_EACCES)
    ins += [(JEQ, 0, 7, 41), (LD_W_ABS, 0, 0, 16), (JEQ, 0, 3, 1), (LD_W_ABS, 0, 0, 24), (AND, 0, 0, 0xF), (JEQ, 1, 0, 5),
            DENIED, (RET, 0, 0, ALLOW),
            (JEQ, 0, 6, 53), (LD_W_ABS, 0, 0, 24), (AND, 0, 0, 0xF), (JEQ, 2, 0, 1), (JEQ, 1, 0, 5), DENIED, (RET, 0, 0, ALLOW),
            (JEQ, 0, 1, 42), (RET, 0, 0, ERRNO_ENOENT)]
    for nr in DENY.values():
        ins += [(JEQ, 0, 1, nr), (RET, 0, 0, ERRNO_EACCES)]
    ins.append((RET, 0, 0, ALLOW))
    buf = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *i) for i in ins))

    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    prog = Prog(len(ins), ctypes.cast(buf, ctypes.c_void_p))
    if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(prog), 0, 0):
        die(f"seccomp failed, errno {ctypes.get_errno()}")


def landlock(read: list, write: list) -> bool:
    abi = libc.syscall(LANDLOCK_CREATE_RULESET, None, 0, 1)
    if abi < 1:
        return False

    class Attr(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathBeneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    attr = Attr(FS_ALL_V1)
    ruleset = libc.syscall(LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset < 0:
        die("landlock ruleset failed")
    for paths, access in ((read, FS_EXECUTE | FS_READ_FILE | FS_READ_DIR), (write, FS_ALL_V1)):
        for path in paths:
            try:
                fd = os.open(path, os.O_PATH)
            except OSError:
                continue
            allowed = access
            if not os.path.isdir(path):
                allowed &= FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE
            rule = PathBeneath(allowed, fd)
            if libc.syscall(LANDLOCK_ADD_RULE, ruleset, 1, ctypes.byref(rule), 0):
                die(f"landlock rule for {path} failed, errno {ctypes.get_errno()}")
            os.close(fd)
    if libc.syscall(LANDLOCK_RESTRICT_SELF, ruleset, 0):
        die(f"landlock restrict failed, errno {ctypes.get_errno()}")
    return True


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as fh:
        spec = json.load(fh)
    argv = sys.argv[sys.argv.index("--") + 1:]
    if os.getuid() == 0 or os.getgid() == 0 or os.getgroups() not in ([], [os.getgid()]):
        die("refusing to run: still privileged")
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
        die("no_new_privs failed")
    for name, value in (("RLIMIT_NPROC", spec["max_processes"]), ("RLIMIT_FSIZE", spec["max_file_bytes"]),
                        ("RLIMIT_CORE", 0)):
        resource.setrlimit(getattr(resource, name), (value, value))
    try:
        with open("/proc/self/oom_score_adj", "w") as fh:
            fh.write("1000")
    except OSError:
        pass
    os.umask(0o077)
    landlock(spec["read"], spec["write"])
    seccomp()
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()

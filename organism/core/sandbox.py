"""Sandboxed execution for amplify()'s code-synthesis mode (ORGANISM-SPEC.md
section 4). The core writes a small pure Python function; this module runs
that untrusted, LLM-generated code with a restricted builtins namespace, an
import whitelist, and a hard wall-clock timeout per call.

Threat model: this defends against an LLM accidentally writing something that
touches the filesystem/network/process, not a malicious adversary -- there is
no other party supplying code here. A determined attacker with control over
the synthesized text could likely escape this sandbox (e.g. via introspection
through the allowed builtins); do not reuse this for untrusted third-party
code.
"""
from __future__ import annotations

import builtins
import threading
from typing import Callable

_SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "chr", "dict", "divmod", "enumerate",
    "filter", "float", "int", "isinstance", "len", "list", "map", "max",
    "min", "ord", "pow", "print", "range", "repr", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "zip",
    "True", "False", "None",
)
_ALLOWED_MODULES = frozenset({"re", "string", "math", "itertools", "functools"})
# Ep103: further modules without file, process or network access, allowed only where a caller passes them
HARMLESS_MODULES = ("__future__", "bisect", "collections", "collections.abc", "fractions", "heapq", "operator",
                    "statistics", "typing")


class SandboxError(RuntimeError):
    """Raised when synthesized code fails to compile, execute, or define the
    expected function name, or returns a non-str value."""


def _make_import(allowed: frozenset):
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name not in allowed:
            raise ImportError(f"import of {name!r} is not permitted in synthesized code; permitted: "
                              f"{', '.join(sorted(allowed))}")
        return builtins.__import__(name, globals, locals, fromlist, level)

    return _safe_import


def _sandbox_namespace(extra_modules: tuple = ()) -> dict:
    safe_builtins = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = _make_import(_ALLOWED_MODULES | frozenset(extra_modules))
    namespace: dict = {"__builtins__": safe_builtins}
    # Pre-bind every allowed module by name, not just permit importing it: the
    # synthesis prompt already tells the model these modules are available to
    # use, but a model that calls e.g. `re.search(...)` without also writing
    # `import re` (confirmed happening twice in a real 5-candidate isolation
    # run, 2026-08-28 -- see docs/analysis/phase3-remediation-experiments,
    # Episode 15) previously failed with `NameError: name 're' is not
    # defined`, a harness-classifiable omission rather than a reasoning
    # failure about the actual transformation. Since `_safe_import` already
    # unconditionally permits importing any of these, pre-binding them costs
    # nothing security-wise -- it only removes the redundant requirement that
    # the model also write the import statement for something it was already
    # told it may use. An explicit `import re` in the code still works too
    # (it just rebinds the same module object).
    for module_name in _ALLOWED_MODULES:
        namespace[module_name] = builtins.__import__(module_name)
    return namespace


def compile_sandboxed_function(code: str, fn_name: str = "transform", extra_builtins: tuple = (),
                               extra_modules: tuple = ()) -> Callable[[str], str]:
    """Exec `code` in a restricted namespace and return the callable named
    `fn_name`. Raises SandboxError on any compile/exec failure or if the
    function isn't defined.

    A model frequently appends its own illustrative `print(transform(...))`
    "example usage" call after the function definition (confirmed in a real
    5-candidate isolation run, 2026-08-28). `exec` runs top-level statements
    in order in the same namespace, so if that trailing call raises (e.g. the
    model's own hardcoded example arguments hit a bug in the very function it
    just wrote), `transform` has already been successfully bound by the time
    the exception fires -- but the previous behavior discarded that already-
    working function and reported the whole candidate as a compile failure,
    conflating "the model's optional self-demo happened to crash" with "the
    code never compiled." Tolerate this: only raise SandboxError if `fn_name`
    was never successfully defined, regardless of what happened afterward.
    The function is still validated for real by the caller against the
    caller's own seed inputs (`call_with_timeout`) -- this only changes
    whether an unrelated trailing statement's crash pre-empts that real
    validation."""
    namespace = _sandbox_namespace(extra_modules)
    for name in extra_builtins:
        namespace["__builtins__"][name] = getattr(builtins, name)
    try:
        exec(compile(code, "<synthesized>", "exec"), namespace)  # noqa: S102
    except Exception as exc:
        fn = namespace.get(fn_name)
        if not callable(fn):
            raise SandboxError(f"failed to compile/exec synthesized code: {exc}") from exc
        return fn

    fn = namespace.get(fn_name)
    if not callable(fn):
        raise SandboxError(f"synthesized code did not define a callable {fn_name!r}")
    return fn


def call_with_timeout(fn: Callable[[str], str], arg: str, timeout_s: float = 1.0) -> str:
    """Call fn(arg) with a hard wall-clock timeout. Runs on a daemon thread --
    a genuinely hung call leaks that thread rather than being forcibly
    killed (Python has no cross-platform hard-kill for a running thread;
    acceptable for this research CLI's threat model, see module docstring),
    but the caller always regains control within timeout_s either way."""
    result: dict = {}

    def _target():
        try:
            result["value"] = fn(arg)
        except BaseException as exc:  # must not let synthesized code kill the caller
            result["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise TimeoutError(f"synthesized function did not return within {timeout_s}s")
    if "error" in result:
        raise result["error"]
    if "value" not in result:
        raise SandboxError("synthesized function returned no value")
    value = result["value"]
    if not isinstance(value, str):
        raise SandboxError(f"synthesized function must return str, got {type(value).__name__}")
    return value

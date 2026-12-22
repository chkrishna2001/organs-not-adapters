"""Regression tests for organism.core.sandbox's two fixes made after a real
5-candidate ROT13 code-mode isolation run (2026-08-28) surfaced both bugs:
see docs/analysis/phase3-remediation-experiments/, Episode 15.
"""
import pytest

from organism.core import sandbox


def test_allowed_modules_usable_without_explicit_import():
    # Candidates 3 and 4 of the real run called `re.search(...)` without
    # writing `import re`, despite the prompt permitting that import, and
    # failed with NameError. Allowed modules must now be usable bare.
    code = """
def transform(query):
    m = re.search(r"'([a-z]+)'", query)
    return m.group(1) if m else ""
"""
    fn = sandbox.compile_sandboxed_function(code, "transform")
    assert sandbox.call_with_timeout(fn, "Encode 'hello' in the cipher") == "hello"


def test_explicit_import_of_allowed_module_still_works():
    code = """
import re
def transform(query):
    return re.sub(r"[^a-z]", "", query)
"""
    fn = sandbox.compile_sandboxed_function(code, "transform")
    assert sandbox.call_with_timeout(fn, "a1b2c3") == "abc"


def test_trailing_example_usage_crash_does_not_fail_compilation():
    # Candidate 2 of the real run defined a working-enough `transform`, then
    # appended `print(transform("some literal"))` as a self-demo -- and that
    # literal call happened to raise inside the model's own buggy logic,
    # which previously discarded the already-defined function and reported
    # the whole candidate as a compile failure. The real seed-based call
    # (call_with_timeout, not the model's own demo call) is what must decide
    # pass/fail.
    code = """
def transform(query):
    return query.upper()

print(transform(1 // 0))
"""
    fn = sandbox.compile_sandboxed_function(code, "transform")
    assert sandbox.call_with_timeout(fn, "abc") == "ABC"


def test_function_never_defined_still_raises_sandbox_error():
    code = """
print("no transform defined here")
"""
    with pytest.raises(sandbox.SandboxError):
        sandbox.compile_sandboxed_function(code, "transform")


def test_syntax_error_still_raises_sandbox_error():
    code = """
def transform(query)
    return query
"""
    with pytest.raises(sandbox.SandboxError):
        sandbox.compile_sandboxed_function(code, "transform")


def test_trailing_crash_before_function_definition_still_raises():
    # The trailing-crash tolerance must not mask a REAL failure to define the
    # function at all -- only a crash that happens strictly after transform
    # was already successfully bound.
    code = """
raise ValueError("boom before transform is ever defined")

def transform(query):
    return query
"""
    with pytest.raises(sandbox.SandboxError):
        sandbox.compile_sandboxed_function(code, "transform")

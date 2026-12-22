import re

from typer.testing import CliRunner

from organism.cli import app

runner = CliRunner()


def test_status_prints_hash_and_registry_count():
    # Uses the real (default) registry, whose organ count grows as later phases
    # hand-register more organs -- assert structure, not a specific count.
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert "Core weight hash:" in result.output
    match = re.search(r"Registered organs: (\d+)", result.output)
    assert match is not None
    assert int(match.group(1)) >= 0

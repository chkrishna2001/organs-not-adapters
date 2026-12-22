import os

import pytest

# Every FrozenCore() with no explicit model name (e.g. `organism status`, scripts
# under test) resolves the configured core, whose default is now the 7B. Force the
# 1.5B for the whole test process so no test can ever download or load the 7B.
os.environ["ORGANISM_CORE_MODEL"] = "qwen2.5-1.5b"

from organism.core.frozen_core import CORE_MODEL_NAME, FrozenCore


@pytest.fixture(scope="session")
def frozen_core() -> FrozenCore:
    """Load the frozen core once per test session. Pinned to the 1.5B (fp32, single
    device) on purpose: the configured default core is the 7B, which the test suite
    must never load on a laptop."""
    return FrozenCore(model_name=CORE_MODEL_NAME)

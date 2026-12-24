import subprocess

import pytest

pytestmark = [
    pytest.mark.forked,
]


@pytest.fixture
def run_neurodamus():
    """Run the real CLI, retaining diagnostics and bounding accidental hangs."""
    def run(config_file, *, check=True):
        result = subprocess.run(["neurodamus", config_file], capture_output=True,
                                text=True, timeout=120)
        if check:
            assert result.returncode == 0, result.stdout + result.stderr
        return result
    return run

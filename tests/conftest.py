import pytest

from gcp_collimator.log import reset_logging


@pytest.fixture(autouse=True)
def _clean_logging():
    """Handlers installed by a test (setup_logging, the CLI) must not outlive it."""
    yield
    reset_logging()

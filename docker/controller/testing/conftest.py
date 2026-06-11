from controller import config
import pytest


@pytest.fixture(autouse=True)
def reset_config_state():
    """
    Clears the globally cached GAMS directory state before and after each test
    to prevent mocked paths from leaking into E2E tests.
    """
    config._gams_dir = None
    yield
    config._gams_dir = None

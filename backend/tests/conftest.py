import os

import pytest
from dotenv import load_dotenv

# Load environment variables from .env at test startup
load_dotenv()


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: mark a test as an integration test that may hit live services")


@pytest.fixture(scope="session")
def github_token():
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        pytest.skip("GITHUB_TOKEN not set; skipping integration test")
    return token

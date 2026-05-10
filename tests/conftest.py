import os

os.environ["QDRANT_PATH"] = ":memory:"
os.environ["COLLECTION_NAME"] = "varynt_test_collection"

import pytest

from app import store


@pytest.fixture(autouse=True)
def _reset_collection_between_tests():
    store.reset()
    yield
    store.reset()

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import pytest

from tests.fixtures.mutate import DATASET


@pytest.fixture(scope="session")
def dataset_root() -> Path:
    return DATASET

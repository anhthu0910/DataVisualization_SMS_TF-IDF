import pandas as pd
import pytest
from pathlib import Path

@pytest.fixture
def df():
    project_root = Path(__file__).resolve().parent.parent
    return pd.read_csv(project_root / "data" / "processed" / "sms_dedup.csv")

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validate_data import validate  # noqa: E402


def test_dataset_valide():
    df = pd.read_csv("data/patients.csv")
    validate(df)


def test_valeur_manquante_detectee():
    df = pd.read_csv("data/patients.csv")
    df.loc[0, "mean_radius"] = None
    with pytest.raises(AssertionError):
        validate(df)

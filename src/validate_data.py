"""Contrôles de données : arrêt immédiat (fail-fast) au moindre problème."""
import pandas as pd

EXPECTED_ROWS_MIN = 100


def validate(df: pd.DataFrame, target: str = "diagnosis") -> None:
    assert len(df) >= EXPECTED_ROWS_MIN, "Trop peu de patients."
    assert target in df.columns, f"Colonne cible {target} absente."
    assert df[target].isin([0, 1]).all(), "La cible doit valoir 0 ou 1."
    assert not df.isnull().values.any(), "Valeurs manquantes détectées dans le jeu de données."


if __name__ == "__main__":
    validate(pd.read_csv("data/patients.csv"))
    print("OK: dataset valide")

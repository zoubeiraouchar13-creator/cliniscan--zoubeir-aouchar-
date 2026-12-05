"""Fabrique le fichier des patients de CliniScan : data/patients.csv.

Usage :
    python make_data.py --version 1   # 469 patients (premier envoi)
    python make_data.py --version 2   # 569 patients (100 nouveaux patients)

Source : jeu public « Breast Cancer Wisconsin » fourni par scikit-learn.
Colonne cible : diagnosis (1 = tumeur maligne, 0 = tumeur bénigne).
"""
import argparse
from pathlib import Path

from sklearn.datasets import load_breast_cancer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()

    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    # Dans scikit-learn, target = 0 pour « malignant » : on inverse,
    # pour que la classe positive (1) soit la tumeur maligne.
    df["diagnosis"] = 1 - df.pop("target")
    df.insert(0, "patient_id", [f"P{i:04d}" for i in range(1, len(df) + 1)])

    # Ordre fixe (graine 2026) : la version 1 garde les 469 premiers patients.
    df = df.sample(frac=1.0, random_state=2026).reset_index(drop=True)
    if args.version == 1:
        df = df.head(469)

    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/patients.csv", index=False)
    print(f"data/patients.csv : {len(df)} patients, {df['diagnosis'].sum()} tumeurs malignes")


if __name__ == "__main__":
    main()

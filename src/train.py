"""Entraîne le modèle de CliniScan et écrit ses artefacts.

Sorties : models/model.joblib, artifacts/metrics.json,
          artifacts/metrics.txt, artifacts/confusion_matrix.png
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

from validate_data import validate


def main():
    cfg = yaml.safe_load(open("config/train.yaml", encoding="utf-8"))
    df = pd.read_csv(cfg["data"]["path"])
    target = cfg["data"]["target"]
    validate(df, target)

    X = df.drop(columns=[target] + cfg["data"]["drop"])
    y = df[target]
    seed = cfg["split"]["random_state"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["split"]["test_size"], random_state=seed,
        stratify=y if cfg["split"]["stratify"] else None)

    clf = RandomForestClassifier(
        n_estimators=cfg["model"]["n_estimators"],
        max_depth=cfg["model"]["max_depth"],
        random_state=seed)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    metrics = {
        "n_test": int(len(y_test)),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
    }

    Path("models").mkdir(exist_ok=True)
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(clf, "models/model.joblib")
    with open("artifacts/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open("artifacts/metrics.txt", "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["bénigne (0)", "maligne (1)"])
    plt.savefig("artifacts/confusion_matrix.png", bbox_inches="tight", dpi=120)
    print("Train OK:", metrics)


if __name__ == "__main__":
    main()

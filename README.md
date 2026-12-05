# CliniScan : aide au repérage des tumeurs malignes

Installation (PowerShell, Python 3.11) :

    py -3.11 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Lancer :

    python make_data.py --version 1
    python -m pytest -q
    python src/train.py

Contenu du kit :

| Fichier | Rôle |
|---|---|
| make_data.py | fabrique data/patients.csv (version 1 ou 2) |
| config/train.yaml | réglages : données, découpage, graine, modèle |
| src/validate_data.py | contrôles de données (un contrôle à compléter) |
| src/train.py | entraînement et artefacts (models/, artifacts/) |
| tests/test_data.py | tests pytest des données |
| requirements.txt | bibliothèques, versions encadrées |
| .gitignore | ce que Git ne doit jamais suivre |
| ci_template.yml | modèle du workflow GitHub Actions à compléter |

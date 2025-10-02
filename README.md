# Tax Fraud Detection
Pipeline complet pour la détection de fraude fiscale sur données tabulaires : préparation des données, entraînement de modèles, évaluation robuste (déséquilibre des classes), interprétabilité (SHAP), et export du modèle.

## Caractéristiques
- Données tabulaires (CSV) avec gestion des valeurs manquantes et encodage.
- Modèles comparés : Logistic Regression, RandomForest, XGBoost (si dispo).
- Équilibrage : class weights / scale_pos_weight, métriques adaptées (PR-AUC).
- Interprétabilité : SHAP global/local (si `shap` installé).
- Reproductibilité : seeds, CI, tests unitaires minimaux.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pre-commit install
```

## Données
Placez vos CSV dans `data/` :
- `train.csv` : données d'entraînement avec la colonne cible.
- `test.csv`  : données de test avec la colonne cible.
Voir `README_data.md` pour le schéma attendu et la configuration.

## Entraînement
```bash
python scripts/train.py --config configs/train.yaml
```

## Évaluation
```bash
python scripts/eval.py --config configs/eval.yaml
```

## Prédiction (inférence)
```bash
python scripts/infer.py --model artifacts/model.joblib --input data/test.csv --output artifacts/predictions.csv
```

## Interprétabilité (SHAP)
Des figures SHAP seront enregistrées dans `artifacts/` si la lib `shap` est installée.

## Structure
```
tax-fraud-detection/
  ├─ README.md
  ├─ MODEL_CARD.md
  ├─ LICENSE
  ├─ CITATION.cff
  ├─ pyproject.toml
  ├─ requirements.txt
  ├─ .pre-commit-config.yaml
  ├─ .github/workflows/ci.yml
  ├─ src/tax_fraud/
  │   ├─ __init__.py
  │   ├─ data.py
  │   ├─ models.py
  │   ├─ metrics.py
  │   └─ utils.py
  ├─ scripts/
  │   ├─ prepare_data.py
  │   ├─ train.py
  │   ├─ eval.py
  │   └─ infer.py
  ├─ configs/
  │   ├─ train.yaml
  │   └─ eval.yaml
  ├─ notebooks/
  │   └─ 01_quickstart.ipynb
  ├─ data/
  │   └─ README_data.md
  └─ assets/
```

## Licence & Citation
- Licence : MIT (voir `LICENSE`).
- Voir `CITATION.cff` pour citer ce dépôt.

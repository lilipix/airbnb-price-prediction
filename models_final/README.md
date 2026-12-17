# Airbnb Price Prediction — utilisation dans Streamlit

Copier le dossier `models_final/` à la racine du projet. Les trois pipelines contiennent déjà leur prétraitement. Le dossier fonctionne sans les données d’entraînement, sans les notebooks et sans les anciens dossiers d’expériences.

## Installation et vérification

Utiliser Python 3.10.12 avec les versions de bibliothèques de `requirements.txt`. Streamlit reste une dépendance de l’application.

```bash
python -m pip install -r models_final/requirements.txt
python models_final/predict.py
```

Le script affiche les quatre estimations pour l’appartement fictif de `example.json`. Le résultat de référence de la moyenne est d’environ 166,03 € par nuit. Charger uniquement des fichiers Joblib de confiance.

## Exemple pour l’application

```python
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from models_final.predict import META, predict_prices

choices = META["choices"]
options = list(choices)
choice = st.selectbox(
    "Modèle", options, index=options.index(META["default_model"]),
    format_func=lambda key: choices[key]["label"]
)
# Remplacer cet exemple par les 24 réponses du formulaire.
values = json.loads(Path("models_final/example.json").read_text(encoding="utf-8"))
price = predict_prices(pd.DataFrame([values]), choice)[0]
st.metric("Prix estimé par nuit", f"{price:.2f} €")
```

## Préparer le formulaire

- `features.json` donne les 24 noms, les types, les descriptions, les catégories et les quartiers par ville. Les plages numériques décrivent les données d’entraînement.
- Conserver les libellés des catégories, notamment les noms des villes en minuscules. Le mois de collecte est une chaîne parmi `"3"`, `"6"` et `"9"`. Ce mois indique la période du relevé. Il ne garantit pas la disponibilité ni le prix à une date de séjour.
- Pour chaque équipement, utiliser 1 pour oui, 0 pour non et `np.nan` en cas d’information inconnue. Une liste d’équipements explicitement vide donne sept zéros.
- Si le logement n’a aucun avis, utiliser `number_of_reviews=0`, `sans_avis=1` et une note manquante. Les réponses doivent décrire le même logement.
- Fournir les 24 colonnes à chaque prédiction. La fonction les remet dans l’ordre attendu et conserve les données numériques manquantes pour les pipelines.
- La sortie est en euros par nuit. Ne pas appliquer `expm1`. Les modèles sont chargés à la première utilisation et gardés en mémoire. Redémarrer l’application après un remplacement des modèles.

## Modèles et résultats

Le choix par défaut `ensemble` combine à parts égales CatBoost et HistGradientBoosting optimisés en V2.5. Leurs fichiers et poids sont dans `model_metadata.json`. Les autres choix sont `catboost`, `histgradientboosting` et `random_forest` (V2.4).

Les CSV distinguent `validation` et `test` dans la colonne `Split`. Les deux références V1 servent à la comparaison uniquement. Le temps de prédiction est mesuré en secondes pour tout le lot. La MAE officielle du modèle retenu sur le test est de 83,07 € par nuit. Elle varie fortement selon la ville et la gamme de prix. Ce chiffre ne constitue pas une marge d’erreur garantie pour une annonce.

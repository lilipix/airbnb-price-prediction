# Prédiction du prix d’une nuit sur Airbnb

Ce projet utilise les données d’Inside Airbnb pour estimer le prix d’une nuit à Paris, à Lyon, à Bordeaux et au Pays basque.

**[Essayer l’application en ligne](https://airbnb-price-prediction-vz2nioaenhlkygvdc2pqsv.streamlit.app/)** · [Voir le guide et les captures d’écran](#application-streamlit)

## Présentation du projet

- [Présentation du projet (PDF)](docs/presentation/Airbnb_Presentation_Machine_Learning.pdf)
- [Présentation PowerPoint](docs/presentation/Airbnb_Presentation_Machine_Learning.pptx)

## Jeu de données

Le fichier `data/airbnb_clean.csv.gz` contient les données nettoyées, soit 175 907 lignes et 42 colonnes. Vous pouvez le lire directement avec pandas, sans le décompresser.

```python
import pandas as pd

df = pd.read_csv("data/airbnb_clean.csv.gz", compression="gzip")
```

Le notebook `notebooks/AirBnB_1_collecte_nettoyage2.ipynb` a généré cette archive à partir de 16 relevés détaillés des annonces, à raison de quatre dates par zone géographique. Les données proviennent d’[Inside Airbnb](https://insideairbnb.com/get-the-data/) et sont diffusées sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Reproduire le nettoyage

Suivez les [instructions d’installation pour les notebooks](#installation), puis exécutez le notebook depuis la racine du projet. Il télécharge les fichiers sources dans `data/raw/` et **remplace le jeu de données existant** dans `data/airbnb_clean.csv.gz`. Git ne suit pas les fichiers bruts.

Le notebook complète la liste des dates saisies manuellement avec les liens trouvés sur Inside Airbnb. La recherche automatique peut manquer certaines dates et les anciennes archives peuvent devenir indisponibles. Le résultat peut donc varier selon les fichiers disponibles et les dates configurées.

## Limites des données et précautions

- Les 115 336 lignes des quatre fichiers de décembre 2025 ne contiennent aucun prix. Après suppression des lignes sans prix, le jeu de données couvre la période de mars à septembre 2026.
- Le nettoyage conserve les valeurs manquantes des variables explicatives pour permettre leur imputation lors de la modélisation. Trois colonnes sont entièrement vides (`instant_bookable`, `host_response_rate` et `host_acceptance_rate`). Il faut prévoir un traitement adapté ou les exclure. Le nombre de salles de bain est extrait du texte de l’annonce lorsqu’il est disponible.
- Tous les prix renseignés sont conservés, y compris ceux inférieurs à 10 € ou supérieurs au 99ᵉ percentile. Pour éviter les fuites de données, répartissez les annonces selon leur identifiant `id`. Utilisez uniquement les données d’entraînement pour ajuster les méthodes d’imputation et calculer les éventuels seuils de filtrage par percentile.
- Le nettoyage écarte les lignes qui présentent certaines valeurs extrêmes dans les autres variables et plafonne `maximum_nights` à 1 125. Une valeur manquante dans ces variables n’entraîne pas la suppression de la ligne.
- La détection des doublons repose sur une partie des colonnes. Les relevés conservés ne constituent donc pas une série temporelle complète.

## Apprentissage automatique

L’objectif est de prédire le prix d’une nuit à partir de la localisation du logement, de ses caractéristiques, de ses équipements et de la période de collecte.

### Méthodologie

Les données sont réparties en trois sous-ensembles indépendants.

| Sous-ensemble        | Observations | Utilisation                                                 |
| -------------------- | -----------: | ----------------------------------------------------------- |
| Entraînement (70 %) |      123 115 | Entraînement des modèles et réglage des hyperparamètres |
| Validation (15 %)    |       26 438 | Comparaison et sélection des modèles                      |
| Test (15 %)          |       26 354 | Évaluation finale                                          |

La méthode `GroupShuffleSplit` regroupe les observations par identifiant d’annonce pour éviter qu’un même logement apparaisse dans plusieurs sous-ensembles.

Chaque chaîne de traitement associe le prétraitement des données à un modèle de régression. Le traitement des valeurs manquantes, l’encodage des catégories et la mise à l’échelle des variables dépendent de l’algorithme.

### Modèles évalués

La comparaison initiale porte sur sept modèles de régression.

- Modèle de référence (`DummyRegressor`)
- Régression Ridge
- Régression par les k plus proches voisins
- Forêt aléatoire (Random Forest)
- Gradient Boosting
- Gradient Boosting par histogrammes
- CatBoost

Trois indicateurs permettent de comparer leurs performances.

- **L’erreur absolue moyenne (MAE)** mesure l’écart absolu moyen entre le prix estimé et le prix observé, en euros par nuit. C’est le principal critère de sélection.
- **La racine de l’erreur quadratique moyenne (RMSE)** donne davantage de poids aux erreurs importantes.
- **Le coefficient de détermination (R²)** compare les prédictions du modèle à une prédiction constante égale à la moyenne des prix observés.

### Optimisation des modèles

Toutes les expériences utilisent le même jeu de validation pour mesurer l’effet de chaque modification sur la précision des prédictions.

| Version     | Expérience                                         | Meilleure MAE en validation |
| ----------- | --------------------------------------------------- | --------------------------: |
| Référence | `DummyRegressor`                                  |                   155,92 € |
| V1          | Comparaison initiale des modèles                   |                    99,41 € |
| V2.1        | Ajout d’une variable temporelle                    |                   100,20 € |
| V2.2        | Transformation logarithmique du prix                |                    87,06 € |
| V2.3        | Variable temporelle et transformation logarithmique |                    86,58 € |
| V2.4        | Création de variables décrivant les équipements  |                    84,05 € |
| V2.5        | Optimisation des hyperparamètres                   |                    80,93 € |
| V2.6        | Filtrage des prix extrêmes à l’entraînement     |                    82,84 € |
| V2.7        | Combinaison de modèles                             |          **80,32 €** |

L’optimisation des hyperparamètres s’appuie sur `RandomizedSearchCV` et `GroupKFold`. Le filtrage des prix extrêmes a été écarté car il réduisait la précision globale.

Le modèle final calcule la moyenne à parts égales des prédictions de deux modèles optimisés, CatBoost et le Gradient Boosting par histogrammes.

### Variables retenues

Les modèles finaux utilisent 24 variables réparties en six catégories.

| Catégorie                 | Variables                                                                                                |
| -------------------------- | -------------------------------------------------------------------------------------------------------- |
| Localisation               | Ville, quartier, latitude et longitude                                                                   |
| Logement                   | Type de bien, type de logement, capacité d’accueil, nombre de chambres, de lits et de salles de bain   |
| Conditions de réservation | Nombre minimal de nuits                                                                                  |
| Hôte et avis              | Statut Superhost, nombre d’avis, note et indicateur d’absence d’avis                                  |
| Période                   | Mois de collecte, utilisé pour approximer la période de location                                       |
| Équipements               | Sèche-linge, climatisation, lave-vaisselle, piscine, baignoire, espace de travail et balcon ou terrasse |

Le fichier [models_final/features.json](models_final/features.json) précise le type et les valeurs acceptées pour chaque variable.

## Résultats finaux

La sélection du modèle combiné repose sur le jeu de validation. L’évaluation finale utilise un jeu de test indépendant dont les annonces n’ont servi ni à l’entraînement ni à la sélection des modèles.

| Modèle                                      |                MAE |      RMSE |    R² |
| -------------------------------------------- | -----------------: | --------: | -----: |
| Modèle de référence                       |          158,20 € | 562,84 € | -0,027 |
| CatBoost V1                                  |          104,56 € | 525,28 € |  0,106 |
| Forêt aléatoire                            |           88,31 € | 482,94 € |  0,244 |
| CatBoost optimisé                           |           83,78 € | 482,86 € |  0,244 |
| Gradient Boosting par histogrammes optimisé |           83,54 € | 475,79 € |  0,266 |
| **Modèle combiné (50/50)**           | **83,07 €** | 478,20 € |  0,259 |

Sur le jeu de test, le modèle combiné réduit l’erreur absolue moyenne de **47,49 %** par rapport au modèle de référence et de **20,56 %** par rapport à la première version de CatBoost.

### Résultats par destination

| Destination | MAE sur le jeu de test |
| ----------- | ---------------------: |
| Lyon        |               33,84 € |
| Bordeaux    |               35,82 € |
| Pays basque |               52,03 € |
| Paris       |              102,94 € |

### Limites du modèle

La précision varie selon la destination et la gamme de prix. Les nuitées à plus de 1 401,98 € représentent environ 1 % des observations du jeu de test, mais concentrent près de 94 % de la somme des carrés des erreurs du modèle combiné. Cela explique la RMSE élevée et contribue au faible R².

Plusieurs facteurs limitent la précision des estimations.

- Seules trois périodes de collecte sont exploitables.
- Les dates de collecte servent à approximer les dates de location.
- Les données ne renseignent pas certains facteurs importants, comme la superficie du logement, la qualité de la décoration ou les événements locaux.
- Le prix des logements haut de gamme reste difficile à estimer.

## Structure du projet

```text
airbnb-price-prediction/
├── data/                 # Jeu de données
├── notebooks/            # Préparation des données et modélisation
├── analysis/             # Analyse exploratoire
├── models/               # Premiers modèles entraînés
├── experiments/          # Expériences d’optimisation
├── models_final/         # Modèles finaux et fonction de prédiction
├── reports/
│   └── figures/          # Graphiques d’évaluation
├── app.py                # Application Streamlit
├── requirements.txt      # Application Streamlit et modèles
├── requirements-dev.txt  # Application, notebooks et analyses
└── README.md
```

### Notebooks de modélisation

| Notebook                         | Description                                                                                |
| -------------------------------- | ------------------------------------------------------------------------------------------ |
| `model_comparison.ipynb`       | Prétraitement initial, entraînement et comparaison des sept modèles                     |
| `model_optimization.ipynb`     | Création de variables, réglage des hyperparamètres et essais de combinaison de modèles |
| `model_final_evaluation.ipynb` | Évaluation finale sur le jeu de test et export des modèles                               |

Les notebooks contiennent les résultats des expériences et les graphiques associés. Les options d’entraînement sont désactivées par défaut pour éviter d’écraser les modèles existants.

## Installation

Depuis la racine du projet, créez et activez un environnement virtuel. Le projet a été testé avec Python 3.10.12.

```bash
python -m venv .venv
source .venv/bin/activate
```

Pour **l’application seule**, installez les dépendances de Streamlit et des modèles.

```bash
python -m pip install -r requirements.txt
```

Pour **les notebooks et l’entraînement**, utilisez la commande suivante. Le fichier `requirements-dev.txt` inclut déjà `requirements.txt`.

```bash
python -m pip install -r requirements-dev.txt
```

Lancez Jupyter avec `python -m jupyter lab` depuis la racine du projet. Dans VS Code, sélectionnez le noyau Python de `.venv` dans le notebook.

## Application Streamlit

[Ouvrez l’application en ligne](https://airbnb-price-prediction-vz2nioaenhlkygvdc2pqsv.streamlit.app/) pour estimer le prix d’une nuit en euros et le comparer aux prix observés dans le même quartier. L’application charge directement les modèles déjà entraînés depuis [models_final/](models_final/).

### Lancer l’application en local

Après avoir [installé les dépendances du projet](#installation), gardez l’environnement virtuel actif et exécutez cette commande depuis la racine du projet.

```bash
python -m streamlit run app.py
```

Ouvrez [http://localhost:8501](http://localhost:8501) sur l’ordinateur où vous avez lancé Streamlit. Gardez le terminal ouvert pendant l’utilisation de l’application. Si Streamlit utilise un autre port, suivez le lien local affiché dans le terminal.

### Déployer sur Streamlit Community Cloud

Sélectionnez `app.py` comme fichier principal. Community Cloud utilise le fichier `requirements.txt` à la racine du dépôt. Les outils de développement restent dans `requirements-dev.txt`.

### Estimer le prix d’une nuit

1. Choisissez un modèle dans la barre latérale. Par défaut, le **Modèle combiné** calcule la moyenne des prédictions de CatBoost et du Gradient Boosting par histogrammes, tous deux optimisés. Vous pouvez aussi sélectionner l’un de ces modèles ou la forêt aléatoire.
2. Sélectionnez la localisation, le type de logement, le type de bien et le mois de référence. Renseignez la capacité d’accueil, la durée minimale du séjour, les avis, le profil de l’hôte et les équipements.
3. Après chaque modification, cliquez sur **Estimer le prix** en bas du formulaire pour actualiser le résultat.

![Formulaire Streamlit avec une estimation de 248 € par nuit pour un appartement d’une chambre pouvant accueillir trois personnes dans le quartier du Luxembourg à Paris](docs/screenshots/streamlit-estimate.png)

### Comparer l’estimation aux prix du quartier

Dans cet exemple, le modèle estime la nuit à **248 €**, soit 38 € de moins que le prix médian du quartier (**286 €**). La moitié centrale des prix observés se situe entre 179 € et 472 €. Cette fourchette décrit les prix du quartier, tous types de logements confondus. Elle ne mesure pas l’incertitude de la prédiction.

Sur l’histogramme, la ligne rouge indique le prix estimé. La carte en dessous montre la localisation approximative du logement.

![Réglages des avis et des équipements, bouton Estimer le prix, histogramme des prix du quartier et carte de Paris](docs/screenshots/streamlit-neighbourhood.png)

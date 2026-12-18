import json
from pathlib import Path

CENTRES_VILLES = {
    "paris": (48.8566, 2.3522),
    "lyon": (45.7640, 4.8357),
    "bordeaux": (44.8378, -0.5792),
    "pays-basque": (43.4832, -1.5586),
}

AMENITIES = {
    "has_dryer": "Sèche-linge",
    "has_ac": "Climatisation",
    "has_dishwasher": "Lave-vaisselle",
    "has_pool": "Piscine",
    "has_bathtub": "Baignoire",
    "has_workspace": "Espace de travail",
    "has_balcony": "Balcon ou terrasse",
}

BINARY_FEATURES = [
    "host_is_superhost",
    "sdb_partagee",
    "sans_avis",
    *AMENITIES.keys(),
]

FEATURES = [
    "ville",
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
    "number_of_reviews",
    "review_scores_rating",
    "host_is_superhost",
    "sdb_partagee",
    "sans_avis",
    "mois_snapshot",
    *AMENITIES.keys(),
]

DTYPES = {
    "ville": "string",
    "neighbourhood_cleansed": "string",
    "property_type": "string",
    "room_type": "string",
    "latitude": "float64",
    "longitude": "float64",
    "accommodates": "int64",
    "bathrooms": "float64",
    "bedrooms": "float64",
    "beds": "float64",
    "minimum_nights": "float64",
    "number_of_reviews": "int64",
    "review_scores_rating": "float64",
    "host_is_superhost": "float64",
    "sdb_partagee": "int64",
    "sans_avis": "int64",
    "mois_snapshot": "string",
    **{k: "int64" for k in AMENITIES},
}

DEFAULT_NUMERIC_RANGES = {
    "latitude": {"min": 43.2, "max": 49.0, "median": 48.8566},
    "longitude": {"min": -2.0, "max": 5.2, "median": 2.3522},
    "accommodates": {"min": 1, "max": 16, "median": 4},
    "bathrooms": {"min": 0.0, "max": 10.0, "median": 1.0},
    "bedrooms": {"min": 0.0, "max": 10.0, "median": 1.0},
    "beds": {"min": 0.0, "max": 16.0, "median": 2.0},
    "minimum_nights": {"min": 1.0, "max": 365.0, "median": 2.0},
    "number_of_reviews": {"min": 0, "max": 1000, "median": 15},
    "review_scores_rating": {"min": 1.0, "max": 5.0, "median": 4.8},
}

DEFAULT_CATEGORIES = {
    "ville": ["bordeaux", "lyon", "paris", "pays-basque"],
    "room_type": ["Entire home/apt", "Private room", "Shared room", "Hotel room"],
    "property_type": [
        "Entire rental unit",
        "Entire home",
        "Entire condo",
        "Entire loft",
        "Private room in rental unit",
        "Private room in home",
    ],
    "mois_snapshot": ["3", "6", "9"],
}

DEFAULT_NEIGHBOURHOODS_BY_CITY = {
    "paris": ["Luxembourg", "Louvre", "Opéra", "Popincourt", "Buttes-Montmartre"],
    "lyon": ["1er arrondissement", "2e arrondissement", "3e arrondissement", "5e arrondissement"],
    "bordeaux": ["Centre", "Chartrons", "Saint-Michel", "Victoire"],
    "pays-basque": ["Biarritz", "Bayonne", "Saint-Jean-de-Luz", "Anglet"],
}

SCHEMA = {
    "features": FEATURES,
    "dtypes": DTYPES,
    "binary_features": BINARY_FEATURES,
    "amenities": AMENITIES,
    "numeric_ranges": DEFAULT_NUMERIC_RANGES,
    "categories": DEFAULT_CATEGORIES,
    "neighbourhoods_by_city": DEFAULT_NEIGHBOURHOODS_BY_CITY,
}

LABELS_CHAMPS = {
    "ville": "Ville ou zone",
    "neighbourhood_cleansed": "Quartier ou commune",
    "property_type": "Type de bien",
    "room_type": "Type de logement",
    "accommodates": "Nombre de voyageurs",
    "bathrooms": "Salles de bain",
    "bedrooms": "Chambres",
    "beds": "Lits",
    "minimum_nights": "Durée minimale (nuits)",
    "number_of_reviews": "Nombre d'avis",
    "review_scores_rating": "Note moyenne (sur 5)",
    "host_is_superhost": "Hôte Superhost",
    "sdb_partagee": "Salle de bain partagée",
    "sans_avis": "Logement sans avis",
    "mois_snapshot": "Période de référence (mois)",
}

TRADUCTION_ROOM_TYPE = {
    "Entire home/apt": "Logement entier",
    "Private room": "Chambre privée",
    "Shared room": "Chambre partagée",
    "Hotel room": "Chambre d'hôtel",
}

TRADUCTION_MOIS_SNAPSHOT = {
    "3": "Mars",
    "6": "Juin",
    "9": "Septembre",
}

TRADUCTION_VILLE = {
    "paris": "Paris",
    "lyon": "Lyon",
    "bordeaux": "Bordeaux",
    "pays-basque": "Pays basque",
}

TRADUCTION_MODELES = {
    "ensemble": "Modèle combiné (recommandé)",
    "catboost": "CatBoost",
    "histgradientboosting": "Gradient Boosting histogramme",
    "random_forest": "Forêt aléatoire",
}

TRADUCTION_COMMODITES = dict(AMENITIES)


def traduire_property_type(valeur: str) -> str:
    """Traduction lisible pour l'affichage tout en gardant la valeur brute pour le modèle."""
    remplacements = {
        "Entire rental unit": "Appartement en location",
        "Entire home": "Maison entière",
        "Entire condo": "Appartement en copropriété",
        "Entire loft": "Loft",
        "Entire townhouse": "Maison de ville",
        "Entire villa": "Villa",
        "Entire serviced apartment": "Appartement hôtelier",
        "Entire guesthouse": "Maison d'hôtes entière",
        "Entire guest suite": "Suite indépendante",
        "Entire cottage": "Gîte / Chaumière",
        "Entire chalet": "Chalet",
        "Entire cabin": "Cabane",
        "Entire bungalow": "Bungalow",
        "Entire vacation home": "Maison de vacances",
        "Entire bed and breakfast": "Chambre d'hôtes entière",
        "Private room in rental unit": "Chambre privée en appartement",
        "Private room in home": "Chambre privée en maison",
        "Private room in condo": "Chambre privée en copropriété",
        "Private room in townhouse": "Chambre privée en maison de ville",
        "Private room in bed and breakfast": "Chambre privée en maison d'hôtes",
        "Private room in guesthouse": "Chambre privée en dépendance",
        "Room in hotel": "Chambre d'hôtel",
        "Room in boutique hotel": "Chambre en hôtel-boutique",
        "Room in aparthotel": "Chambre en appart'hôtel",
        "Shared room in hostel": "Lit en auberge de jeunesse",
    }
    if valeur in remplacements:
        return remplacements[valeur]
    texte = valeur.replace("Entire ", "Logement entier — ")
    texte = texte.replace("Private room in ", "Chambre privée — ")
    texte = texte.replace("Shared room in ", "Chambre partagée — ")
    texte = texte.replace("Room in ", "Chambre — ")
    return texte


def charger_schema(base_dir: Path) -> dict:
    """Charge le schéma actif en s'appuyant sur models_final/features.json si présent."""
    schema = {
        "features": list(FEATURES),
        "dtypes": dict(DTYPES),
        "binary_features": list(BINARY_FEATURES),
        "amenities": dict(AMENITIES),
        "numeric_ranges": {k: dict(v) for k, v in DEFAULT_NUMERIC_RANGES.items()},
        "categories": {k: list(v) for k, v in DEFAULT_CATEGORIES.items()},
        "neighbourhoods_by_city": {
            k: list(v) for k, v in DEFAULT_NEIGHBOURHOODS_BY_CITY.items()
        },
    }

    features_path = base_dir / "models_final" / "features.json"
    if not features_path.exists():
        return schema

    data = json.loads(features_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if isinstance(data.get("features"), list) and data["features"]:
            schema["features"] = list(data["features"])
        if isinstance(data.get("dtypes"), dict):
            schema["dtypes"].update(data["dtypes"])
        if isinstance(data.get("numeric_ranges"), dict):
            for k, v in data["numeric_ranges"].items():
                if isinstance(v, dict):
                    schema["numeric_ranges"].setdefault(k, {}).update(v)
        if isinstance(data.get("categories"), dict):
            for k, v in data["categories"].items():
                if isinstance(v, list) and v:
                    schema["categories"][k] = list(v)
        if isinstance(data.get("neighbourhoods_by_city"), dict):
            for k, v in data["neighbourhoods_by_city"].items():
                if isinstance(v, list) and v:
                    schema["neighbourhoods_by_city"][k] = list(v)

    data_path = base_dir / "data" / "airbnb_clean.csv.gz"
    if data_path.exists():
        try:
            import pandas as pd

            df_cols = pd.read_csv(
                data_path,
                compression="gzip",
                usecols=lambda c: c in {"ville", "neighbourhood_cleansed", "property_type", "room_type"},
                low_memory=False,
            )
            if "ville" in df_cols.columns:
                villes = sorted(df_cols["ville"].dropna().astype(str).unique().tolist())
                if villes:
                    schema["categories"]["ville"] = villes
                if "neighbourhood_cleansed" in df_cols.columns:
                    mapping = {}
                    for v in villes:
                        qs = sorted(
                            df_cols.loc[df_cols["ville"] == v, "neighbourhood_cleansed"]
                            .dropna()
                            .astype(str)
                            .unique()
                            .tolist()
                        )
                        if qs:
                            mapping[v] = qs
                    if mapping:
                        schema["neighbourhoods_by_city"] = mapping
            for col in ("property_type", "room_type"):
                if col in df_cols.columns:
                    vals = sorted(df_cols[col].dropna().astype(str).unique().tolist())
                    if vals:
                        schema["categories"][col] = vals
        except Exception:
            pass

    return schema
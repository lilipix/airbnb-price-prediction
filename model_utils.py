import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st

from schema import CENTRES_VILLES, DTYPES, SCHEMA, charger_schema

BASE_DIR = Path(__file__).resolve().parent
MODELS_FINAL_DIR = BASE_DIR / "models_final"

if str(MODELS_FINAL_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_FINAL_DIR))

try:
    from predict import META as PREDICT_META  # type: ignore  # noqa: E402
    from predict import predict_prices  # type: ignore  # noqa: E402
except ImportError:
    PREDICT_META = None
    predict_prices = None  # type: ignore

FALLBACK_MODELES = [
    "ensemble",
    "catboost",
    "histgradientboosting",
    "random_forest",
]

METRIQUES_MODELES = {
    "ensemble": "Erreur absolue moyenne sur le jeu de test : 83,07 €",
    "catboost": "Modèle CatBoost",
    "histgradientboosting": "Modèle Gradient Boosting histogramme",
    "random_forest": "Modèle Forêt aléatoire",
}


def charger_css(path: Path | None = None) -> None:
    css_path = path or (BASE_DIR / "styles.css")
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_data
def charger_schema_actif() -> dict:
    return charger_schema(BASE_DIR)


@st.cache_data
def charger_meta_modeles() -> dict:
    if isinstance(PREDICT_META, dict) and "choices" in PREDICT_META:
        return PREDICT_META
    meta_path = MODELS_FINAL_DIR / "model_metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "default_model": "ensemble",
        "choices": {nom: {} for nom in FALLBACK_MODELES},
    }


def obtenir_liste_modeles(meta: dict) -> list[str]:
    choices = list(meta.get("choices", {}).keys()) or list(FALLBACK_MODELES)
    default_model = meta.get("default_model")
    if default_model in choices:
        choices.remove(default_model)
        choices.insert(0, default_model)
    return choices


@st.cache_data
def charger_donnees(path: Path | None = None) -> pd.DataFrame | None:
    data_path = path or (BASE_DIR / "data" / "airbnb_clean.csv.gz")
    if data_path.exists():
        return pd.read_csv(data_path, compression="gzip", low_memory=False)
    return None


def coordonnees_auto(
    df: pd.DataFrame | None,
    ville: str,
    quartier: str,
    ranges: dict,
) -> tuple[float, float]:
    """Déduit automatiquement latitude et longitude à partir du quartier ou de la ville."""
    lat_def, lon_def = CENTRES_VILLES.get(
        ville,
        (ranges["latitude"]["median"], ranges["longitude"]["median"]),
    )

    if df is not None and {"ville", "neighbourhood_cleansed", "latitude", "longitude"}.issubset(df.columns):
        sub_q = df[(df["ville"] == ville) & (df["neighbourhood_cleansed"] == quartier)]
        if not sub_q.empty and sub_q["latitude"].notna().any() and sub_q["longitude"].notna().any():
            lat_def = float(sub_q["latitude"].median())
            lon_def = float(sub_q["longitude"].median())
        else:
            sub_v = df[df["ville"] == ville]
            if not sub_v.empty and sub_v["latitude"].notna().any() and sub_v["longitude"].notna().any():
                lat_def = float(sub_v["latitude"].median())
                lon_def = float(sub_v["longitude"].median())

    lat = float(np.clip(lat_def, ranges["latitude"]["min"], ranges["latitude"]["max"]))
    lon = float(np.clip(lon_def, ranges["longitude"]["min"], ranges["longitude"]["max"]))
    return lat, lon


def construire_entree(valeurs: dict, schema: dict | None = None) -> pd.DataFrame:
    schema_actif = schema or SCHEMA
    ordre_features = schema_actif["features"]
    dtypes_actifs = schema_actif.get("dtypes", DTYPES)
    binary_cols = set(schema_actif.get("binary_features", []))

    commodites_choisies = set(valeurs.get("commodites", []))
    amenities_map = schema_actif.get("amenities", {})

    row = {
        "ville": str(valeurs["ville"]),
        "neighbourhood_cleansed": str(valeurs["neighbourhood_cleansed"]),
        "property_type": str(valeurs["property_type"]),
        "room_type": str(valeurs["room_type"]),
        "latitude": float(valeurs["latitude"]),
        "longitude": float(valeurs["longitude"]),
        "accommodates": int(valeurs["accommodates"]),
        "bathrooms": float(valeurs["bathrooms"]),
        "bedrooms": float(valeurs["bedrooms"]),
        "beds": float(valeurs["beds"]),
        "minimum_nights": float(valeurs["minimum_nights"]),
        "number_of_reviews": int(valeurs["number_of_reviews"]),
        "review_scores_rating": (
            np.nan
            if valeurs.get("review_scores_rating") is None
            else float(valeurs["review_scores_rating"])
        ),
        "host_is_superhost": float(int(bool(valeurs["host_is_superhost"]))),
        "sdb_partagee": int(bool(valeurs["sdb_partagee"])),
        "sans_avis": int(bool(valeurs["sans_avis"])),
        "mois_snapshot": str(valeurs.get("mois_snapshot", "6")),
    }

    for col_amenity in amenities_map:
        row[col_amenity] = int(col_amenity in commodites_choisies)

    ligne_ordonnee = {col: row.get(col, np.nan) for col in ordre_features}
    df_row = pd.DataFrame([ligne_ordonnee])[ordre_features]

    for col, dtype_str in dtypes_actifs.items():
        if col not in df_row.columns:
            continue
        if col in binary_cols:
            df_row[col] = pd.to_numeric(df_row[col], errors="coerce")
            df_row[col] = df_row[col].astype("float64") if df_row[col].isna().any() else df_row[col].astype("int64")
        elif dtype_str == "string":
            df_row[col] = df_row[col].astype("string")
        elif dtype_str == "int64":
            vals = pd.to_numeric(df_row[col], errors="coerce")
            df_row[col] = vals.astype("float64") if vals.isna().any() else vals.astype("int64")
        elif dtype_str == "float64":
            df_row[col] = pd.to_numeric(df_row[col], errors="coerce").astype("float64")
        else:
            df_row[col] = df_row[col].astype("object")

    return df_row


def predire_prix(df_entree: pd.DataFrame, nom_modele: str) -> float:
    if predict_prices is None:
        raise ImportError(
            "Impossible d'importer `predict_prices` depuis `models_final/predict.py`."
        )

    resultat = predict_prices(df_entree, choice=nom_modele)

    if isinstance(resultat, pd.DataFrame):
        valeur = resultat.iloc[0, 0]
    elif isinstance(resultat, pd.Series):
        valeur = resultat.iloc[0]
    elif isinstance(resultat, (list, tuple, np.ndarray)):
        valeur = resultat[0]
    else:
        valeur = resultat

    return max(0.0, float(valeur))
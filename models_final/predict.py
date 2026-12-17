import json
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
SCHEMA = json.loads((FOLDER / "features.json").read_text(encoding="utf-8"))
META = json.loads((FOLDER / "model_metadata.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=3)
def load_model(filename):
    return joblib.load(FOLDER / filename)


def prepare_inputs(frame):
    # Replacer les colonnes du formulaire dans l’ordre appris par les modèles.
    inputs = frame.loc[:, SCHEMA["features"]].copy()
    if not inputs.columns.is_unique:
        raise ValueError("Chaque colonne doit apparaître une seule fois.")
    for col in SCHEMA["binary_features"]:
        if not inputs[col].dropna().isin([0, 1]).all():
            raise ValueError(f"{col} doit valoir 0 ou 1.")
    for col, dtype in SCHEMA["dtypes"].items():
        if dtype == "int64":
            values = pd.to_numeric(inputs[col], errors="raise")
            if not values.dropna().mod(1).eq(0).all():
                raise ValueError(f"{col} doit être un entier.")
            # Garder les données inconnues pour le prétraitement des pipelines.
            if values.isna().any():
                dtype = "float64"
        inputs[col] = inputs[col].astype(dtype)
    return inputs


def predict_prices(frame, choice=META["default_model"]):
    'Renvoie un prix par ligne, en euros par nuit.'
    inputs = prepare_inputs(frame)
    prices = np.zeros(len(inputs))
    for filename, weight in META["choices"][choice]["files"].items():
        prices += weight * load_model(filename).predict(inputs)
    return prices


if __name__ == "__main__":
    example = json.loads((FOLDER / "example.json").read_text(encoding="utf-8"))
    row = pd.DataFrame([example])
    inputs = prepare_inputs(row[row.columns[::-1]])
    assert list(inputs.columns) == SCHEMA["features"]
    assert inputs.dtypes.astype(str).to_dict() == SCHEMA["dtypes"]
    prices = {key: float(predict_prices(inputs, key)[0]) for key in META["choices"]}
    assert np.isfinite(list(prices.values())).all()
    np.testing.assert_allclose(prices["ensemble"], (prices["catboost"] + prices["histgradientboosting"]) / 2)
    print(json.dumps(prices, allow_nan=False))

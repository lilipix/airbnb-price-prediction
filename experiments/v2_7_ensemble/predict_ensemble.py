import json
from pathlib import Path

import joblib
import numpy as np


def predict_ensemble(frame, folder):
    """Renvoie le prix par nuit en euros pour chaque ligne du DataFrame."""
    folder = Path(folder)
    meta = json.loads((folder / "model_metadata.json").read_text(encoding="utf-8"))
    inputs = frame.loc[:, meta["features"]]
    prices = np.zeros(len(inputs))
    for name, weight in meta["weights"].items():
        if weight > 0:
            model = joblib.load(folder / meta["models"][name])
            # Les modèles renvoient déjà des euros.
            prices += weight * model.predict(inputs)
    return prices

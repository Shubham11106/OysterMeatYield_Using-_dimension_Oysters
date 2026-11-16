from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.exception import OysterPipelineError
from src.utils import ARTIFACT_DIR, FEATURE_COLUMNS, load_object


@dataclass(frozen=True)
class OysterMeasurements:
    weight_g: object
    length_cm: object
    width_cm: object
    height_cm: object

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "Weight(g)": self.weight_g,
            "Length(cm)": self.length_cm,
            "Width(cm)": self.width_cm,
            "Height(cm)": self.height_cm,
        }])


class PredictionPipeline:
    def __init__(self) -> None:
        self.preprocessor = load_object(ARTIFACT_DIR / "preprocessor.joblib")
        self.model = load_object(ARTIFACT_DIR / "model.joblib")

    def predict(self, data: pd.DataFrame | OysterMeasurements) -> np.ndarray:
        if isinstance(data, OysterMeasurements):
            data = data.to_frame()
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise OysterPipelineError("Provide at least one oyster measurement row.")
        missing = set(FEATURE_COLUMNS) - set(data.columns)
        if missing:
            raise OysterPipelineError(f"Missing input measurements: {sorted(missing)}")
        transformed = self.preprocessor.transform(data.loc[:, list(FEATURE_COLUMNS)])
        return self.model.predict(transformed)

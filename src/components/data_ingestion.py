from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import OysterPipelineError
from src.logger import get_logger
from src.utils import ARTIFACT_DIR, FEATURE_COLUMNS, TARGET_COLUMN, PROJECT_ROOT


LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class IngestedData:
    train: pd.DataFrame
    test: pd.DataFrame


class DataIngestion:
    def __init__(self, source_path: Path | None = None) -> None:
        self.source_path = source_path or PROJECT_ROOT / "notebooks" / "data" / "oyster.csv"

    def run(self) -> IngestedData:
        if not self.source_path.exists():
            raise OysterPipelineError(f"Dataset not found: {self.source_path}")

        data = pd.read_csv(self.source_path)
        data.columns = data.columns.str.strip()
        missing = set((*FEATURE_COLUMNS, TARGET_COLUMN)) - set(data.columns)
        if missing:
            raise OysterPipelineError(f"Dataset is missing columns: {sorted(missing)}")

        data = data.loc[:, [*FEATURE_COLUMNS, TARGET_COLUMN]].copy()
        data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
        # The supplied CSV ends with an empty row; rows without a target cannot train a model.
        data = data.dropna(subset=[TARGET_COLUMN])
        if len(data) < 10:
            raise OysterPipelineError("At least 10 labeled rows are needed for this pipeline.")

        train, test = train_test_split(data, test_size=0.20, random_state=42)
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        train.to_csv(ARTIFACT_DIR / "train.csv", index=False)
        test.to_csv(ARTIFACT_DIR / "test.csv", index=False)
        LOGGER.info("Loaded %s labeled oysters; train=%s test=%s", len(data), len(train), len(test))
        return IngestedData(train=train, test=test)

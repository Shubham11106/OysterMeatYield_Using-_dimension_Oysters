from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
FEATURE_COLUMNS = ("Weight(g)", "Length(cm)", "Width(cm)", "Height(cm)")
TARGET_COLUMN = "Meat_Weight(g)"


def save_object(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_object(path: Path) -> object:
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}. Run the training pipeline first.")
    return joblib.load(path)

import argparse
from pathlib import Path

from src.components.data_ingestion import DataIngestion
from src.components.model_trainer import ModelTrainer


def train(source_path: Path | None = None):
    data = DataIngestion(source_path).run()
    return ModelTrainer().run(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the oyster meat weight model")
    parser.add_argument("--data", type=Path, help="CSV path (default: notebooks/data/oyster.csv)")
    args = parser.parse_args()
    result = train(args.data)
    print("Model comparison (lower CV MAE is better):")
    for row in result.comparison:
        print(f"  {row['model']}: {row['cv_mae_grams']:.3f} ± {row['cv_mae_fold_sd']:.3f} g")
    print(f"Selected: {result.model_name}")
    print(f"Test MAE: {result.test_mae_grams:.3f} g | Test R²: {result.test_r2:.3f}")


if __name__ == "__main__":
    main()

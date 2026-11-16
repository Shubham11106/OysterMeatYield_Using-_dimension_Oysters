import json
from dataclasses import dataclass

import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from src.components.data_ingestion import IngestedData
from src.components.data_transformation import make_preprocessor
from src.logger import get_logger
from src.utils import ARTIFACT_DIR, FEATURE_COLUMNS, TARGET_COLUMN, save_object


LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    model_name: str
    cv_mae_grams: float
    test_mae_grams: float
    test_r2: float
    comparison: list[dict]


def candidate_models() -> dict[str, tuple[Pipeline, dict]]:
    specs = {
        "Baseline (median)": (DummyRegressor(strategy="median"), False, {}),
        "Linear Regression": (LinearRegression(), False, {}),
        "Ridge": (Ridge(), True, {"model__alpha": [0.01, 0.1, 1, 10, 100]}),
        "SVR": (
            SVR(),
            True,
            {
                "model__C": [0.1, 1, 10, 100],
                "model__epsilon": [0.1, 0.5, 1.0],
                "model__gamma": ["scale", 0.1, 1.0],
            },
        ),
        "Random Forest": (
            RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42),
            False,
            {
                "model__max_depth": [2, 4, 6, None],
                "model__min_samples_leaf": [2, 4, 6],
            },
        ),
    }
    return {
        name: (
            Pipeline([("preprocessor", make_preprocessor(scale)), ("model", estimator)]),
            params,
        )
        for name, (estimator, scale, params) in specs.items()
    }


class ModelTrainer:
    def run(self, ingested: IngestedData) -> TrainingResult:
        X_train = ingested.train.loc[:, list(FEATURE_COLUMNS)]
        y_train = ingested.train[TARGET_COLUMN]
        X_test = ingested.test.loc[:, list(FEATURE_COLUMNS)]
        y_test = ingested.test[TARGET_COLUMN]

        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        comparison = []
        winner = None
        winner_search = None

        for name, (pipeline, grid) in candidate_models().items():
            search = GridSearchCV(
                pipeline,
                param_grid=grid,
                scoring="neg_mean_absolute_error",
                cv=cv,
                refit=True,
                n_jobs=1,
                error_score="raise",
            )
            search.fit(X_train, y_train)
            row = {
                "model": name,
                "cv_mae_grams": float(-search.best_score_),
                "cv_mae_fold_sd": float(
                    search.cv_results_["std_test_score"][search.best_index_]
                ),
                "best_params": search.best_params_,
            }
            comparison.append(row)
            LOGGER.info("%s CV MAE: %.3f g", name, row["cv_mae_grams"])
            if winner is None or row["cv_mae_grams"] < winner["cv_mae_grams"]:
                winner, winner_search = row, search

        comparison.sort(key=lambda row: row["cv_mae_grams"])
        fitted = winner_search.best_estimator_
        predictions = fitted.predict(X_test)
        metrics = {
            "selected_model": winner["model"],
            "cv_mae_grams": winner["cv_mae_grams"],
            "test_mae_grams": float(mean_absolute_error(y_test, predictions)),
            "test_r2": float(r2_score(y_test, predictions)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "feature_columns": list(FEATURE_COLUMNS),
            "target_column": TARGET_COLUMN,
            "sklearn_version": sklearn.__version__,
            "comparison": comparison,
        }

        # These are fitted parts of the same winning pipeline; inference applies them in order.
        save_object(ARTIFACT_DIR / "preprocessor.joblib", fitted.named_steps["preprocessor"])
        save_object(ARTIFACT_DIR / "model.joblib", fitted.named_steps["model"])
        (ARTIFACT_DIR / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
        )
        LOGGER.info("Selected %s; test MAE %.3f g", winner["model"], metrics["test_mae_grams"])
        return TrainingResult(
            model_name=winner["model"],
            cv_mae_grams=winner["cv_mae_grams"],
            test_mae_grams=metrics["test_mae_grams"],
            test_r2=metrics["test_r2"],
            comparison=comparison,
        )

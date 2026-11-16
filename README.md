# Oyster meat weight prediction

This project predicts `Meat_Weight(g)` from total oyster weight, length, width,
and height. Training uses the 51 labeled rows in `notebooks/data/oyster.csv` and
compares a median baseline, linear regression, Ridge, SVR, and random forest.
The raw dataset and original exploratory notebook are kept locally because
they contain source links; they are excluded from this repository. The trained
model and fitted preprocessor are included for prediction.
`requirements.lock` is the earlier notebook environment snapshot with Flask
added as a compatible range; use `requirements.txt` for a fresh installation.

## Project layout

```text
setup.py
requirements.txt
app.py
notebooks/
  EDA.ipynb
  ModelTraining.ipynb
  data/oyster.csv           # local dataset, excluded from Git
artifacts/                 # fitted prediction files and metrics are tracked
logs/                      # generated at runtime
templates/
  index.html
  form.html
  result.html
src/
  logger.py
  exception.py
  utils.py
  components/
    data_ingestion.py
    data_transformation.py
    model_trainer.py
  pipelines/
    train_pipeline.py
    predict_pipeline.py
```

## Install and train

Use a working Python 3.12 environment. From the project root in PowerShell:

```powershell
python -m pip install -r requirements.txt
python -m src.pipelines.train_pipeline
```

Retraining requires the local `notebooks/data/oyster.csv`. To use the included
fitted model for prediction, install the requirements and start the app; you
do not need to retrain it.

The existing `.venv` in this workspace points to an unavailable Python
installation. Select a working Python 3.12 interpreter or create a new virtual
environment before running these commands.

Training writes `artifacts/train.csv`, `test.csv`, `preprocessor.joblib`,
`model.joblib`, and `metrics.json`. Each candidate's preprocessing is fitted
inside cross-validation. The winning preprocessor and estimator are saved as
separate fitted files. `metrics.json` records the comparison and final holdout
score. The 20% test set is used only after model selection.

The length parser uses the measurement in parentheses when present, so
`6.728 (6.873)` becomes `6.873`. Other lengths use their first number. The
preprocessor also learns median imputation from the training data and, for
models such as SVR, the training-data scaling values. New inputs are transformed
with those saved values; they are never fitted again.

## Predict through the web form

```powershell
python app.py
```

Open `http://127.0.0.1:5000/`. Enter the four measurements to receive a meat
weight estimate in grams.

For Python use:

```python
from src.pipelines.predict_pipeline import OysterMeasurements, PredictionPipeline

oyster = OysterMeasurements(
    weight_g=170.47,
    length_cm="6.728 (6.873)",
    width_cm=7.13,
    height_cm=5.529,
)
prediction_g = PredictionPipeline().predict(oyster)[0]
print(prediction_g)
```

Load only artifacts you trust and keep the scikit-learn and joblib versions
consistent between training and prediction. The dataset is small, so holdout
metrics from 11 oysters are an initial estimate rather than a production
accuracy guarantee.

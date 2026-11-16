import math
import os

from flask import Flask, render_template, request

from src.components.data_transformation import parse_length
from src.logger import get_logger
from src.pipelines.predict_pipeline import OysterMeasurements, PredictionPipeline


LOGGER = get_logger(__name__)


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/form")
    def form():
        return render_template("form.html")

    @app.post("/predict")
    def predict():
        values = {
            "weight_g": request.form.get("weight_g", "").strip(),
            "length_cm": request.form.get("length_cm", "").strip(),
            "width_cm": request.form.get("width_cm", "").strip(),
            "height_cm": request.form.get("height_cm", "").strip(),
        }
        try:
            if not all(values.values()):
                raise ValueError("Enter all four measurements.")
            for key in ("weight_g", "width_cm", "height_cm"):
                number = float(values[key])
                if not math.isfinite(number) or number <= 0:
                    raise ValueError("Measurements must be greater than zero.")
            length = parse_length(values["length_cm"])
            if not math.isfinite(length) or length <= 0:
                raise ValueError("Length must be greater than zero.")

            oyster = OysterMeasurements(**values)
            prediction = float(PredictionPipeline().predict(oyster)[0])
            return render_template("result.html", prediction=prediction, values=values)
        except (ValueError, FileNotFoundError) as exc:
            LOGGER.warning("Prediction request rejected: %s", exc)
            return render_template("form.html", error=str(exc), values=values), 400
        except Exception:
            LOGGER.exception("Prediction failed")
            return render_template(
                "form.html", error="Prediction failed. Check the input and model artifacts.", values=values
            ), 500

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)

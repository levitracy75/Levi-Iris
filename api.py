import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify, make_response, url_for

app = Flask(__name__)

artifact = joblib.load("model.pkl")
if not isinstance(artifact, dict) or "model" not in artifact:
    raise ValueError(
        "The saved model.pkl is from an older version. Please rerun trainer.py to regenerate the artifact."
    )
model = artifact["model"]
pca_model = artifact["pca"]
training_points = artifact["pca_points"]
training_labels = artifact["labels"]
class_names = artifact["class_names"]

scatter_points = [
    {"x": float(point[0]), "y": float(point[1]), "label": label}
    for point, label in zip(training_points, training_labels)
]

@app.route("/")
@app.route("/index")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def make_predictions():
    if request.method == "POST":
        # Collect POSTed form values and ensure they are numbers
        refresh_target = request.form.get("return_to")
        if not refresh_target:
            refresh_target = request.headers.get("Referer")
        if not refresh_target:
            origin = request.headers.get("Origin")
            if origin:
                refresh_target = origin.rstrip("/") + "/"
            else:
                refresh_target = url_for("index", _external=True)

        try:
            sl = float(request.form.get("sepal-length", "0"))
            sw = float(request.form.get("sepal-width", "0"))
            pl = float(request.form.get("petal-length", "0"))
            pw = float(request.form.get("petal-width", "0"))
        except (TypeError, ValueError):
            return make_response(
                render_template(
                    "predictPage.html",
                    response="Invalid input. Please enter numeric values.",
                    probabilities=None,
                    rationale=None,
                    scatter_points=scatter_points,
                    new_point=None,
                    class_names=class_names,
                    refresh_target=refresh_target,
                    auto_refresh=True,
                ),
                400,
            )

        X = np.array([sl, sw, pl, pw]).reshape(1, -1)
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]
        class_order = model.classes_

        probability_rows = sorted(
            [
                {"class": label, "probability": float(prob)}
                for label, prob in zip(class_order, probabilities)
            ],
            key=lambda item: item["probability"],
            reverse=True,
        )

        top_choice = probability_rows[0]
        second_choice = probability_rows[1] if len(probability_rows) > 1 else None
        if second_choice:
            rationale = (
                f"The model is {top_choice['probability']:.1%} confident the sample is "
                f"{top_choice['class']}, compared with {second_choice['class']} at "
                f"{second_choice['probability']:.1%}."
            )
        else:
            rationale = (
                f"The model is {top_choice['probability']:.1%} confident the sample is "
                f"{top_choice['class']}."
            )

        scaled_sample = model.named_steps["scaler"].transform(X)
        projected_sample = pca_model.transform(scaled_sample)[0]
        new_point = {"x": float(projected_sample[0]), "y": float(projected_sample[1])}

        return make_response(
            render_template(
                "predictPage.html",
                response=prediction,
                probabilities=probability_rows,
                rationale=rationale,
                scatter_points=scatter_points,
                new_point=new_point,
                class_names=class_names,
                refresh_target=refresh_target,
                auto_refresh=True,
            )
        )

    return render_template(
        "predictPage.html",
        response=None,
        probabilities=None,
        rationale=None,
        scatter_points=scatter_points,
        new_point=None,
        class_names=class_names,
        refresh_target=None,
        auto_refresh=False,
    )

@app.route("/api")
def hello():
    response = {"MESSAGE": "Welcome to the new API route"}
    return jsonify(response)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)

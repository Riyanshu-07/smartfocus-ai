from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model/model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = [
        float(request.form["study_hours"]),
        float(request.form["break_time"]),
        float(request.form["noise_level"]),
        float(request.form["lighting_quality"]),
        float(request.form["distractions"])
    ]

    scaled = scaler.transform([data])
    result = model.predict(scaled)

    return render_template("index.html", prediction=round(result[0], 2))

if __name__ == "__main__":
    app.run(debug=True)
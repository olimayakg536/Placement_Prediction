from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("placement_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    cgpa = float(request.form["cgpa"])
    aptitude = float(request.form["aptitude"])

    prediction = model.predict([[cgpa, aptitude]])

    result = "Likely Placed" if prediction[0] == 1 else "Not Likely"

    return render_template(
        "index.html",
        prediction_text=result
    )

if __name__ == "__main__":
    app.run(debug=True)
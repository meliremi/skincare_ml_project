import joblib
import os
import numpy as np
from flask import Flask, request, render_template

app = Flask(__name__)

# Chemins corrects
MODEL_FILE = os.path.join("model", "models", "best_model.pkl")        # le modèle
BRAND_ENCODER_FILE = os.path.join("model", "saved_model", "le_brand.pkl")
USAGE_ENCODER_FILE = os.path.join("model", "saved_model", "le_usage.pkl")
CATEGORY_ENCODER_FILE = os.path.join("model", "saved_model", "le_category.pkl")
SCALER_FILE = os.path.join("model", "saved_model", "scaler.pkl")

# Charger modèle + encoders + scaler
model = joblib.load(MODEL_FILE)
le_brand = joblib.load(BRAND_ENCODER_FILE)
le_usage = joblib.load(USAGE_ENCODER_FILE)
le_category = joblib.load(CATEGORY_ENCODER_FILE)
scaler = joblib.load(SCALER_FILE)

def predict_category(brand, usage_type):
    try:
        brand_enc = le_brand.transform([brand])[0]
    except ValueError:
        return f" Marque inconnue. Valeurs possibles : {list(le_brand.classes_)}"
    
    try:
        usage_enc = le_usage.transform([usage_type])[0]
    except ValueError:
        return f" Type d'usage inconnu. Types connus : {list(le_usage.classes_)}"

    X_input = np.array([[brand_enc, usage_enc]])
    X_input_scaled = scaler.transform(X_input)
    pred_encoded = model.predict(X_input_scaled)[0]
    category_pred = le_category.inverse_transform([pred_encoded])[0]
    return f" Catégorie prédite : {category_pred}"

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        brand = request.form.get("brand")
        usage = request.form.get("usage")
        result = predict_category(brand, usage)
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)

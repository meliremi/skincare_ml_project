import joblib
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


# 1️ Chemins

SAVE_DIR = "saved_model"

MODEL_FILE = os.path.join(SAVE_DIR, "best_model.pkl")
BRAND_ENCODER_FILE = os.path.join(SAVE_DIR, "le_brand.pkl")
USAGE_ENCODER_FILE = os.path.join(SAVE_DIR, "le_usage.pkl")
CATEGORY_ENCODER_FILE = os.path.join(SAVE_DIR, "le_category.pkl")
SCALER_FILE = os.path.join(SAVE_DIR, "scaler.pkl")


# 2️ Vérification fichiers

for f in [
    MODEL_FILE,
    BRAND_ENCODER_FILE,
    USAGE_ENCODER_FILE,
    CATEGORY_ENCODER_FILE,
    SCALER_FILE,
]:
    if not os.path.exists(f):
        raise FileNotFoundError(f" Fichier manquant : {f}")


# 3️ Chargement

model = joblib.load(MODEL_FILE)
le_brand = joblib.load(BRAND_ENCODER_FILE)
le_usage = joblib.load(USAGE_ENCODER_FILE)
le_category = joblib.load(CATEGORY_ENCODER_FILE)
scaler = joblib.load(SCALER_FILE)


# 4️ Prédiction

def predict_category(brand, usage_type):

    if brand not in le_brand.classes_:
        print(" Marque inconnue.")
        return None

    if usage_type not in le_usage.classes_:
        print(" Type d'usage inconnu.")
        print("Types valides :", list(le_usage.classes_))
        return None

    brand_enc = le_brand.transform([brand])[0]
    usage_enc = le_usage.transform([usage_type])[0]

    X = pd.DataFrame(
        [[brand_enc, usage_enc]],
        columns=["brand_encoded", "usage_encoded"]
    )

   
    if isinstance(model, (RandomForestClassifier, DecisionTreeClassifier)):
        X_final = X
    else:
        X_final = scaler.transform(X)

    pred = model.predict(X_final)[0]
    return le_category.inverse_transform([pred])[0]


# 5️ CLI

if __name__ == "__main__":
    print("\n===  Skincare Category Predictor ===\n")
    print("Types d'usage disponibles :", list(le_usage.classes_), "\n")

    brand = input("Entrez la marque du produit : ").strip()
    usage_type = input("Entrez le type d'usage : ").strip()

    result = predict_category(brand, usage_type)

    if result:
        print(f"\n Catégorie prédite : {result}")

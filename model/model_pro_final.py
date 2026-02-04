import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import warnings
warnings.filterwarnings("ignore")

# Vérifie que le dossier models existe
models_dir = "models"
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

# 1️ Charger le dataset nettoyé
df = pd.read_csv("../data/skincare_cleaned.csv")
print("Shape initiale :", df.shape)

# 2️ Filtrer catégories avec >=5 produits
counts = df['category'].value_counts()
valid_categories = counts[counts >= 5].index
df = df[df['category'].isin(valid_categories)]
print("Shape après suppression des catégories rares :", df.shape)

# 3️ Encodage
le_brand = LabelEncoder()
le_usage = LabelEncoder()
le_category = LabelEncoder()

df['brand_encoded'] = le_brand.fit_transform(df['brand'])
df['usage_encoded'] = le_usage.fit_transform(df['usage_type'])
df['category_encoded'] = le_category.fit_transform(df['category'])

# 4️ Features et target
X = df[['brand_encoded', 'usage_encoded']]
y = df['category_encoded']

# 5️ Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# 6️ Standardisation pour certains modèles
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7️ Modèles à tester
models = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), X_train_scaled, X_test_scaled),
    "K-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=5), X_train_scaled, X_test_scaled),
    "Decision Tree": (DecisionTreeClassifier(random_state=42), X_train, X_test),
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=42), X_train, X_test)
}

best_acc = 0
best_model = None
best_name = ""

for name, (model, X_tr, X_te) in models.items():
    print(f"\n=== {name} ===")
    
    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")
    
    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_name = name

    # Top 10 catégories les mieux prédites
    precision_per_class = []
    for cls in np.unique(y_test):
        mask = (y_test == cls)
        if mask.sum() > 0:
            prec = (y_pred[mask] == cls).sum() / mask.sum()
            precision_per_class.append((cls, prec))
    precision_per_class.sort(key=lambda x: x[1], reverse=True)
    top10 = precision_per_class[:10]
    top10_labels = [le_category.inverse_transform([cls])[0] for cls, _ in top10]
    top10_scores = [score for _, score in top10]
    
    print("Top 10 catégories les mieux prédites :")
    for lbl, score in zip(top10_labels, top10_scores):
        print(f"{lbl}: {score:.2f}")

# 8️ Sauvegarder le meilleur modèle
joblib.dump(best_model, f"{models_dir}/best_model.pkl")
print(f"\n Meilleur modèle sauvegardé : {best_name} avec accuracy {best_acc:.3f}")

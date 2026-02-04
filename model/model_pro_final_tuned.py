import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# 1️ Créer dossier plots si inexistant
plots_dir = "plots"
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

# 2️ Charger le dataset nettoyé
df = pd.read_csv("../data/skincare_cleaned.csv")
print("Shape initiale :", df.shape)

# 3️ Filtrer catégories avec >=5 produits
counts = df['category'].value_counts()
valid_categories = counts[counts >= 5].index
df = df[df['category'].isin(valid_categories)]
print("Shape après suppression des catégories rares :", df.shape)

# 4️ Encodage des colonnes catégorielles
le_brand = LabelEncoder()
le_usage = LabelEncoder()
le_category = LabelEncoder()

df['brand_encoded'] = le_brand.fit_transform(df['brand'])
df['usage_encoded'] = le_usage.fit_transform(df['usage_type'])
df['category_encoded'] = le_category.fit_transform(df['category'])

# 5️ Features et target
X = df[['brand_encoded', 'usage_encoded']]
y = df['category_encoded']

# 6️ Split train/test avec stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# 7️ Standardisation pour KNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 8️ Modèles à tester avec tuning
best_model = None
best_acc = 0

models = {
    "K-Nearest Neighbors": {
        "model": KNeighborsClassifier(),
        "params": {"n_neighbors": [3,5,7,9]},
        "X_train": X_train_scaled,
        "X_test": X_test_scaled
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {"n_estimators": [100,200], "max_depth": [None, 10, 20]},
        "X_train": X_train,
        "X_test": X_test
    }
}

for name, cfg in models.items():
    print(f"\n=== {name} ===")
    
    # GridSearch pour tuning simple
    grid = GridSearchCV(cfg["model"], cfg["params"], cv=3, n_jobs=-1)
    grid.fit(cfg["X_train"], y_train)
    
    model = grid.best_estimator_
    print("Meilleurs paramètres :", grid.best_params_)
    
    # Prédiction
    y_pred = model.predict(cfg["X_test"])
    
    # Accuracy et F1-score
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    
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
    
    plt.figure(figsize=(12,6))
    sns.barplot(x=top10_scores, y=top10_labels, palette="viridis")
    plt.title(f"Top 10 catégories les mieux prédites - {name}")
    plt.xlabel("Précision")
    plt.ylabel("Catégorie")
    plt.xlim(0,1)
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/top10_precision_{name.replace(' ','_')}.png")
    plt.show()
    
    # Matrice de confusion normalisée (top 10)
    top_classes = [cls for cls, _ in top10]
    mask_top = y_test.isin(top_classes)
    cm = confusion_matrix(y_test[mask_top], y_pred[mask_top], labels=top_classes, normalize='true')
    
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=[le_category.inverse_transform([cls])[0] for cls in top_classes],
                yticklabels=[le_category.inverse_transform([cls])[0] for cls in top_classes])
    plt.title(f"{name} - Confusion Matrix (Top 10)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/confusion_top10_{name.replace(' ','_')}.png")
    plt.show()
    
    #  Mettre à jour meilleur modèle
    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_name = name

# 9️ Sauvegarder le meilleur modèle + encoders + scaler
os.makedirs("saved_model", exist_ok=True)
joblib.dump(best_model, "saved_model/best_model.pkl")
joblib.dump(le_brand, "saved_model/le_brand.pkl")
joblib.dump(le_usage, "saved_model/le_usage.pkl")
joblib.dump(le_category, "saved_model/le_category.pkl")
joblib.dump(scaler, "saved_model/scaler.pkl")

print(f"\n Meilleur modèle sauvegardé : {best_name} avec accuracy {best_acc:.3f}")

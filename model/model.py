# model/model_pro_improved.py

import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1️⃣ Créer dossier plots si inexistant
plots_dir = "plots"
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

# 2️⃣ Charger le dataset nettoyé
df = pd.read_csv("../data/skincare_cleaned.csv")
print("Shape initiale :", df.shape)

# 3️⃣ Filtrer catégories avec >=5 produits
counts = df['category'].value_counts()
valid_categories = counts[counts >= 5].index
df = df[df['category'].isin(valid_categories)]
print("Shape après suppression des catégories rares :", df.shape)

# 4️⃣ Encodage des colonnes catégorielles
le_brand = LabelEncoder()
le_usage = LabelEncoder()
le_category = LabelEncoder()

df['brand_encoded'] = le_brand.fit_transform(df['brand'])
df['usage_encoded'] = le_usage.fit_transform(df['usage_type'])
df['category_encoded'] = le_category.fit_transform(df['category'])

# 5️⃣ Features et target
X = df[['brand_encoded', 'usage_encoded']]
y = df['category_encoded']

# 6️⃣ Split train/test avec stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# 7️⃣ Standardisation pour KNN et Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =======================================
# 8️⃣ Modèles à tester
models = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), X_train_scaled, X_test_scaled),
    "K-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=5), X_train_scaled, X_test_scaled),
    "Decision Tree": (DecisionTreeClassifier(random_state=42), X_train, X_test)  # pas besoin de scaler
}

# 9️⃣ Boucle sur les modèles
for name, (model, X_tr, X_te) in models.items():
    print(f"\n=== {name} ===")
    
    # Entraînement
    model.fit(X_tr, y_train)
    
    # Prédiction
    y_pred = model.predict(X_te)
    
    # Accuracy et classification report
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")
    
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
    sns.barplot(x=top10_scores, y=top10_labels, hue=top10_labels, dodge=False, palette="viridis")
    plt.title(f"Top 10 catégories les mieux prédites - {name}")
    plt.xlabel("Précision")
    plt.ylabel("Catégorie")
    plt.xlim(0,1)
    plt.legend([],[], frameon=False)  # cache la légende inutile
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/top10_precision_{name.replace(' ','_')}.png")
    plt.show()
    
    # Matrice de confusion normalisée (pour top 10 seulement)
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

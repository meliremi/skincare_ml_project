# Skincare ML Project 🧴

Ce projet est un système de prédiction de catégorie de produits de soin de la peau à partir de la **marque** et du **type d'usage**. Il inclut la partie **Machine Learning** avec plusieurs modèles testés, et une **application Flask** pour l’inférence via une interface web.

---

## 📂 Structure du projet

skincare_ml_project/
│
├── data/ # Jeux de données
├── eda/ # Exploration des données
├── nettoyage/ # Scripts de nettoyage / preprocessing
├── model/ # Modèles ML et scripts
│   ├── saved_model/ # Modèles et encoders sauvegardés (.pkl)
│   ├── model_pro_final.py
│   ├── model_pro_final_tuned.py
│   └── inference.py # Script d'inférence en console
├── app.py # Application Flask pour l’inférence web
├── main.py # Script principal si besoin
├── README.md # Ce fichier
└── .gitignore

---

## 🧠 Machine Learning

- **Modèles testés** : Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest  
- **Meilleur modèle** : Random Forest  
- **Encoders et scaler** : sauvegardés dans `model/saved_model/` pour transformer les entrées utilisateur  

**Exemple de script d’inférence en console :**

```bash
python model/inference.py
🌐 Application Flask

L’application web permet de prédire la catégorie d’un produit via un formulaire simple.

URL locale : http://127.0.0.1:5000/

Champs : Marque et Type d’usage

Affichage : Catégorie prédite

Pour lancer l’application :
python app.py
⚡ Installation

Cloner le repo :

git clone https://github.com/meliremi/skincare_ml_project.git
cd skincare_ml_project


Installer les dépendances Python nécessaires (Flask, scikit-learn, numpy, joblib, etc.) dans un environnement virtuel.

Lancer l’application Flask :

python app.py
📦 Fichiers importants

model/saved_model/best_model.pkl : modèle entraîné

model/saved_model/le_brand.pkl : encoder marque

model/saved_model/le_usage.pkl : encoder type d’usage

model/saved_model/le_category.pkl : encoder catégorie

model/saved_model/scaler.pkl : StandardScaler pour les features

🔧 Notes

Les types d’usage et les marques doivent correspondre à ceux rencontrés lors de l’entraînement.

Les entrées inconnues renvoient un message d’avertissement.

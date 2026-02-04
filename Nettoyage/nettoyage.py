# nettoyage/nettoyage.py

import pandas as pd
import glob
import matplotlib.pyplot as plt

# 1️⃣ Charger tous les CSV
files = glob.glob("../data/*.csv")  # ../data/ car on est dans le dossier nettoyage
print(f"Nombre de fichiers trouvés : {len(files)}")

df_list = [pd.read_csv(file) for file in files]
df = pd.concat(df_list, ignore_index=True)
print("Shape initiale du dataset :", df.shape)

# 2️⃣ Sélection des colonnes utiles
df = df[['brand', 'usage_type', 'category']]
print("Shape après sélection des colonnes :", df.shape)

# 3️⃣ Supprimer les valeurs manquantes
print("Valeurs manquantes avant nettoyage :")
print(df.isnull().sum())
df.dropna(inplace=True)
print("Shape après suppression des valeurs manquantes :", df.shape)

# 4️⃣ Supprimer les doublons
df.drop_duplicates(inplace=True)
print("Shape après suppression des doublons :", df.shape)

# 5️⃣ Vérifier la distribution des catégories (top 10)
print("\nTop 10 catégories de produits :")
print(df['category'].value_counts().head(10))

# 6️⃣ Optionnel : sauvegarder le dataset nettoyé
df.to_csv("../data/skincare_cleaned.csv", index=False)
print("\nDataset nettoyé sauvegardé dans ../data/skincare_cleaned.csv")


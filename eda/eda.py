import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1️ Créer dossier plots si inexistant
plots_dir = "plots"
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

# 2️ Charger le dataset nettoyé
df = pd.read_csv("../data/skincare_cleaned.csv")
print("Shape du dataset nettoyé :", df.shape)
print(df.head())

# 3️ Statistiques descriptives rapides
print("\nStatistiques descriptives (counts par colonne) :")
print(df.describe(include='all'))

# 4️ Top 10 catégories de produits - Barplot
top_categories = df['category'].value_counts().head(10)
print("\nTop 10 catégories :")
print(top_categories)

plt.figure(figsize=(10,5))
sns.barplot(x=top_categories.values, y=top_categories.index, palette="viridis")  # horizontal bar
plt.title("Top 10 catégories de produits skincare")
plt.xlabel("Nombre de produits")
plt.ylabel("Catégorie")
plt.tight_layout()
plt.savefig(f"{plots_dir}/top_10_categories_bar.png")
plt.show()

# 4b️ Pie chart des catégories (top 10)
plt.figure(figsize=(8,8))
plt.pie(top_categories.values, labels=top_categories.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette("viridis", len(top_categories)))
plt.title("Répartition des 10 principales catégories")
plt.tight_layout()
plt.savefig(f"{plots_dir}/top_10_categories_pie.png")
plt.show()

# 5️ Top 10 marques - Horizontal Barplot
top_brands = df['brand'].value_counts().head(10)
print("\nTop 10 marques :")
print(top_brands)

plt.figure(figsize=(10,5))
sns.barplot(x=top_brands.values, y=top_brands.index, palette="coolwarm")
plt.title("Top 10 marques de produits skincare")
plt.xlabel("Nombre de produits")
plt.ylabel("Marque")
plt.tight_layout()
plt.savefig(f"{plots_dir}/top_10_brands.png")
plt.show()

# =======================================
# 6️ Distribution usage_type - countplot avec pourcentage
usage_counts = df['usage_type'].value_counts().head(10)
print("\nTop 10 usage_type :")
print(usage_counts)

plt.figure(figsize=(10,5))
sns.barplot(x=usage_counts.values, y=usage_counts.index, palette="magma")
plt.title("Top 10 types d'utilisation des produits skincare")
plt.xlabel("Nombre de produits")
plt.ylabel("Type d'utilisation")
plt.tight_layout()
plt.savefig(f"{plots_dir}/top_10_usage_type.png")
plt.show()

# 7️ Heatmap optionnelle : relation brand vs category (Top 10 marques et catégories)
top_brands_list = top_brands.index.tolist()
top_categories_list = top_categories.index.tolist()

heatmap_data = df[df['brand'].isin(top_brands_list) & df['category'].isin(top_categories_list)]
heatmap_table = pd.crosstab(heatmap_data['brand'], heatmap_data['category'])

plt.figure(figsize=(12,6))
sns.heatmap(heatmap_table, annot=True, fmt="d", cmap="YlGnBu")
plt.title("Heatmap : Top 10 marques vs Top 10 catégories")
plt.tight_layout()
plt.savefig(f"{plots_dir}/heatmap_brand_category.png")
plt.show()

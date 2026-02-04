import pandas as pd
import glob

# Charger tous les fichiers CSV du dossier data
files = glob.glob("data/*.csv")

print(f"Nombre de fichiers trouvés : {len(files)}")

# Lire chaque fichier et les stocker dans une liste
df_list = []
for file in files:
    df_list.append(pd.read_csv(file))

# Fusionner tous les fichiers
df = pd.concat(df_list, ignore_index=True)

print("Shape du dataset final :", df.shape)
print(df.head())

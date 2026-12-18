#load model.joblib
import pandas as pd
import re, sys, zlib, gzip, bz2, lzma

data = open("model.joblib", "rb").read()
for unpack in (lambda d: d, zlib.decompress, gzip.decompress, bz2.decompress, lzma.decompress):
    try:
        found = set(re.findall(rb"_sklearn_version.{0,4}?(\d+\.\d+[\w.]*)", unpack(data), re.S))
    except Exception:
        continue
    if found:
        print("Saved with scikit-learn", b", ".join(found).decode())
        break
else:
    print("Version not found in file")



import joblib


model = joblib.load("model.joblib")


"""
| Champ | Type | Exemple |
|---|---|---|
| genre_bota | chaîne | Tilia |
| espece | chaîne | henryana |
| stadededeveloppement | chaîne | Arbre jeune |
| hauteurarbre | chaîne | Moins de 10 m |
| typenature | chaîne | Libre |
| latitude | nombre [-90, 90] | 45.167347 |
| longitude | nombre [-180, 180] | 5.740972 |
"""

exemple = pd.DataFrame([{
    "genre_bota": "Tilia",
    "espece": "henryana",
    "stadededeveloppement": "Arbre jeune",
    "hauteurarbre": "Moins de 10 m",
    "typenature": "Libre",
    "latitude": 45.167347,
    "longitude": 5.740972
}])

print(model.predict(exemple))
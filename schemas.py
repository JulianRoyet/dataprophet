
from typing import Optional

from pydantic import BaseModel, Field

class CustomerFeatures (BaseModel):
    genre_bota: Optional[str] = Field(default=None, min_length=1)
    espece: Optional[str] = Field(default=None, min_length=1)
    stadededeveloppement: Optional[str] = Field(default=None, min_length=1)
    hauteurarbre: Optional[str] = Field(default=None, min_length=1)
    typenature: Optional[str] = Field(default=None, min_length=1)
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)

class HelpData(CustomerFeatures):
    label: int = Field(..., ge=1900, le=2026)  # the real planting year

class PredictionResponse  (BaseModel):
    year: float = Field(..., ge=1900, le=2026)  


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

Tous les champs doivent être présents ; `null` est accepté car le pipeline contient des imputers. 
Une chaîne vide, un champ inattendu ou une coordonnée invalide est rejeté (HTTP 422). Les catégories inconnues restent acceptées, conformément à `OneHotEncoder(handle_unknown='ignore')`. 
La cible `anneedeplantation` ne doit pas être envoyée.
"""
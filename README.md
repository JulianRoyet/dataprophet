# DataProphet — Corrigé de l’itération 1

## 1. Périmètre et adaptation du sujet

Le kit apprenant décrit un RandomForestClassifier de churn. Le notebook fourni, `ML1_GridSearch_RandomForest.ipynb`, entraîne en réalité un RandomForestRegressor pour prédire `anneedeplantation`. Ce corrigé utilise ce dernier, sans inventer de modèle de churn. Les noms des classes `CustomerFeatures` et `PredictionResponse` et les routes du kit sont conservés.

Le pipeline exporté est celui de la section 7 du notebook, avant la sélection de features de la section 10. Il inclut l’imputation, la standardisation, le one-hot encoding et la forêt. Le fichier `model.joblib` est un nouvel export issu d’un réentraînement, et non un renommage du pickle fourni. Le script reprend les meilleurs paramètres enregistrés dans les sorties du notebook (100 arbres, profondeur 15), avec le même découpage et la même graine. La recherche complète n’a pas été relancée pour produire cet export ; elle reste disponible via `--grid-search`.

## 2. Installation et lancement (missions 1.2 et 1.3)

Depuis le répertoire `dataprophet`, choisir une seule des deux méthodes ci-dessous. Utiliser Python 3.13 (le modèle a été entraîné avec Python 3.13.5). Les deux méthodes installent les mêmes dépendances depuis `requirements.txt`, sans Conda.

### Option A — uv

Avec `uv` déjà installé :

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Option B — pip

Avec Python 3.13, `venv` et pip déjà installés :

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Sous Windows (PowerShell), remplacer `source .venv/bin/activate` par `.venv\Scripts\Activate.ps1` et, pour la méthode pip, utiliser `py -3.13 -m venv .venv`.

### Lancement du service (les deux méthodes)

L'API charge le modèle depuis le registre MLflow (section 6). Pour la lancer hors Docker, démarrer d'abord le serveur MLflow, puis pointer l'API vers lui :

```sh
docker compose up -d mlflow
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000   # PowerShell : $env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Ouvrir http://127.0.0.1:8000/docs pour Swagger UI.

```sh
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

Pour créer le dépôt Git demandé :

```sh
git init
git add .
git commit -m "Iteration 1: expose ML1 model with FastAPI"
```

## 3. Contrat des données (mission 1.4)

| Champ | Type | Exemple |
|---|---|---|
| genre_bota | chaîne | Tilia |
| espece | chaîne | henryana |
| stadededeveloppement | chaîne | Arbre jeune |
| hauteurarbre | chaîne | Moins de 10 m |
| typenature | chaîne | Libre |
| latitude | nombre [-90, 90] | 45.167347 |
| longitude | nombre [-180, 180] | 5.740972 |

Tous les champs doivent être présents ; `null` est accepté car le pipeline contient des imputers. Une chaîne vide, un champ inattendu ou une coordonnée invalide est rejeté (HTTP 422). Les catégories inconnues restent acceptées, conformément à `OneHotEncoder(handle_unknown='ignore')`. La cible `anneedeplantation` ne doit pas être envoyée.

## 4. Prédiction réelle (mission 1.5)

```sh
curl -X POST http://127.0.0.1:8000/api/predict \
  -H 'Content-Type: application/json' \
  --data-binary @example.json
```

Résultat obtenu avec le modèle livré :

```json
{"prediction":1993.0122295037654,"label":"Année de plantation estimée : 1993"}
```

La valeur réelle du spécimen de l'exemple est 1975 : il s'agit d'une estimation statistique, pas d'une date certaine. Le label arrondit la prédiction pour la lecture, tandis que `prediction` conserve la valeur brute.

Le lifespan charge le pipeline une fois au démarrage par processus serveur. Contrairement à la consigne générique du kit, il faut ici fournir un DataFrame 2D avec les noms de colonnes : le `ColumnTransformer` du notebook sélectionne les colonnes par nom. Un tableau NumPy seul perdrait cette information. Les valeurs JSON null sont converties en NaN pour l’imputation sklearn.

## 5. Réentraînement et vérification

```sh
python train_model.py
# Facultatif : reproduire également la recherche des hyperparamètres
python train_model.py --grid-search
python -m pytest -q
```

Le notebook original et les données d’entraînement sont inclus pour la reproductibilité. Le script autonome évite d'installer les bibliothèques de visualisation du notebook. Pour exécuter le notebook lui-même, installer en plus Jupyter, matplotlib et seaborn avec `uv pip install jupyter matplotlib seaborn` ou `python -m pip install jupyter matplotlib seaborn`. Redémarrer le serveur après un nouvel export.

Résultats du réentraînement : MAE 6,49 ans ; RMSE 9,81 ans ; R² 0,702. Voir `training.log` et `test-results.txt`. Les tests couvrent les routes, Swagger, la concordance avec sklearn, les champs manquants, les valeurs invalides, null et les catégories inconnues.

Charger exclusivement des fichiers pickle/joblib de confiance : leur désérialisation peut exécuter du code. Ce corrigé est un service local pédagogique ; authentification et déploiement de production ne font pas partie de cette itération.

Les versions des dépendances directes dans `requirements.txt` correspondent à celles de l'environnement Python 3.13.5 utilisé pour les tests. Les dépendances transitives ne sont pas intégralement verrouillées. Conserver notamment la version de scikit-learn pour la compatibilité du modèle sérialisé. Une installation dans un environnement neuf nécessite l'accès aux paquets PyPI (ou à un miroir).

## 6. Docker et MLflow (registre de modèles)

`docker-compose.yml` définit notamment ces services :

| Service | Rôle |
|---|---|
| `mlflow` | Image officielle `ghcr.io/mlflow/mlflow:v3.18.0` : serveur de suivi et registre de modèles, interface sur http://127.0.0.1:5000. Métadonnées (SQLite) et artefacts dans le volume `mlflow_data`. |
| `api` | Service FastAPI sur http://127.0.0.1:8000 (port modifiable avec la variable `API_PORT`), charge `models:/Dataprophet@production` au démarrage. Le dossier `help_data/` est monté dans `/app/help_data`. |
| `prometheus` | Collecte les métriques de l'API toutes les 15 secondes (`prometheus.yml`), interface sur http://127.0.0.1:9090. Données dans le volume `prometheus_data`. |
| `grafana` | Tableaux de bord sur http://127.0.0.1:3006 (port défini par `GRAFANA_PORT` dans `.env`, 3000 sans ce fichier). Tableaux créés dans l'interface et comptes dans le volume `grafana_data`. |
| `airflow` | Lance les DAG de `dags/`, interface sur http://127.0.0.1:8081 (port défini par `AIRFLOW_PORT` dans `.env`, 8080 sans ce fichier). Image définie dans `Dockerfile.airflow`, données dans le volume `airflow_data`. |

Avec Docker Desktop lancé, depuis le répertoire `dataprophet` :

```sh
docker compose up -d --build
```

Le registre est vide au premier lancement : l'API démarre, mais `/predict` répond 503 tant qu'aucun modèle n'est enregistré.

### Entraîner et enregistrer un modèle (`train.py`)

`train.py` lit `data.pkl`, entraîne un `RandomForestClassifier` (une classe par année de plantation, après imputation, standardisation des coordonnées et one-hot encoding), puis enregistre dans MLflow les paramètres, les métriques (`accuracy`, `f1` et `roc_auc`, moyennes pondérées sur les années) et le modèle, ajouté au registre sous le nom `Dataprophet`. Le lancer dans le conteneur de l'API, qui a les mêmes versions de Python et des bibliothèques que le service :

```sh
docker compose build api
docker compose run --rm api python train.py
```

Options : `--max-depth` (20 par défaut), `--n-estimators`, `--seed`, `--data`. La taille du modèle croît vite avec la profondeur : environ 200 Mo à 20, 750 Mo sans limite.

Le script n'attribue pas d'alias. L'API sert la version qui porte l'alias `production` ; l'alias `staging` désigne la version en cours de validation. Les attribuer dans l'interface MLflow (Models → Dataprophet) ou en Python :

```python
from mlflow import MlflowClient
client = MlflowClient("http://127.0.0.1:5000")
client.set_registered_model_alias("Dataprophet", "staging", "1")
client.set_registered_model_alias("Dataprophet", "production", "2")
```

### Promouvoir une version (`promote_model.py`)

`promote_model.py` liste les modèles enregistrés et leurs versions (métriques et alias), puis demande le modèle, la version et l'alias à lui donner. L'alias est libre (lettres, chiffres, `-` et `_`) : s'il existe déjà, il est déplacé vers la version choisie, sans confirmation. L'API ne lit que `production`, en minuscules.

```sh
docker compose build api                                   # le script est copié dans l'image
docker compose run --rm api python promote_model.py        # interactif
docker compose run --rm api python promote_model.py --model Dataprophet --version 3 --alias production
```

Puis demander à l'API de charger la nouvelle version, sans interrompre les prédictions :

```sh
curl -X POST http://127.0.0.1:8000/reload
```

Si aucun modèle ne porte l'alias `production`, `/reload` répond 503 et l'API garde le modèle actuel.

Chaque enregistrement crée une nouvelle version ; l'API sert celle qui porte l'alias `production`. Pour revenir en arrière, déplacer cet alias vers une version précédente (`promote_model.py` ou interface MLflow), puis appeler `/reload`. Pour servir un autre modèle ou alias, définir la variable d'environnement `MODEL_URI` du service `api` (par exemple `models:/Dataprophet/2`). Les noms du registre sont sensibles à la casse.

### Envoyer un retour (`POST /api/helpdata`)

Le corps contient les mêmes champs que `/predict`, plus `label`, la vraie année de plantation (entier entre 1900 et 2026) :

```json
{"genre_bota": "Tilia", "espece": "henryana", "stadededeveloppement": "Arbre jeune", "hauteurarbre": "Moins de 10 m", "typenature": "Libre", "latitude": 45.167347, "longitude": 5.740972, "label": 2015}
```

L'API répond `{"status": "ok"}` et enregistre le retour dans `help_data/<identifiant court>.json`, un fichier par retour. Un corps invalide est rejeté (HTTP 422) sans rien écrire.

### Réentraîner avec les retours (`retrain.py`)

```sh
python retrain.py --threshold 0.95
```

`retrain.py` charge `data.pkl`, y ajoute les retours de `data/retrain_dataset.csv` (créé par le DAG `preprocessing`, voir la section Airflow), puis réentraîne le modèle avec les réglages de la version en `production`, dans un run nommé `churn-prediction-retrain`. Les deux modèles sont évalués sur le même jeu de test, que la production n'a pas vu à l'entraînement ; les retours ne servent qu'à l'entraînement. Les scores de la production sont enregistrés dans le run avec le préfixe `production_`.

Si le ROC AUC dépasse le seuil (`--threshold`, 0,95 par défaut), le modèle est ajouté au registre et reçoit l'alias `staging`. Sinon, il reste seulement dans le run. La comparaison avec la production est affichée mais ne bloque pas la promotion. L'alias `production` n'est jamais modifié.

`docker compose down` arrête les services et conserve le registre ; `docker compose down -v` supprime aussi le volume `mlflow_data`, donc toutes les expériences et versions.

- `serialization_format="cloudpickle"` est nécessaire : le `ColumnTransformer` contient des objets pandas que le format skops (défaut de MLflow 3) ne sait pas sérialiser. Le niveau de confiance est le même qu'un fichier joblib : ne charger que des modèles de ce registre.
- Le modèle est désérialisé dans le conteneur (Python 3.13, versions de `requirements.txt`) : l'enregistrer depuis un environnement avec la même version de scikit-learn.
- Les ports sont publiés sur 127.0.0.1 uniquement, et le serveur MLflow n'a pas d'authentification.
- La version de `mlflow` dans `requirements.txt` (3.18.0) doit rester alignée sur celle de l'image du serveur.

## 7. Métriques (Prometheus)

L'API expose ses métriques sur http://127.0.0.1:8000/metrics :

| Métrique | Type | Labels |
|---|---|---|
| `http_requests_total` | Counter : nombre de requêtes | `method`, `path`, `status` |
| `http_request_duration_seconds` | Histogram : temps passé par requête, en secondes | `method`, `path` |

Les appels à `/metrics` ne sont pas comptés, et les URL inconnues sont regroupées sous `path="unknown"`. Les compteurs repartent de zéro au redémarrage de l'API ; `rate()` et `increase()` en tiennent compte.

```sh
docker compose up -d --build api prometheus
```

Exemples de requêtes dans Prometheus :

```promql
sum by (path, status) (rate(http_requests_total[5m]))
histogram_quantile(0.95, sum by (le, path) (rate(http_request_duration_seconds_bucket[5m])))
```

### Tableaux de bord (Grafana)

```sh
docker compose up -d grafana
```

Première connexion sur http://127.0.0.1:3006 avec `admin` / `admin` ; Grafana demande ensuite un nouveau mot de passe.

- `grafana/provisioning/datasources/prometheus.yml` déclare Prometheus comme source de données par défaut (`http://prometheus:9090`, le nom du service dans le réseau Docker).
- `grafana/provisioning/dashboards/dashboards.yml` charge les tableaux de bord `.json` placés dans `grafana/dashboards/` (vide pour l'instant).

Après une modification de ces fichiers de configuration : `docker compose restart grafana`.

## 8. Automatisation (Airflow)

```sh
docker compose up -d --build airflow
```

| DAG | Planification | Rôle |
|---|---|---|
| `mlops_weekly` | lundi à 6 h (Europe/Paris) | Déclenche `preprocessing`, `retrain` puis `deploy`, chacun après la réussite du précédent. Si l'un échoue ou est désactivé, les suivants ne sont pas lancés. |
| `preprocessing` | par `mlops_weekly` | Lit les fichiers `*.json` de `help_data/`, les valide avec le schéma `HelpData` (les fichiers invalides sont ignorés et signalés dans les logs) et les réunit dans `data/retrain_dataset.csv`. |
| `retrain` | par `mlops_weekly` | Lance `retrain.py`, puis vérifie qu'un nouveau run `churn-prediction-retrain` terminé est apparu dans MLflow depuis le début du DAG. Sinon, le DAG échoue. |
| `deploy` | par `mlops_weekly` | `evaluate_metrics` compare le dernier run de `retrain` à la version en `production`. Si son ROC AUC est supérieur de plus de 0,01 et que son modèle porte l'alias `staging`, `promote_to_production` lui donne l'alias `production` ; l'ancienne version reçoit l'alias `previous`, puis `reload_api` fait charger le nouveau modèle par l'API. Sinon, `skip_promotion` écrit un message dans les logs. |

L'identifiant est `admin` ; le mot de passe est généré au premier démarrage :

```sh
docker compose exec airflow cat simple_auth_manager_passwords.json.generated
```

Les DAG sont actifs dès leur création et peuvent aussi être lancés à la main. Docker doit tourner le lundi à 6 h.

Pour revenir en arrière après une promotion, redonner l'alias `production` à la version `previous` avec `promote_model.py`, puis appeler `/reload`.

`retrain.py` s'exécute avec les bibliothèques de `requirements.txt`, séparées de celles d'Airflow : reconstruire l'image (`--build`) après une modification de ce fichier. Les modifications des DAG et des scripts sont prises en compte sans reconstruction.

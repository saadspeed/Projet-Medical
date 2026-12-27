# Documentation Machine Learning — Modèle Random Forest (CardioAI)

> **Avertissement** : CardioAI est un **prototype académique** à visée strictement éducative et expérimentale. Il ne constitue en aucun cas un dispositif médical validé cliniquement et ne doit pas être utilisé pour poser un diagnostic ou orienter une décision thérapeutique.

**Responsable** : Aymane Chadni (`aymanechadni@gmail.com`)  
**Branche GitHub** : `aymane`  
**Script principal** : `backend/app/ml/algorithms/random_forest.py`  
**Suivi MLflow (Databricks commun)** : https://dbc-abff144c-4353.cloud.databricks.com/ml/experiments/1491106976292750

---

## 1. Objectif

Concevoir, entraîner, optimiser et valider un classificateur **Random Forest** pour prédire la présence binaire d'une maladie cardiaque (`target ∈ {0, 1}`) à partir de 13 variables cliniques, en respectant strictement l'architecture commune du projet CardioAI (préprocesseur partagé, validation croisée stratifiée sans fuite de données, versionnement DVC local et traçabilité MLflow).

---

## 2. Description du dataset

- **Source** : UCI Heart Disease — Cleveland (`data/raw/processed.cleveland.txt`, 18 461 octets, MD5 `2d91a8ff69cfd9616aa47b59d6f843db`).
- **Effectif** : 303 observations sans doublons, 13 variables explicatives et 1 cible binaire (`num > 0 → 1`, `num == 0 → 0`).
- **Variables numériques (5)** : `age`, `trestbps`, `chol`, `thalach`, `oldpeak`.
- **Variables catégorielles (8)** : `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`.
- **Partition stratifiée (`random_state=42`, 80/20)** versionnée via DVC (`dvc.yaml` / `dvc.lock`) :
  - `data/processed/cleveland_train.csv` : **242 observations** (MD5 `988ec3ccfd87f14c121b4cd9e9d7526c`) — utilisées exclusivement pour l'entraînement et la validation croisée.
  - `data/processed/cleveland_test.csv` : **61 observations** — strictement réservées pour l'évaluation finale, jamais utilisées ici.

---

## 3. Prétraitement et prévention des fuites de données

Le préprocesseur commun non ajusté (`models/preprocessor_template.joblib`) est cloné et ajusté **exclusivement sur la partition d'entraînement de chaque fold** :
- **Branche numérique** : `SimpleImputer(strategy="median")` → `StandardScaler()`.
- **Branche catégorielle** : `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

Protocole de validation : `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` identique à `backend/app/ml/training.py`.

---

## 4. Modèles entraînés et résultats réels (CV 5-fold, `n = 242`)

24 configurations reproductibles (120 entraînements de folds) ont été évaluées autour des 6 configurations initiales et de la grille d'hyperparamètres (`n_estimators ∈ {100, 200, 300}`, `max_depth ∈ {None, 5, 10}`, `min_samples_split ∈ {2, 5}`, `min_samples_leaf ∈ {1, 2}`, `max_features ∈ {"sqrt", "log2"}`, `class_weight ∈ {None, "balanced"}`).

Les 4 runs clés ont été centralisés et vérifiés dans l'expérience MLflow commune (`1491106976292750`) :

| Run MLflow | Hyperparamètres clés | ROC-AUC | Accuracy | Precision | Recall | F1-score | Specificity | Run ID / Model URI |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Aymane-RandomForest-Best`** | `n=300, d=5, s=2, l=1, log2, None` | **90,48 % ± 2,43 %** | **82,61 % ± 4,17 %** | **83,56 % ± 4,33 %** | 77,35 % ± 8,26 % | **80,12 % ± 5,25 %** | **86,98 % ± 4,00 %** | `eca25d59652742549575f0e420a5105c`<br>`models:/m-aad83d80cf2c4fe6b02706dbd4454a90` |
| `Aymane-RandomForest-Optimized-01` | `n=200, d=None, s=5, l=1, log2, None` | 90,17 % ± 2,71 % | 81,80 % ± 2,84 % | 81,56 % ± 6,14 % | **79,17 % ± 8,54 %** | 79,81 % ± 3,53 % | 83,90 % ± 7,12 % | `4e8e1429ea39467d824f761f6ca1323b`<br>`models:/m-0f9b55c9fa274ec491425757f6b5dd9d` |
| `Aymane-RandomForest-Optimized-02` | `n=300, d=None, s=2, l=2, log2, balanced` | 90,17 % ± 2,93 % | 81,39 % ± 1,95 % | 81,60 % ± 3,85 % | 77,39 % ± 8,27 % | 79,03 % ± 3,32 % | 84,67 % ± 4,96 % | `e41462fc02d648c783edf45f3c876e8f`<br>`models:/m-737dea546378462ba97fbac6575fe021` |
| `Aymane-RandomForest-Baseline` | `n=100, d=None, s=2, l=1, sqrt, None` | 89,72 % ± 2,95 % | 81,81 % ± 3,07 % | 81,73 % ± 4,05 % | 78,26 % ± 9,81 % | 79,48 % ± 4,69 % | 84,67 % ± 4,96 % | `5605ed43b0de499bb5d5faa89e305756`<br>`models:/m-410aab389d86400aacf71f15d26fd811` |

*Référence équipe (Logistic Regression — Saad, même protocole)* : ROC-AUC **90,25 %**, Accuracy **84,71 %**, Precision **87,68 %**, Recall **78,34 %**, F1 **82,45 %**, Specificity **90,03 %**.

---

## 5. Justification du meilleur modèle

`Aymane-RandomForest-Best` (`n_estimators=300`, `max_depth=5`, `max_features="log2"`) est sélectionné selon la métrique principale du projet (**ROC-AUC moyen = 90,48 %**, +0,76 pt vs baseline) tout en réduisant la variance inter-folds (±2,43 % vs ±2,95 %). La profondeur bornée à 5 limite le surapprentissage sur un jeu de 242 observations et améliore la spécificité (86,98 %) ainsi que la précision (83,56 %). Matrice de confusion cumulée hors-fold : `TN = 114`, `FP = 17`, `FN = 25`, `TP = 86`.

---

## 6. Installation et exécution

```powershell
# 1. Activer l'environnement virtuel et installer les dépendances
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. Vérifier le pipeline de données DVC local
dvc status

# 3. Exécution locale hors-ligne (sans Databricks, dossier de sortie hors dépôt)
$env:PYTHONPATH = "."
python -m backend.app.ml.algorithms.random_forest --optimize --local --output "..\CardioAI_Aymane_Resultats"

# 4. Exécution vers MLflow Databricks (workspace commun CardioAI)
databricks auth login --host https://dbc-abff144c-4353.cloud.databricks.com
$env:DATABRICKS_HOST = "https://dbc-abff144c-4353.cloud.databricks.com"
$env:MLFLOW_TRACKING_URI = "databricks"
$env:MLFLOW_EXPERIMENT_ID = "1491106976292750"
$env:DATABRICKS_TOKEN = (databricks auth token --host https://dbc-abff144c-4353.cloud.databricks.com | ConvertFrom-Json).access_token
python -m backend.app.ml.algorithms.random_forest --optimize --output "..\CardioAI_Aymane_Resultats"

# 5. Lancer les tests unitaires
python -m pytest -v
```

---

## 7. Limites du modèle

- **Taille d'échantillon modeste** (`n = 242` en entraînement), entraînant une variabilité notable du Recall (±8,26 %).
- **Sélection sur CV** : les scores de validation croisée ayant servi à choisir les hyperparamètres ne remplacent pas l'évaluation finale sur les 61 observations réservées.
- **Seuil par défaut (`0,5`)** : 25 faux négatifs hors-fold ; un calibrage du seuil serait nécessaire pour un usage de dépistage.
- **Usage strictement académique** : prototype pédagogique non certifié pour un usage clinique réel.

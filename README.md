# CardioAI — Groupe 3

**Assistant intelligent d'information et d'analyse cardiovasculaire basé sur le RAG et le Machine Learning.**

## Objectif
Prototype académique comprenant :
- **Module RAG (prioritaire)** : questions-réponses documentées, recherche sémantique, résumé et classification des documents médicaux, citations traçables.
- **Module ML (extension soumise à validation)** : classification expérimentale d'observations du dataset UCI Heart Disease (Cleveland), sans diagnostic médical.

⚠️ **Usage éducatif uniquement**. Ne pas saisir de données personnelles de santé ou utiliser les résultats pour une décision médicale.

## Architecture
Streamlit (`frontend/`) → API FastAPI (`backend/app/`) → service RAG (documents autorisés + embeddings + ChromaDB + LLM) / service ML (prétraitement + classifieur sauvegardé).

## Démarrage rapide (Python 3.11+)
```bash
python -m venv .venv
# Windows PowerShell : .venv\Scripts\Activate.ps1
# macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.app.main:app --reload
# Dans un autre terminal :
streamlit run frontend/app.py
```
API : http://127.0.0.1:8000/docs

Les endpoints RAG et ML sont **des squelettes** : aucune vraie prédiction médicale ni réponse RAG n'est encore intégrée.

## Plan de travail
1. Conception et dépôt GitHub, rôles, UML.
2. Sélection des sources médicales publiques et préparation UCI Cleveland.
3. Implémentation RAG et entraînement/évaluation ML.
4. FastAPI, Streamlit, tests, Docker et rapport.

## Répartition à valider par l'équipe
Saad : chef de projet, architecture et IA. Aymane : IA et données. Les autres tâches : backend, frontend, RAG/intégration et tests, à affecter avec le groupe.

Voir `docs/architecture.md`, `docs/use_cases.md`, `docs/classes.md`, `docs/sequence.md`.

## Phase 3 - Machine Learning (terminee)

### Protocole experimental

- Dataset : UCI Heart Disease (Cleveland).
- Entrainement : 242 observations.
- Test independant : 61 observations.
- Validation croisee stratifiee : 5 folds.
- Random state : 42.
- Metrique principale : ROC-AUC.
- Preprocessing integre au pipeline.

### Comparaison des modeles

| Membre | Modele | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Saad | Logistic Regression | 0.8553 | 0.8462 | 0.8439 | 0.9070 |
| Aymane | Random Forest | 0.8261 | 0.7735 | 0.8012 | 0.9048 |
| Reda | SVM | 0.8304 | 0.7375 | 0.7962 | 0.9047 |
| Bilal | KNN | 0.8264 | 0.7830 | 0.8029 | 0.8996 |
| Yassir | Gradient Boosting | 0.8469 | 0.7830 | 0.8234 | 0.8958 |

### Modele selectionne

Logistic Regression :
- C : 1.0
- Penalty : L1
- Solver : liblinear
- Max iterations : 1000
- Threshold : 0.45

Selection basee sur le ROC-AUC, le Recall,
le F1-score et la stabilite en validation croisee.

### Resultats du Test final

| Metrique | Valeur |
|---|---|
| Accuracy | 85.25% |
| Precision | 80.65% |
| Recall | 89.29% |
| F1-score | 84.75% |
| ROC-AUC | 95.89% |
| Specificity | 81.82% |

Matrice de confusion : TN=27, FP=6, FN=3, TP=25.

### Tracabilite et reproductibilite

- MLflow Experiment : 1491106976292750
- Run ID : d484fc8cd96e42ff9b1d32dde95e765c
- Model URI : models:/m-bc083c0c631b4e26a2cf1c48cb5bb11a
- Modele local : models/cardio_model_final.joblib
- Versionnement : Git, DVC local et Databricks MLflow.
- Export local verifie sur le Test independant.

### Limites

- Taille reduite du dataset.
- Validation clinique non realisee.
- Difference des hashes preprocessing et DVC pour le SVM.
- Aucun stockage distant DVC configure.
- Le modele ne constitue pas un diagnostic medical.

### Prochaine phase

Integration FastAPI, developpement du RAG medical,
integration des services et tests.


## Phase 4.1 - FastAPI and ML integration

- Final Logistic Regression model integrated.
- Pydantic validation of 13 input features.
- API key authentication using X-API-Key.
- HTTP error handling: 401, 422, 500 and 503.
- Swagger documentation.
- Automated testing: 14/14 tests passed.

### API endpoints

| Method | Endpoint | Authentication |
|--------|----------|----------------|
| GET | /health | Public |
| POST | /ml/predict | API Key |
| GET | /ml/metrics | API Key |
| POST | /chat/ask | RAG pending |

### Run the API (PowerShell)

Generate a local API key:

    $env:CARDIO_API_KEY = (python -c "import secrets; print(secrets.token_hex(32))")

Start the server:

    python -m uvicorn backend.app.main:app --reload --port 8002

Swagger: http://127.0.0.1:8002/docs

### Run tests

    python -m pytest tests/test_ml_api.py -v

Academic prototype only. Not a medical device.

# CardioAI - Groupe 3

Assistant intelligent d'information et d'analyse cardiovasculaire
base sur le RAG et le Machine Learning.

## 1. Objectif

CardioAI est un prototype academique comprenant deux modules :

- RAG (module prioritaire) : recherche documentaire semantique,
  questions-reponses et citations tracables.
- Machine Learning : classification experimentale des observations
  du dataset UCI Heart Disease (Cleveland).

Usage educatif uniquement.

CardioAI ne constitue pas un dispositif medical.
Ne pas saisir de donnees personnelles de sante.
Ne pas utiliser ses resultats pour prendre une decision medicale.

Le resume et la classification documentaire font partie des
objectifs initiaux mais ne sont pas encore exposes par l'API.

## 2. Architecture

Utilisateur
    |
Interface Web React / TypeScript (phase 5, proxy serveur)
    |
API REST FastAPI
    |
    +-- Service Machine Learning
    |   +-- Validation Pydantic
    |   +-- Preprocessing
    |   +-- Logistic Regression
    |   +-- Prediction experimentale
    |
    +-- Service RAG
        +-- Embeddings MiniLM
        +-- ChromaDB
        +-- BGE Reranker
        +-- Prompt Engineering
        +-- Ollama / Qwen2.5
        +-- Validation des citations
        +-- Reponse documentee

## 3. Technologies

- Python
- React, TypeScript, Vite, Tailwind CSS
- Recharts, Lucide React, React Router
- FastAPI
- Pydantic
- Scikit-learn
- Pandas et NumPy
- PyMuPDF
- Sentence Transformers
- ChromaDB
- PyTorch
- Transformers
- Ollama
- Qwen2.5:7b
- MLflow et Databricks
- DVC
- Git et GitHub
- Pytest

## 4. Installation

Environnement de developpement valide : Python 3.10.

### Windows PowerShell

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip check

### Prerequis RAG

Installer Ollama depuis :

https://ollama.com/

Telecharger le modele generatif :

    ollama pull qwen2.5:7b

Telecharger les modeles d'embeddings et de reranking :

    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device='cpu')"

    python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-v2-m3', device='cpu')"

Ces telechargements necessitent une connexion Internet.
Les modeles sont ensuite utilises localement.

### Ressources locales

Les documents PDF autorises doivent etre disponibles dans :

    data/documents/

Le modele ML final doit etre disponible dans :

    models/cardio_model_final.joblib

Les PDF, les poids des modeles et la base vectorielle
ne sont pas directement stockes dans Git.

Le stockage DVC est local. La restauration sur une autre
machine necessite les artefacts correspondants.

### Indexation documentaire

    python -m backend.app.rag.ingestion

Cette commande construit la base vectorielle locale.

## 5. Phase 3 - Machine Learning

### Protocole experimental

- Dataset : UCI Heart Disease (Cleveland).
- Nombre total d'observations : 303.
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

### Resultats du test independant

| Metrique | Valeur |
|---|---|
| Accuracy | 85.25% |
| Precision | 80.65% |
| Recall | 89.29% |
| F1-score | 84.75% |
| ROC-AUC | 95.89% |
| Specificity | 81.82% |

Matrice de confusion :

    TN=27, FP=6
    FN=3, TP=25

### Tracabilite et reproductibilite

- MLflow Experiment : 1491106976292750
- Run ID : d484fc8cd96e42ff9b1d32dde95e765c
- Model URI : models:/m-bc083c0c631b4e26a2cf1c48cb5bb11a
- Modele local : models/cardio_model_final.joblib
- Versionnement : Git, DVC local et Databricks MLflow.
- Export local verifie sur le test independant.

### Limites du ML

- Taille reduite du dataset.
- Absence de validation clinique.
- Difference des hashes preprocessing et DVC pour le SVM.
- Aucun stockage distant DVC configure.
- La prediction ne constitue pas un diagnostic medical.

## 6. Phase 4.1 - API Machine Learning

- Integration du modele Logistic Regression final.
- Validation Pydantic des 13 variables.
- Authentification par API Key.
- Gestion des erreurs HTTP.
- Documentation Swagger.
- Tests automatises.

## 7. Phase 4.2 - RAG

### Corpus documentaire

| Document | Pages |
|---|---:|
| healthyheart_fs.pdf | 2 |
| HeartAttacks&Stroke.pdf | 48 |
| Prevention of CVD.pdf | 93 |
| Take_Action_For_Your_Heart_Get_Started_Factsheet (2).pdf | 2 |
| Total | 145 |

### Configuration du RAG

| Parametre | Valeur |
|---|---|
| Documents PDF | 4 |
| Pages | 145 |
| Chunks indexes | 1156 |
| Embedding | paraphrase-multilingual-MiniLM-L12-v2 |
| Dimension | 384 |
| Chunk size | 100 tokens |
| Chunk overlap | 20 tokens |
| Base vectorielle | ChromaDB |
| Distance | Cosine |
| Candidats retrieval | 50 |
| Top K | 5 |
| Reranker | BAAI/bge-reranker-v2-m3 |
| LLM | Qwen2.5:7b |
| Execution LLM | Ollama local |
| Temperature LLM | 0.0 |
| Contexte LLM | 4096 tokens |
| Maximum affirmations | 5 |

### Pipeline RAG

1. Extraction du texte des documents PDF.
2. Nettoyage et decoupage en chunks.
3. Generation des embeddings.
4. Indexation dans ChromaDB.
5. Recherche semantique.
6. Reranking des passages.
7. Filtrage bibliographique heuristique.
8. Construction du contexte et du prompt.
9. Generation JSON structuree.
10. Validation programmatique des references.
11. Construction des citations.
12. Retour de la reponse via FastAPI.

### Protections implementees

- Refus en cas de contexte documentaire insuffisant.
- Validation des numeros de references.
- Gestion des citations groupees.
- Suppression des references dupliquees.
- Filtrage bibliographique heuristique.
- Instructions interdisant les prescriptions personnalisees.
- Detection heuristique de certaines questions urgentes.
- Avertissement medical dans les reponses.
- Authentification de l'endpoint RAG.

### Evaluation fonctionnelle

La derniere evaluation ciblee a produit trois reponses
documentees sur trois questions.

| Question | Temps | Observation |
|---|---:|---|
| Facteurs de risque | 22.919 s | Sources presentes, reponse en anglais |
| Symptomes de crise cardiaque | 14.493 s | Confusion partielle entre pathologies |
| Prevention cardiovasculaire | 14.296 s | Sources presentes, reponse en anglais |

Temps moyen : 17.236 secondes.

Les evaluations precedentes ont egalement montre :

- Refus correct d'une question automobile.
- Refus d'une demande de prescription personnalisee.
- Generation d'une reponse en anglais.
- Message de securite immediat pour un exemple de douleur thoracique.

Ces observations constituent une evaluation fonctionnelle
exploratoire et non une validation clinique.

### Limites du RAG

- Corpus documentaire limite.
- Certaines sources sont anciennes.
- Extraction PDF et filtrage bibliographique imparfaits.
- Respect non systematique de la langue de la question.
- Confusion possible entre pathologies cardiovasculaires.
- Affirmations parfois insuffisamment soutenues par les sources.
- La validation des references ne garantit pas leur pertinence.
- Detection des urgences non exhaustive.
- Latence variable selon le materiel et les modeles.
- Absence de validation clinique.

Le champ supported indique une reponse acceptee par
les controles documentaires du pipeline, et non une
garantie de veracite medicale.

## 8. API REST

Version : 0.3.0.

| Methode | Endpoint | Authentification |
|---|---|---|
| GET | /health | Publique |
| POST | /ml/predict | API Key |
| GET | /ml/metrics | API Key |
| POST | /chat/ask | API Key |

### Demarrage de l'API

Generer une cle locale dans PowerShell :

    $env:CARDIO_API_KEY = (python -c "import secrets; print(secrets.token_hex(32))")

Demarrer Ollama si le service n'est pas actif :

    ollama serve

Dans le terminal contenant la variable CARDIO_API_KEY :

    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8003

Swagger :

http://127.0.0.1:8003/docs

OpenAPI :

http://127.0.0.1:8003/openapi.json

Health Check :

http://127.0.0.1:8003/health

### Authentification

Les endpoints proteges necessitent l'en-tete :

    X-API-Key: <local-api-key>

Ne jamais publier une cle reelle dans GitHub.

### Exemple RAG

POST /chat/ask

    {
        "question": "Comment prevenir les maladies cardiovasculaires ?"
    }

La reponse contient :

- question
- answer
- supported
- sources
- model_name
- response_time
- disclaimer

Chaque source contient son nom de fichier, son numero
de page PDF, son extrait et ses scores de recherche.

### Codes HTTP

| Code | Signification |
|---|---|
| 200 | Requete traitee |
| 401 | Cle API absente ou invalide |
| 422 | Donnees invalides |
| 500 | Erreur interne |
| 503 | Service ou modele indisponible |

## 9. Tests automatises

Executer :

    python -m pytest tests/ -q

Dernier resultat observe :

    63 passed, 1 warning in 14.53s

| Categorie | Tests reussis |
|---|---:|
| Machine Learning API | 14 |
| Pipeline RAG et LLM | 20 |
| API RAG | 14 |
| Fiabilite RAG | 14 |
| Health Check | 1 |
| Total | 63 |

Les tests utilisent notamment des mocks pour verifier
la logique applicative sans charger les modeles.

Les tests automatises ne garantissent pas la fiabilite
medicale des reponses generees.

## 10. Organisation du projet

    Cardio/
    |-- backend/
    |   |-- app/
    |       |-- api/
    |       |-- ml/
    |       |-- rag/
    |       |-- schemas/
    |       |-- main.py
    |-- frontend/
    |-- data/
    |-- models/
    |-- docs/
    |-- tests/
    |-- requirements.txt
    |-- .env.example
    |-- README.md

## 11. Equipe

Groupe 3 :

- Saad : chef de projet, architecture et IA.
- Aymane : IA et donnees.
- Reda : modele SVM.
- Bilal : modele KNN.
- Yassir : modele Gradient Boosting.

Les autres responsabilites sont a valider par l'equipe.

Documentation de conception :

- docs/architecture.md
- docs/use_cases.md
- docs/classes.md
- docs/sequence.md

## 12. Avancement

- Phase 1 : conception et initialisation.
- Phase 2 : preparation des donnees.
- Phase 3 : Machine Learning et MLOps.
- Phase 4.1 : integration FastAPI et ML.
- Phase 4.2 : implementation et evaluation fonctionnelle RAG.
- Phase 5 : interface web React / TypeScript (realisee).
- Phase 6 : packaging, Docker et livraison a realiser.

## 12.1 Interface Web (Phase 5)

L'interface web est developpee dans `frontend/` avec React, TypeScript,
Vite et Tailwind CSS.

### Architecture de securite (Proxy API)

Le navigateur n'a jamais acces a `CARDIO_API_KEY`.
Toutes les requetes frontend ciblent `/api/*` :

- En developpement (`npm run dev`), le serveur Vite proxyfie uniquement
  `/api/health`, `/api/ml/predict`, `/api/ml/metrics` et `/api/chat/ask`
  vers `BACKEND_URL` (defaut `http://127.0.0.1:8003`) en injectant
  `X-API-Key` cote serveur.
- En production (`npm run build` puis `npm run start`), le serveur Node
  `frontend/server/server.mjs` sert `frontend/dist/` et assure le meme
  proxy securise (pret pour Docker en Phase 6).

### Demarrage du frontend (Windows PowerShell)

Configurer une cle locale partagee dans `.env` a la racine du projet
(ce fichier est ignore par Git et lu automatiquement par FastAPI, le proxy
Vite et le serveur Node `frontend/server/server.mjs`) :

    Copy-Item .env.example .env
    # Puis renseigner CARDIO_API_KEY=<cle_hex> dans .env

Dans un premier terminal, demarrer le backend FastAPI :

    .\.venv\Scripts\Activate.ps1
    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8003

Dans un second terminal, demarrer le frontend React :

    cd frontend
    npm.cmd install
    npm.cmd run dev

L'interface est accessible sur `http://127.0.0.1:5173`.

Tests et compilation de production :

    cd frontend
    npm.cmd test
    npm.cmd run build
    npm.cmd run start

## 13. Avertissement

CardioAI est exclusivement un prototype academique.
Il ne remplace ni un medecin ni un professionnel de sante.
Aucune utilisation clinique n'est autorisee.

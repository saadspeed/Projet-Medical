# CardioAI — Groupe 3

**Assistant intelligent d’information cardiovasculaire et d’analyse expérimentale basé sur le RAG documentaire et le Machine Learning.**

> [!CAUTION]
> **Prototype académique exclusivement — Aucune validation clinique.**
> CardioAI n’est ni un dispositif médical ni un outil de diagnostic. Ne saisissez aucune donnée personnelle de santé et n’utilisez jamais ses résultats pour prendre une décision médicale.

---

## Table des matières

1. [Présentation et objectifs](#1-présentation-et-objectifs)
2. [Fonctionnalités](#2-fonctionnalités)
3. [Architecture globale](#3-architecture-globale)
4. [Technologies utilisées](#4-technologies-utilisées)
5. [Démarrage rapide](#5-démarrage-rapide)
6. [Installation complète avec Docker](#6-installation-complète-avec-docker)
7. [Installation en mode développement](#7-installation-en-mode-développement)
8. [Machine Learning et résultats expérimentaux](#8-machine-learning-et-résultats-expérimentaux)
9. [MLOps, MLflow et DVC](#9-mlops-mlflow-et-dvc)
10. [Pipeline RAG et corpus documentaire](#10-pipeline-rag-et-corpus-documentaire)
11. [API REST et sécurité](#11-api-rest-et-sécurité)
12. [Interface React](#12-interface-react)
13. [Tests et validation](#13-tests-et-validation)
14. [Persistance et reproductibilité](#14-persistance-et-reproductibilité)
15. [Organisation du projet](#15-organisation-du-projet)
16. [Limitations](#16-limitations)
17. [Équipe et contributions](#17-équipe-et-contributions)
18. [Avertissement médical](#18-avertissement-médical)

---

## 1. Présentation et objectifs

**CardioAI** est un projet académique développé par le **Groupe 3** combinant deux modules d’intelligence artificielle complémentaires dans un environnement local sécurisé :

- **RAG documentaire (module prioritaire)** : assistant conversationnel spécialisé dans la prévention et les maladies cardiovasculaires, s’appuyant sur un corpus de 4 documents PDF officiels (OMS et NHLBI), avec recherche vectorielle, reranking et validation programmatique des citations.
- **Machine Learning (classification expérimentale)** : évaluation expérimentale sur les 13 variables explicatives du dataset académique *UCI Heart Disease (Cleveland)* à l’aide d’un modèle de régression logistique régularisée L1.

Les objectifs initiaux incluaient également le résumé automatique et la classification documentaire, qui ne sont pas exposés par l’API dans cette version `0.3.0`.

---

## 2. Fonctionnalités

- **Assistant conversationnel RAG** : questions-réponses sourcées, citations cliquables `[n]` reliées aux extraits PDF et aux numéros de page, affichage des scores de distance et de reranking, gestion des refus hors corpus et des messages de sécurité (`supported=false`).
- **Simulation ML sur 13 variables** : formulaire validé selon le schéma Pydantic, chargement d’un exemple fictif reproductible, affichage du score de probabilité du modèle face au seuil de décision (`0.45`) et avertissement permanent.
- **Tableau de bord des performances** : métriques du test indépendant alimentées en direct par `GET /ml/metrics`, matrice de confusion et comparaison en validation croisée stratifiée (5 folds) des 5 algorithmes étudiés.
- **Bibliothèque documentaire** : présentation des 4 PDF indexés (métadonnées vérifiées, pagination, rôle dans le RAG).
- **Sécurité par proxy serveur** : authentification par clé API (`X-API-Key`) injectée exclusivement côté serveur (Node.js en production/Docker, proxy Vite en développement), jamais exposée dans le navigateur.

---

## 3. Architecture globale

```mermaid
flowchart LR
    User["Navigateur utilisateur<br/>(http://127.0.0.1:4173)"] -->|"HTTP /api/*"| FE["Frontend React + Proxy Node<br/>cardioai-frontend:0.3.0<br/>(Injection X-API-Key)"]
    FE -->|"Réseau Docker interne<br/>http://backend:8003"| BE["Backend FastAPI 0.3.0<br/>cardioai-backend:0.3.0"]

    subgraph BackendServices["Services Backend"]
        direction TB
        ML["Module Machine Learning<br/>Validation Pydantic · Pipeline Scikit-learn<br/>Logistic Regression (seuil 0.45)"]
        RAG["Module RAG<br/>MiniLM-L12-v2 · ChromaDB<br/>BGE Reranker v2-m3 · Validation JSON"]
    end

    BE --> ML
    BE --> RAG

    ML -->|"Lecture seule"| ModelVol["./models/cardio_model_final.joblib"]
    RAG -->|"Lecture seule"| DocsVol["./data/documents/*.pdf"]
    RAG <-->|"Volume persistant"| ChromaVol["Volume cardio_chroma<br/>(1 156 vecteurs)"]
    RAG <-->|"Volume persistant"| HFVol["Volume cardio_hf_cache<br/>(HF_HUB_OFFLINE=1)"]
    RAG -->|"host.docker.internal:11434"| Ollama["Ollama (Hôte Windows)<br/>Qwen2.5:7b"]
```

---

## 4. Technologies utilisées

| Couche | Technologies |
|---|---|
| **Frontend** | React 19, TypeScript, Vite 6, Tailwind CSS 4, React Router 7, Recharts, Lucide React, Framer Motion |
| **Proxy & Serveur Web** | Node.js 24 (`frontend/server/server.mjs` en production, proxy Vite en développement) |
| **Backend API** | Python 3.10, FastAPI, Uvicorn, Pydantic v2, `python-dotenv` |
| **Machine Learning** | Scikit-learn 1.7.2, Pandas 2.3.3, NumPy 2.2.6, Joblib 1.6.0 |
| **RAG & NLP** | PyMuPDF 1.28.2, ChromaDB 1.5.9, Sentence-Transformers 5.7.0 (`paraphrase-multilingual-MiniLM-L12-v2`), CrossEncoder (`BAAI/bge-reranker-v2-m3`), PyTorch 2.14.1, Transformers 5.20.2 |
| **LLM Local** | Ollama (`qwen2.5:7b`) |
| **MLOps & Versionnement** | MLflow 3.18.2 (Databricks), DVC 3.67.1 (stockage local), Git & GitHub |
| **Tests & Conteneurisation** | Pytest 8.4.2, HTTPX, Vitest 3, React Testing Library, Docker 29.1.2, Docker Compose 2.40.3 |

---

## 5. Démarrage rapide

Si les prérequis (Docker Desktop, Ollama avec `qwen2.5:7b`, artefacts locaux dans `models/` et `data/documents/`, et cache Hugging Face ou volume initialisé) sont déjà en place :

```powershell
# 1. Créer .env uniquement s'il n'existe pas encore
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    $key = python -c "import secrets; print(secrets.token_hex(32))"
    (Get-Content .env) -replace '^CARDIO_API_KEY=.*', "CARDIO_API_KEY=$key" | Set-Content .env -Encoding UTF8
}

# 2. Démarrer les conteneurs et attendre le healthcheck
docker compose up -d --wait
```

Ouvrir ensuite l’interface web sur : **http://127.0.0.1:4173**

---

## 6. Installation complète avec Docker

### 6.1 Prérequis logiciels et matériels

- **OS hôte validé** : Windows 10/11 avec PowerShell 5.1+ et WSL2 (Docker Desktop).
- **Docker** : Docker `29.1.2` et Docker Compose `2.40.3` (ou versions compatibles).
- **Ollama** : installé sur l’hôte Windows ([https://ollama.com/](https://ollama.com/)).
- **Ressources disque & RAM** : prévoir au minimum **15 à 20 Go d’espace disque libre** (image backend `10,6 Go`, image frontend `245 Mo`, modèles Hugging Face et poids `qwen2.5:7b` sous Ollama) et **16 Go de RAM recommandés** pour exécuter confortablement le LLM local et le reranker.

### 6.2 Clonage du dépôt GitHub

```powershell
git clone https://github.com/saadspeed/Projet-Medical.git
cd Projet-Medical
git checkout saad
```

### 6.3 Création sécurisée du fichier `.env`

Cette commande crée `.env` à partir de `.env.example` **sans écraser un fichier `.env` existant**, et génère une clé API aléatoire de 64 caractères hexadécimaux :

```powershell
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    $key = python -c "import secrets; print(secrets.token_hex(32))"
    (Get-Content .env) -replace '^CARDIO_API_KEY=.*', "CARDIO_API_KEY=$key" | Set-Content .env -Encoding UTF8
    Write-Host "Fichier .env créé avec une nouvelle CARDIO_API_KEY locale."
} else {
    Write-Host "Un fichier .env existe déjà ; aucune modification effectuée."
}
```

> [!IMPORTANT]
> Ne publiez jamais le fichier `.env` ni une valeur réelle de `CARDIO_API_KEY` sur GitHub. `.env` est exclu par `.gitignore` et `.dockerignore`.

### 6.4 Récupération des artefacts DVC locaux et des PDF autorisés

Les poids des modèles, les données brutes/traitées et les PDF ne sont pas stockés directement dans Git :

- Placer les **4 documents PDF autorisés** dans `data/documents/` :
  - `healthyheart_fs.pdf`
  - `HeartAttacks&Stroke.pdf`
  - `Prevention of CVD.pdf`
  - `Take_Action_For_Your_Heart_Get_Started_Factsheet (2).pdf`
- S’assurer que le modèle ML final est présent dans `models/cardio_model_final.joblib` (via le cache DVC local si disponible : `dvc pull`).

Vérification rapide sous PowerShell :

```powershell
Test-Path models\cardio_model_final.joblib
Get-ChildItem data\documents\*.pdf | Select-Object Name, Length
```

### 6.5 Installation d’Ollama et téléchargement de `qwen2.5:7b`

1. Installer Ollama sur Windows et vérifier que le service écoute sur le port `11434`.
2. Télécharger le modèle génératif :

```powershell
ollama pull qwen2.5:7b
ollama list
```

> [!NOTE]
> Pour permettre au conteneur backend Docker d’accéder à Ollama sur Windows via `http://host.docker.internal:11434`, Ollama doit accepter les connexions locales (si besoin, définir `$env:OLLAMA_HOST = "0.0.0.0:11434"` avant de lancer `ollama serve`, ou vérifier le pare-feu Windows).

### 6.6 Construction des images Docker

```powershell
docker compose build
```

Images produites et observées :

| Image | Tag | Taille observée | Durée de build observée |
|---|---|---:|---:|
| Backend (`Dockerfile.backend`) | `cardioai-backend:0.3.0` | `10,6 Go` | `828,5 s` |
| Frontend (`frontend/Dockerfile`) | `cardioai-frontend:0.3.0` | `245 Mo` | `30,2 s` |

### 6.7 Cache Hugging Face (réutilisation Windows ou téléchargement initial)

Dans `compose.yaml`, le service `backend` fonctionne avec `HF_HUB_OFFLINE="1"` et monte le volume persistant `cardio_hf_cache:/app/hf_cache`.

- **Option A — Copier le cache Hugging Face déjà présent sur Windows** vers le volume Docker :

```powershell
docker volume create cardioai_cardio_hf_cache
docker run --rm `
  -v "${env:USERPROFILE}\.cache\huggingface:/src:ro" `
  -v "cardioai_cardio_hf_cache:/dst" `
  alpine sh -c "cp -r /src/. /dst/"
```

- **Option B — Téléchargement initial dans le volume Docker** (en désactivant ponctuellement le mode offline) :

```powershell
docker compose run --rm --no-deps -e HF_HUB_OFFLINE=0 backend python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device='cpu'); CrossEncoder('BAAI/bge-reranker-v2-m3', device='cpu')"
```

### 6.8 Initialisation de la base vectorielle ChromaDB

Pour construire les 1 156 vecteurs dans le volume persistant `cardio_chroma` :

```powershell
docker compose run --rm --no-deps backend python -m backend.app.rag.ingestion
```

### 6.9 Vérification de la connexion Docker vers Ollama

```powershell
docker compose run --rm --no-deps backend python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags', timeout=5).status)"
```

Un code de retour `200` confirme que le conteneur backend joint bien Ollama sur l’hôte Windows.

### 6.10 Démarrage de l’application

```powershell
docker compose up -d --wait
docker compose ps
```

- **Interface web (frontend + proxy sécurisé)** : `http://127.0.0.1:4173`
- **Backend FastAPI** : exposé uniquement sur le réseau Docker interne (`expose: 8003`, non publié sur l’hôte).

### 6.11 Exécution des tests sous Docker

```powershell
docker compose exec backend python -m pytest tests/ -q
```

### 6.12 Arrêt et redémarrage des conteneurs

```powershell
# Arrêt propre en conservant les volumes persistants (ChromaDB + cache HF)
docker compose down

# Redémarrage avec attente du healthcheck
docker compose up -d --wait
```

> [!WARNING]
> La commande `docker compose down -v` **supprime les volumes persistants** (`cardio_chroma` et `cardio_hf_cache`), ce qui efface les 1 156 vecteurs indexés et le cache des modèles Hugging Face. N’utilisez `-v` que si vous souhaitez réinitialiser complètement l’environnement.

### 6.13 Dépannage Docker

| Symptôme | Cause probable | Solution |
|---|---|---|
| `CARDIO_API_KEY is required` au lancement | Fichier `.env` absent ou `CARDIO_API_KEY` vide | Exécuter la procédure de création de `.env` (section 6.3). |
| Erreur `503` sur `/api/chat/ask` | Ollama arrêté ou inaccessible depuis Docker | Vérifier `ollama serve` sur Windows et tester `host.docker.internal:11434` (section 6.9). |
| Échec de chargement MiniLM / BGE au démarrage | Volume `cardio_hf_cache` vide avec `HF_HUB_OFFLINE=1` | Initialiser le cache Hugging Face (section 6.7). |
| Réponses RAG vides / erreur ChromaDB | Volume `cardio_chroma` non indexé | Exécuter l’ingestion documentaire (section 6.8). |
| Erreur `401 Invalid or missing API key` | Clés différentes entre conteneurs ou modification récente de `.env` | Recréer les conteneurs : `docker compose up -d --force-recreate --wait`. |

---

## 7. Installation en mode développement

Environnement validé : **Python 3.10**, **Node.js 24**, **Windows PowerShell**.

### 7.1 Backend Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Téléchargement des modèles locaux (si absents du cache) et indexation locale :

```powershell
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device='cpu'); CrossEncoder('BAAI/bge-reranker-v2-m3', device='cpu')"
python -m backend.app.rag.ingestion
```

### 7.2 Lancement du backend et du frontend en développement

Créer d’abord `.env` à la racine (section 6.3), puis ouvrir deux terminaux PowerShell :

**Terminal 1 — Backend FastAPI (`http://127.0.0.1:8003`) :**

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8003
```

**Terminal 2 — Frontend React / Vite (`http://127.0.0.1:5173`) :**

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

> [!NOTE]
> Sous Windows PowerShell, si l’exécution de scripts bloque `npm`, utilisez `npm.cmd`.

Documentation Swagger locale (en mode dev uniquement) : `http://127.0.0.1:8003/docs` et `http://127.0.0.1:8003/openapi.json`.

---

## 8. Machine Learning et résultats expérimentaux

### 8.1 Protocole expérimental

- **Dataset** : *UCI Heart Disease (Cleveland)* — **303 observations**, **13 variables explicatives**.
- **Séparation** : **242 observations** d’entraînement, **61 observations** de test indépendant.
- **Validation croisée** : stratifiée à **5 folds** (`random_state = 42`), métrique principale **ROC-AUC**.
- **Prétraitement** : intégré au pipeline Scikit-learn.

### 8.2 Comparaison des 5 modèles (validation croisée 5-folds)

| Membre | Modèle | Accuracy | Recall | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Saad | **Logistic Regression** *(retenu)* | **0.8553** | **0.8462** | **0.8439** | **0.9070** |
| Aymane | Random Forest | 0.8261 | 0.7735 | 0.8012 | 0.9048 |
| Reda | SVM | 0.8304 | 0.7375 | 0.7962 | 0.9047 |
| Bilal | KNN | 0.8264 | 0.7830 | 0.8029 | 0.8996 |
| Yassir | Gradient Boosting | 0.8469 | 0.7830 | 0.8234 | 0.8958 |

### 8.3 Modèle sélectionné et hyperparamètres

- **Modèle** : `Logistic Regression`
- **Paramètres** : `C = 1.0`, `penalty = L1`, `solver = liblinear`, `max_iter = 1000`, `threshold = 0.45`, `random_state = 42`.
- **Justification** : meilleur ROC-AUC en validation croisée, meilleur Recall et meilleur F1-score avec une bonne stabilité.

### 8.4 Résultats sur le test indépendant (61 observations)

| Métrique | Résultat |
|---|---:|
| **Accuracy** | **85,25 %** |
| **Precision** | **80,65 %** |
| **Recall** | **89,29 %** |
| **F1-score** | **84,75 %** |
| **ROC-AUC** | **95,89 %** |
| **Specificity** | **81,82 %** |

Matrice de confusion sur le test indépendant :

| | Prédit Négatif (0) | Prédit Positif (1) |
|---|---:|---:|
| **Réel Négatif (0)** | `TN = 27` | `FP = 6` |
| **Réel Positif (1)** | `FN = 3` | `TP = 25` |

---

## 9. MLOps, MLflow et DVC

- **Suivi des expériences** : MLflow hébergé sur Databricks.
  - Experiment ID : `1491106976292750`
  - Run ID : `d484fc8cd96e42ff9b1d32dde95e765c`
  - Model URI : `models:/m-bc083c0c631b4e26a2cf1c48cb5bb11a`
- **Export final vérifié** : `models/cardio_model_final.joblib`
- **Versionnement des données et modèles** : DVC configuré en **stockage local uniquement** (`dvc.yaml`, `dvc.lock`, `models/cardio_model_final.joblib.dvc`), sans stockage distant configuré.

---

## 10. Pipeline RAG et corpus documentaire

### 10.1 Corpus documentaire

| Fichier PDF | Pages | Organisation éditrice |
|---|---:|---|
| `healthyheart_fs.pdf` | 2 | NHLBI / NIH |
| `HeartAttacks&Stroke.pdf` | 48 | OMS / WHO |
| `Prevention of CVD.pdf` | 93 | OMS / WHO |
| `Take_Action_For_Your_Heart_Get_Started_Factsheet (2).pdf` | 2 | NHLBI / NIH |
| **Total** | **145** | |

### 10.2 Paramètres et architecture du pipeline

| Composant | Configuration |
|---|---|
| **Extraction PDF** | PyMuPDF |
| **Découpage (Chunking)** | 100 tokens, recouvrement 20 tokens → **1 156 chunks et vecteurs** |
| **Embeddings** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (dim. 384) |
| **Base vectorielle** | ChromaDB (`cardio_medical_v1`, distance Cosine) |
| **Retrieval & Reranking** | 50 candidats → Top 5 via `BAAI/bge-reranker-v2-m3` |
| **LLM** | `qwen2.5:7b` via Ollama local (`LLM_CONTEXT_SIZE = 4096`) |
| **Sortie & citations** | Génération JSON structurée (max 5 affirmations) + validation programmatique |

Pipeline d’exécution :
`PDF → Extraction PyMuPDF → Chunking → Embeddings MiniLM → ChromaDB → Retrieval (50) → Reranking BGE (Top 5) → Filtrage bibliographique heuristique → Prompt & LLM Qwen2.5:7b → Validation JSON des références → Réponse citée`.

### 10.3 Garde-fous implémentés

- Refus des questions insuffisamment documentées ou hors périmètre.
- Validation programmatique des numéros de références et suppression des doublons.
- Filtrage bibliographique heuristique et gestion des citations groupées.
- Instructions interdisant les prescriptions personnalisées.
- Détection heuristique de certaines situations d’urgence (affichage prioritaire).
- Avertissement médical systématique et authentification par clé API.

---

## 11. API REST et sécurité

Version de l’API : `0.3.0`.

| Méthode | Endpoint | Authentification | Description |
|---|---|---|---|
| `GET` | `/health` | Publique | État de disponibilité du service FastAPI |
| `POST` | `/ml/predict` | `X-API-Key` | Classification expérimentale (13 variables Pydantic) |
| `GET` | `/ml/metrics` | `X-API-Key` | Métriques du test indépendant et matrice de confusion |
| `POST` | `/chat/ask` | `X-API-Key` | Question-réponse documentaire RAG |

Codes HTTP gérés : `200` (succès), `401` (clé API absente ou invalide), `422` (données invalides), `500` (erreur interne), `503` (modèle, ChromaDB ou Ollama indisponible).

**Sécurité de l’authentification** :
- Le navigateur ne possède jamais `CARDIO_API_KEY`.
- En production/Docker, le serveur Node [`frontend/server/server.mjs`](frontend/server/server.mjs) n’autorise que les 4 routes `/api/health`, `/api/ml/predict`, `/api/ml/metrics` et `/api/chat/ask`, et injecte `X-API-Key` côté serveur avant de relayer vers FastAPI.

---

## 12. Interface React

L’application web (`frontend/src/`) propose 6 pages accessibles et responsives :

1. **Accueil (`/`)** : présentation de CardioAI, illustration ECG, accès aux modules RAG et ML, avertissement académique.
2. **Assistant RAG (`/assistant`)** : chat documentaire sans mémoire LLM persistante, questions suggérées, citations `[n]` cliquables synchronisées avec le panneau des sources, gestion explicite de `supported=false`.
3. **Analyse ML (`/analyse`)** : formulaire complet des 13 variables UCI Cleveland, validation stricte, exemple fictif, jauge probabilité vs seuil `0.45`.
4. **Performances (`/performances`)** : graphiques Recharts distinguant le test indépendant (`GET /ml/metrics`) de la validation croisée à 5 folds.
5. **Bibliothèque (`/bibliotheque`)** : fiches des 4 PDF du corpus.
6. **À propos (`/a-propos`)** : présentation du Groupe 3, architecture technique et limites connues.

L’indicateur d’état dans la barre de navigation distingue la disponibilité du backend (`/api/health`) de l’authentification effective des endpoints protégés (`/api/ml/metrics`) : `API connectée · Auth OK`, `Backend actif · Clé API invalide`, `Backend actif · Service dégradé` ou `API hors ligne`.

---

## 13. Tests et validation

### 13.1 Suite de tests automatisés (69 tests distincts)

| Suite | Commande | Résultat validé |
|---|---|---|
| **Backend (Windows)** | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **63 passed** en `11,60 s` |
| **Backend (Docker Linux)** | `docker compose exec backend python -m pytest tests/ -q` | **63 passed** en `6,57 s` |
| **Frontend (Vitest + RTL)** | `cd frontend; npm.cmd test` | **6 passed** |
| **Compilation React** | `cd frontend; npm.cmd run build` | `tsc -b && vite build` réussie |
| **Dépendances Python** | `.\.venv\Scripts\python.exe -m pip check` | Aucune dépendance cassée |

Répartition des 63 tests backend : 14 (ML API), 20 (Pipeline RAG & LLM), 14 (API RAG), 14 (Fiabilité RAG), 1 (Health Check). Les tests automatisés utilisent notamment des mocks pour vérifier la logique applicative et ne garantissent pas la véracité médicale des réponses générées.

### 13.2 Validation de bout en bout (Windows & Docker)

- **Observation fictive ML** (`age=48, sex=1, cp=4, trestbps=124, chol=274, fbs=0, restecg=2, thalach=166, exang=0, oldpeak=0.5, slope=2, ca=0, thal=7`) :
  - `prediction`: `1`
  - `probability`: `0.7660521192115443`
  - `threshold`: `0.45`
  - Résultat strictement identique sous Windows et sous Docker.
- **Requête RAG (`POST /api/chat/ask`)** :
  - Réponse générée avec **4 citations documentaires**.
  - Premier temps de réponse observé sous Docker : **`31,041 s`**.
  - Temps de réponse après recréation des conteneurs : **`21,611 s`**.

---

## 14. Persistance et reproductibilité

Un cycle complet d’arrêt et de recréation a été validé avec `docker compose down` suivi de `docker compose up -d --wait` :

- Les **1 156 vecteurs** ChromaDB ont été conservés dans le volume `cardio_chroma`.
- Le cache des modèles Hugging Face (`paraphrase-multilingual-MiniLM-L12-v2` et `BAAI/bge-reranker-v2-m3`) est resté fonctionnel dans `cardio_hf_cache` en mode `HF_HUB_OFFLINE=1`.
- La prédiction ML et les réponses RAG sont demeurées fonctionnelles et identiques sans aucune perte de données.

---

## 15. Organisation du projet

```text
Cardio/
├── backend/
│   └── app/
│       ├── api/            # Routes FastAPI (ml_routes.py, rag_routes.py, security.py)
│       ├── ml/             # Configuration, algorithmes et prédicteur ML
│       ├── rag/            # Ingestion, embeddings, ChromaDB, reranker, LLM, pipeline
│       ├── schemas/        # Schémas Pydantic (ml.py, rag.py)
│       └── main.py         # Point d'entrée FastAPI 0.3.0
├── frontend/
│   ├── server/
│   │   └── server.mjs      # Serveur Node statique + proxy API sécurisé (prod/Docker)
│   ├── src/                # Application React + TypeScript + Tailwind CSS
│   ├── Dockerfile          # Image multi-stage Node 24 Alpine
│   ├── .dockerignore
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.ts      # Proxy Vite sécurisé pour le développement
│   └── app.py              # Ancien prototype Streamlit initial (conservé)
├── data/
│   ├── documents/          # 4 PDF médicaux autorisés (non versionnés dans Git)
│   ├── raw/                # Données brutes
│   └── processed/          # Jeux d'entraînement et de test Cleveland
├── models/                 # Modèle final .joblib et métadonnées .dvc
├── docs/                   # Documentation UML (architecture, classes, sequence, use_cases)
├── notebooks/              # Notebooks d'exploration et d'entraînement
├── tests/                  # 63 tests automatisés Pytest
├── compose.yaml            # Orchestration Docker Compose (frontend + backend)
├── Dockerfile.backend      # Image backend Python 3.10
├── .dockerignore
├── .env.example            # Modèle de configuration locale (sans secrets)
├── .gitignore
├── dvc.yaml / dvc.lock     # Pipeline DVC local
├── requirements.txt        # Dépendances Python épinglées
└── README.md
```

---

## 16. Limitations

- **Prototype académique non validé cliniquement** : aucune utilisation médicale ou diagnostique n’est autorisée.
- **Aucune donnée personnelle de santé** : le système ne doit recevoir aucune donnée nominative ou confidentielle de patients.
- **Dataset ML limité** : 303 observations historiques (*UCI Heart Disease Cleveland*), dont 61 en test indépendant.
- **Corpus documentaire limité et sources parfois anciennes** : 4 PDF uniquement, dont deux guides OMS publiés en 2005 et 2007.
- **Langue des réponses RAG** : le modèle répond parfois en anglais malgré une question posée en français.
- **Confusions possibles entre pathologies** : selon les passages récupérés, des confusions partielles peuvent apparaître entre pathologies cardiovasculaires.
- **Validation des citations non synonyme de véracité** : le champ `supported=true` et la présence de citations ne garantissent pas la pertinence ni la véracité médicale.
- **Latence variable** : temps de réponse RAG dépendant du matériel hôte, de la charge CPU/GPU et du modèle Ollama.
- **Image backend volumineuse** : `10,6 Go` (notamment en raison de PyTorch, Transformers et des dépendances NLP).
- **Dépendance à Ollama sur l’hôte** : le conteneur backend dépend du service Ollama exécuté sur la machine hôte (`host.docker.internal:11434`).
- **DVC local sans stockage distant** : aucun remote DVC distant n’est configuré.
- **Ressources locales hors Git** : les PDF, poids de modèles et vecteurs ChromaDB ne sont pas distribués directement par Git.
- **Installation sur une machine vierge** : l’installation complète sur une nouvelle machine n’a pas encore été intégralement validée de bout en bout.
- **Fonctionnalités non exposées par l’API** : le résumé automatique et la classification documentaire ne sont pas exposés par l’API dans cette version.

---

## 17. Équipe et contributions

**Groupe 3** :

- **Saad** : chef de projet, architecture globale, RAG, FastAPI, modèle *Logistic Regression* et intégration.
- **Aymane** : IA et préparation des données, modèle *Random Forest*.
- **Reda** : modèle *SVM*.
- **Bilal** : modèle *KNN*.
- **Yassir** : modèle *Gradient Boosting*.

Documentation de conception associée : [`docs/architecture.md`](docs/architecture.md), [`docs/use_cases.md`](docs/use_cases.md), [`docs/classes.md`](docs/classes.md), [`docs/sequence.md`](docs/sequence.md).

---

## 18. Avertissement médical

**CardioAI est exclusivement un prototype académique.**
Les résultats produits par le modèle de Machine Learning et par l’assistant RAG sont fournis à titre purement éducatif et expérimental. Ils ne remplacent en aucun cas l’avis d’un médecin ou d’un professionnel de santé qualifié. Aucune utilisation clinique, diagnostique ou thérapeutique n’est autorisée.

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

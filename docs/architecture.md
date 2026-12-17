# Architecture CardioAI

```mermaid
flowchart TD
    U[Utilisateur] --> F[Interface Streamlit]
    F --> API[FastAPI + validation Pydantic]
    API --> RAG[Service RAG]
    API --> ML[Service Machine Learning]
    RAG --> DB[(ChromaDB)]
    DB --> D[Documents médicaux publics validés]
    RAG --> LLM[LLM - réponses avec citations]
    ML --> MODEL[(Pipeline sklearn sauvegardé)]
    MODEL --> UCI[Dataset UCI Cleveland]
```

**Contraintes** : réponses RAG fondées sur les passages retrouvés ; abstention si preuve insuffisante ; pas de données de patients réels ni de diagnostic ; modèle ML réservé aux démonstrations fictives.

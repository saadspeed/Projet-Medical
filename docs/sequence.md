# Diagramme de séquence - question RAG

```mermaid
sequenceDiagram
    actor Utilisateur
    participant UI as Streamlit
    participant API as FastAPI
    participant RAG as RAGService
    participant DB as ChromaDB
    participant LLM
    Utilisateur->>UI: Pose une question
    UI->>API: POST /chat/ask
    API->>RAG: answer(question)
    RAG->>DB: Recherche de passages
    DB-->>RAG: Passages + références
    alt Sources suffisamment pertinentes
      RAG->>LLM: Question + passages
      LLM-->>RAG: Réponse fondée sur sources
      RAG-->>API: Réponse + références
    else Sources insuffisantes
      RAG-->>API: Abstention motivée
    end
    API-->>UI: Résultat JSON
    UI-->>Utilisateur: Affichage et citations
```

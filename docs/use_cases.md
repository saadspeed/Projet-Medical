# Diagramme de cas d'utilisation

```mermaid
flowchart LR
    U[Utilisateur] --> Q[Poser une question médicale générale]
    U --> S[Rechercher des sources]
    U --> R[Résumer un document autorisé]
    U --> C[Classifier un document]
    U --> P[Tester une observation fictive - ML]
    U --> M[Consulter les métriques ML]
    A[Administrateur du corpus] --> I[Indexer des documents validés]
```

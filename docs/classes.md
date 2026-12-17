# Diagramme de classes conceptuel

```mermaid
classDiagram
    class StreamlitUI
    class CardioAPI
    class RAGService {
      +answer(question)
      +search(query)
      +summarize(document_id)
      +classify(document_id)
    }
    class DocumentRepository {
      +retrieve(query)
      +get_source(id)
    }
    class MLService {
      +predict(features)
      +metrics()
    }
    class PredictionPipeline {
      +preprocess(features)
      +classify(features)
    }
    StreamlitUI --> CardioAPI
    CardioAPI --> RAGService
    CardioAPI --> MLService
    RAGService --> DocumentRepository
    MLService --> PredictionPipeline
```

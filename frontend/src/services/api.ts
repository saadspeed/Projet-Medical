import {
  ApiError,
  type HealthResponse,
  type MLMetricsResponse,
  type PredictionRequest,
  type PredictionResponse,
  type QuestionRequest,
  type RAGResponse,
} from '../types/api';

const DEFAULT_TIMEOUT_MS = 20_000;
const RAG_TIMEOUT_MS = 160_000; // Local Ollama + BGE reranker (~17s avg, up to ~2.5 min worst case)

function extractDetail(payload: unknown): string | undefined {
  if (!payload || typeof payload !== 'object') return undefined;
  const record = payload as Record<string, unknown>;
  if (typeof record.detail === 'string') return record.detail;
  if (Array.isArray(record.detail)) {
    return record.detail
      .map((item) => {
        if (item && typeof item === 'object') {
          const obj = item as Record<string, unknown>;
          const loc = Array.isArray(obj.loc) ? obj.loc.join('.') : '';
          const msg = typeof obj.msg === 'string' ? obj.msg : '';
          return loc ? `${loc}: ${msg}` : msg;
        }
        return String(item);
      })
      .filter(Boolean)
      .join(' ; ');
  }
  return undefined;
}

function mapHttpError(status: number, detail?: string): ApiError {
  if (status === 401) {
    return new ApiError(
      'Authentification API refusée (clé API absente ou invalide côté serveur proxy).',
      'unauthorized',
      status,
      detail
    );
  }
  if (status === 422) {
    return new ApiError(
      'Les données envoyées sont invalides selon le schéma attendu par le backend.',
      'validation',
      status,
      detail
    );
  }
  if (status === 503) {
    return new ApiError(
      'Service IA ou modèle local momentanément indisponible (vérifiez FastAPI, Ollama et les modèles).',
      'unavailable',
      status,
      detail
    );
  }
  if (status === 504) {
    return new ApiError(
      'Le délai de réponse du serveur proxy a été dépassé.',
      'timeout',
      status,
      detail
    );
  }
  return new ApiError(
    'Erreur interne du serveur lors du traitement de la requête.',
    'server',
    status,
    detail
  );
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
  timeoutMs: number = DEFAULT_TIMEOUT_MS
): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(path, {
      ...options,
      headers: {
        Accept: 'application/json',
        ...(options.body ? { 'Content-Type': 'application/json' } : {}),
        ...(options.headers || {}),
      },
      signal: controller.signal,
    });

    const rawText = await response.text();
    let parsed: unknown = undefined;
    if (rawText) {
      try {
        parsed = JSON.parse(rawText);
      } catch {
        parsed = undefined;
      }
    }

    if (!response.ok) {
      throw mapHttpError(response.status, extractDetail(parsed));
    }

    if (parsed === undefined) {
      throw new ApiError(
        'Réponse JSON invalide reçue du serveur.',
        'server',
        response.status
      );
    }

    return parsed as T;
  } catch (err) {
    if (err instanceof ApiError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError(
        'Délai d’attente dépassé. La génération locale peut prendre plus de temps selon le matériel.',
        'timeout'
      );
    }
    throw new ApiError(
      'Impossible de joindre le serveur API. Vérifiez que le proxy et le backend FastAPI sont démarrés.',
      'network'
    );
  } finally {
    window.clearTimeout(timer);
  }
}

export const cardioApi = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/api/health', { method: 'GET' }, 8_000);
  },

  askRag(question: string): Promise<RAGResponse> {
    const payload: QuestionRequest = { question: question.trim() };
    return requestJson<RAGResponse>(
      '/api/chat/ask',
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      RAG_TIMEOUT_MS
    );
  },

  predictMl(payload: PredictionRequest): Promise<PredictionResponse> {
    return requestJson<PredictionResponse>(
      '/api/ml/predict',
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      DEFAULT_TIMEOUT_MS
    );
  },

  getMlMetrics(): Promise<MLMetricsResponse> {
    return requestJson<MLMetricsResponse>(
      '/api/ml/metrics',
      { method: 'GET' },
      DEFAULT_TIMEOUT_MS
    );
  },
};

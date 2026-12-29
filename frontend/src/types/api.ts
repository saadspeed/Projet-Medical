export interface HealthResponse {
  status: string;
  project: string;
}

export interface PredictionRequest {
  age: number;
  sex: 0 | 1;
  cp: 1 | 2 | 3 | 4;
  trestbps: number;
  chol: number;
  fbs: 0 | 1;
  restecg: 0 | 1 | 2;
  thalach: number;
  exang: 0 | 1;
  oldpeak: number;
  slope: 1 | 2 | 3;
  ca: 0 | 1 | 2 | 3;
  thal: 3 | 6 | 7;
}

export interface PredictionResponse {
  prediction: 0 | 1;
  probability: number;
  threshold: number;
  model_name: string;
  disclaimer: string;
}

export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface MLMetricsResponse {
  model: string;
  dataset: string;
  evaluation: string;
  train_size: number;
  test_size: number;
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  specificity: number;
  confusion_matrix: ConfusionMatrix;
  disclaimer: string;
}

export interface QuestionRequest {
  question: string;
}

export interface SourceReference {
  reference: number;
  source: string;
  page: number;
  excerpt: string;
  distance: number;
  rerank_score: number;
}

export interface RAGResponse {
  question: string;
  answer: string;
  supported: boolean;
  sources: SourceReference[];
  model_name: string;
  response_time: number;
  disclaimer: string;
}

export type ApiErrorKind =
  | 'unauthorized'
  | 'validation'
  | 'unavailable'
  | 'server'
  | 'timeout'
  | 'network';

export class ApiError extends Error {
  readonly status?: number;
  readonly kind: ApiErrorKind;
  readonly detail?: string;

  constructor(
    message: string,
    kind: ApiErrorKind,
    status?: number,
    detail?: string
  ) {
    super(message);
    this.name = 'ApiError';
    this.kind = kind;
    this.status = status;
    this.detail = detail;
  }
}

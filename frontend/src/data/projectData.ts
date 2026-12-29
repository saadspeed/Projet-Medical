import type { PredictionRequest } from '../types/api';

export interface CrossValidationModelResult {
  member: string;
  model: string;
  accuracy: number;
  recall: number;
  f1: number;
  rocAuc: number;
  selected?: boolean;
}

export const CROSS_VALIDATION_MODELS: CrossValidationModelResult[] = [
  {
    member: 'Saad',
    model: 'Logistic Regression',
    accuracy: 0.8553,
    recall: 0.8462,
    f1: 0.8439,
    rocAuc: 0.907,
    selected: true,
  },
  {
    member: 'Aymane',
    model: 'Random Forest',
    accuracy: 0.8261,
    recall: 0.7735,
    f1: 0.8012,
    rocAuc: 0.9048,
  },
  {
    member: 'Reda',
    model: 'SVM',
    accuracy: 0.8304,
    recall: 0.7375,
    f1: 0.7962,
    rocAuc: 0.9047,
  },
  {
    member: 'Bilal',
    model: 'KNN',
    accuracy: 0.8264,
    recall: 0.783,
    f1: 0.8029,
    rocAuc: 0.8996,
  },
  {
    member: 'Yassir',
    model: 'Gradient Boosting',
    accuracy: 0.8469,
    recall: 0.783,
    f1: 0.8234,
    rocAuc: 0.8958,
  },
];

export const SELECTED_MODEL_CONFIG = {
  name: 'Logistic Regression',
  c: 1.0,
  penalty: 'L1',
  solver: 'liblinear',
  maxIter: 1000,
  threshold: 0.45,
  randomState: 42,
  cvFolds: 5,
  totalObservations: 303,
  featuresCount: 13,
  mlflowExperimentId: '1491106976292750',
  mlflowRunId: 'd484fc8cd96e42ff9b1d32dde95e765c',
  artifactPath: 'models/cardio_model_final.joblib',
};

export const FICTIVE_ML_EXAMPLE: PredictionRequest = {
  age: 48,
  sex: 1,
  cp: 4,
  trestbps: 124,
  chol: 274,
  fbs: 0,
  restecg: 2,
  thalach: 166,
  exang: 0,
  oldpeak: 0.5,
  slope: 2,
  ca: 0,
  thal: 7,
};

export interface DocumentResource {
  filename: string;
  title: string;
  pages: number;
  organization: string;
  publicationYear: string;
  language: string;
  description: string;
  ragRole: string;
  topics: string[];
}

export const DOCUMENT_CORPUS: DocumentResource[] = [
  {
    filename: 'Prevention of CVD.pdf',
    title:
      'Prevention of Cardiovascular Disease: Guidelines for assessment and management of total cardiovascular risk',
    pages: 93,
    organization: 'Organisation mondiale de la Santé (WHO / OMS)',
    publicationYear: '2007',
    language: 'Anglais',
    description:
      'Recommandations de référence de l’OMS pour l’évaluation et la prise en charge du risque cardiovasculaire global, incluant l’hypertension, les lipides, le tabagisme et la prévention.',
    ragRole:
      'Source principale pour les questions sur les facteurs de risque cardiovasculaire, les seuils d’évaluation du risque et les stratégies de prévention.',
    topics: ['Prévention', 'Facteurs de risque', 'Recommandations OMS', 'Risque global'],
  },
  {
    filename: 'HeartAttacks&Stroke.pdf',
    title:
      'Avoiding Heart Attacks and Strokes: Don’t be a victim – Protect yourself',
    pages: 48,
    organization: 'Organisation mondiale de la Santé (WHO / OMS)',
    publicationYear: '2005',
    language: 'Anglais',
    description:
      'Guide d’information grand public de l’OMS expliquant les mécanismes, les signes d’alerte et les mesures de protection face aux infarctus du myocarde et aux accidents vasculaires cérébraux.',
    ragRole:
      'Alimente les réponses pédagogiques sur la reconnaissance des symptômes, l’hygiène de vie et la réduction des risques d’infarctus et d’AVC.',
    topics: ['Infarctus', 'AVC', 'Signes d’alerte', 'Hygiène de vie'],
  },
  {
    filename: 'Take_Action_For_Your_Heart_Get_Started_Factsheet (2).pdf',
    title: 'Take Action for Your Heart: Get Started! Factsheet',
    pages: 2,
    organization: 'National Heart, Lung, and Blood Institute (NHLBI / NIH)',
    publicationYear: '2024',
    language: 'Anglais',
    description:
      'Fiche pratique récente du NHLBI proposant des actions concrètes au quotidien : sommeil de qualité, activité physique, alimentation saine, gestion du stress et suivi de la tension artérielle.',
    ragRole:
      'Fournit des recommandations pratiques et récentes sur la prévention quotidienne et les habitudes de vie favorables à la santé cardiaque.',
    topics: ['Prévention quotidienne', 'Sommeil', 'Activité physique', 'Alimentation'],
  },
  {
    filename: 'healthyheart_fs.pdf',
    title: 'In Brief: Your Guide to a Healthy Heart',
    pages: 2,
    organization: 'National Heart, Lung, and Blood Institute (NHLBI / NIH)',
    publicationYear: '2006',
    language: 'Anglais',
    description:
      'Synthèse éducative présentant les principaux facteurs de risque modifiables des maladies cardiaques (tabagisme, hypertension, cholestérol, surpoids, sédentarité, diabète).',
    ragRole:
      'Complète le corpus sur la vulgarisation des facteurs de risque majeurs et les premiers gestes de prévention.',
    topics: ['Facteurs modifiables', 'Cholestérol', 'Hypertension', 'Diabète'],
  },
];

export const RAG_PIPELINE_CONFIG = {
  documentsCount: 4,
  totalPages: 145,
  indexedChunks: 1156,
  chunkSizeTokens: 100,
  chunkOverlapTokens: 20,
  embeddingModel: 'paraphrase-multilingual-MiniLM-L12-v2',
  embeddingDimension: 384,
  vectorStore: 'ChromaDB (Cosine)',
  retrievalCandidates: 50,
  topK: 5,
  reranker: 'BAAI/bge-reranker-v2-m3',
  llm: 'Qwen2.5:7b (Ollama local)',
  temperature: 0.0,
  avgObservedLatencySec: 17.2,
};

export interface TeamMember {
  name: string;
  role: string;
  focus: string;
}

export const TEAM_MEMBERS: TeamMember[] = [
  {
    name: 'Saad',
    role: 'Chef de projet, Architecture & IA',
    focus: 'Coordination Groupe 3, architecture globale, RAG, Logistic Regression, FastAPI',
  },
  {
    name: 'Aymane',
    role: 'IA & Données',
    focus: 'Préparation des données et modélisation Random Forest',
  },
  {
    name: 'Reda',
    role: 'Machine Learning',
    focus: 'Modélisation et évaluation SVM (Support Vector Machine)',
  },
  {
    name: 'Bilal',
    role: 'Machine Learning',
    focus: 'Modélisation et évaluation KNN (K-Nearest Neighbors)',
  },
  {
    name: 'Yassir',
    role: 'Machine Learning',
    focus: 'Modélisation et évaluation Gradient Boosting',
  },
];

export const KNOWN_LIMITS = {
  rag: [
    'Certaines réponses à des questions en français peuvent être générées en anglais.',
    'Confusion possible entre différentes pathologies cardiovasculaires selon les passages récupérés.',
    'Certaines affirmations générées peuvent être insuffisamment soutenues par les sources.',
    'Certaines sources du corpus sont anciennes (2005–2007) et le corpus reste limité à 4 PDF.',
    'La détection heuristique des situations d’urgence n’est pas exhaustive.',
    'L’endpoint actuel ne dispose pas de mémoire conversationnelle côté LLM.',
    'Absence de validation clinique.',
  ],
  ml: [
    'Taille réduite du dataset UCI Heart Disease Cleveland (303 observations au total, 61 en test).',
    'Absence de validation clinique : la probabilité du modèle n’est pas une probabilité médicale validée.',
    'Modèle entraîné sur des données historiques académiques, non représentatives de toutes les populations.',
    'Aucun stockage distant DVC configuré (versionnement local uniquement).',
  ],
};

export const SUGGESTED_RAG_QUESTIONS = [
  'Comment prévenir les maladies cardiovasculaires selon les guides de l’OMS ?',
  'Quels sont les principaux facteurs de risque d’une crise cardiaque ?',
  'Quels sont les signes d’alerte d’un AVC ou d’un infarctus ?',
  'Quel rôle jouent le sommeil et l’activité physique pour la santé cardiaque ?',
];

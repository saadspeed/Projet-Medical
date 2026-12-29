import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertCircle, BarChart3, CheckCircle2, Database, Layers, RefreshCw } from 'lucide-react';
import { AcademicBanner } from '../components/AcademicBanner';
import { ErrorAlert } from '../components/ErrorAlert';
import {
  CROSS_VALIDATION_MODELS,
  KNOWN_LIMITS,
  SELECTED_MODEL_CONFIG,
} from '../data/projectData';
import { cardioApi } from '../services/api';
import { ApiError, type MLMetricsResponse } from '../types/api';

function pct(val: number): string {
  return `${(val * 100).toFixed(2)} %`;
}

export function MetricsPage() {
  const [metrics, setMetrics] = useState<MLMetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | null>(null);

  const fetchMetrics = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await cardioApi.getMlMetrics();
      setMetrics(data);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err
          : new ApiError('Impossible de récupérer les métriques ML.', 'server')
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void fetchMetrics();
  }, []);

  const cvChartData = CROSS_VALIDATION_MODELS.map((m) => ({
    name: m.model,
    'ROC-AUC (%)': Number((m.rocAuc * 100).toFixed(2)),
    'Accuracy (%)': Number((m.accuracy * 100).toFixed(2)),
    'F1-score (%)': Number((m.f1 * 100).toFixed(2)),
    selected: m.selected,
  }));

  const testChartData = metrics
    ? [
        { metric: 'Accuracy', value: Number((metrics.accuracy * 100).toFixed(2)) },
        { metric: 'Precision', value: Number((metrics.precision * 100).toFixed(2)) },
        { metric: 'Recall', value: Number((metrics.recall * 100).toFixed(2)) },
        { metric: 'F1-score', value: Number((metrics.f1 * 100).toFixed(2)) },
        { metric: 'ROC-AUC', value: Number((metrics.roc_auc * 100).toFixed(2)) },
        { metric: 'Specificity', value: Number((metrics.specificity * 100).toFixed(2)) },
      ]
    : [];

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="font-display text-2xl font-bold text-[#0F172A] sm:text-3xl">
            Performances du modèle Machine Learning
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Évaluation sur test indépendant (<code className="font-mono">GET /ml/metrics</code>) et comparaison en
            validation croisée 5-folds.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void fetchMetrics()}
          disabled={loading}
          className="inline-flex items-center gap-2 self-start rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-[#0F172A] transition hover:bg-slate-50 disabled:opacity-50"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Actualiser depuis l’API
        </button>
      </div>

      <AcademicBanner compact />

      {error && <ErrorAlert error={error} onRetry={() => void fetchMetrics()} />}

      {/* Independent Test Metrics from Backend */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <BarChart3 className="h-5 w-5 text-[#2563EB]" aria-hidden="true" />
            <h2 className="font-display text-xl font-bold text-[#0F172A]">
              Résultats du test indépendant ({metrics?.test_size ?? 61} observations)
            </h2>
          </div>
          <span className="rounded-full bg-[#2563EB]/10 px-3 py-1 font-mono text-xs font-semibold text-[#2563EB]">
            Évaluation hors échantillon d’entraînement
          </span>
        </div>

        {loading && !metrics ? (
          <div className="grid gap-4 sm:grid-cols-3 lg:grid-cols-6">
            {Array.from({ length: 6 }).map((_, idx) => (
              <div key={idx} className="h-24 animate-pulse rounded-2xl border border-slate-200 bg-white p-4" />
            ))}
          </div>
        ) : metrics ? (
          <>
            <div className="grid gap-4 sm:grid-cols-3 lg:grid-cols-6">
              {[
                { label: 'Accuracy', value: pct(metrics.accuracy), highlight: false },
                { label: 'Precision', value: pct(metrics.precision), highlight: false },
                { label: 'Recall', value: pct(metrics.recall), highlight: false },
                { label: 'F1-score', value: pct(metrics.f1), highlight: false },
                { label: 'ROC-AUC', value: pct(metrics.roc_auc), highlight: true },
                { label: 'Specificity', value: pct(metrics.specificity), highlight: false },
              ].map((kpi) => (
                <div
                  key={kpi.label}
                  className={`rounded-2xl border p-4 shadow-xs ${
                    kpi.highlight
                      ? 'border-[#2563EB]/40 bg-gradient-to-br from-[#2563EB]/5 to-white'
                      : 'border-slate-200 bg-white'
                  }`}
                >
                  <p className="text-xs font-medium text-slate-500">{kpi.label}</p>
                  <p className="mt-1 font-mono text-2xl font-bold text-[#0F172A]">{kpi.value}</p>
                </div>
              ))}
            </div>

            <div className="grid gap-6 lg:grid-cols-12">
              {/* Bar Chart of Independent Test Metrics */}
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-7">
                <h3 className="font-display text-base font-bold text-[#0F172A]">
                  Profil des métriques (Test indépendant)
                </h3>
                <p className="mb-4 text-xs text-slate-500">
                  Modèle : {metrics.model} · Seuil : {metrics.threshold} · Dataset : {metrics.dataset}
                </p>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={testChartData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="metric" tick={{ fontSize: 12, fill: '#475569' }} />
                      <YAxis domain={[60, 100]} tick={{ fontSize: 12, fill: '#475569' }} unit="%" />
                      <Tooltip formatter={(val: number) => [`${val.toFixed(2)} %`, 'Score']} />
                      <Bar dataKey="value" radius={[8, 8, 0, 0]}>
                        {testChartData.map((entry) => (
                          <Cell
                            key={entry.metric}
                            fill={entry.metric === 'ROC-AUC' ? '#0D9488' : '#2563EB'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Confusion Matrix */}
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-5">
                <h3 className="font-display text-base font-bold text-[#0F172A]">
                  Matrice de confusion (n = {metrics.test_size})
                </h3>
                <p className="mb-4 text-xs text-slate-500">
                  Répartition des prédictions sur le jeu de test indépendant au seuil {metrics.threshold}.
                </p>
                <div className="grid grid-cols-2 gap-3 text-center">
                  <div className="rounded-xl border border-[#0D9488]/30 bg-teal-50/70 p-4">
                    <p className="font-mono text-xs font-semibold text-[#0D9488]">TN (Vrais Négatifs)</p>
                    <p className="mt-1 font-mono text-3xl font-bold text-[#0F172A]">
                      {metrics.confusion_matrix.tn}
                    </p>
                  </div>
                  <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-4">
                    <p className="font-mono text-xs font-semibold text-amber-700">FP (Faux Positifs)</p>
                    <p className="mt-1 font-mono text-3xl font-bold text-[#0F172A]">
                      {metrics.confusion_matrix.fp}
                    </p>
                  </div>
                  <div className="rounded-xl border border-[#DC2626]/30 bg-red-50/70 p-4">
                    <p className="font-mono text-xs font-semibold text-[#DC2626]">FN (Faux Négatifs)</p>
                    <p className="mt-1 font-mono text-3xl font-bold text-[#0F172A]">
                      {metrics.confusion_matrix.fn}
                    </p>
                  </div>
                  <div className="rounded-xl border border-[#2563EB]/30 bg-blue-50/70 p-4">
                    <p className="font-mono text-xs font-semibold text-[#2563EB]">TP (Vrais Positifs)</p>
                    <p className="mt-1 font-mono text-3xl font-bold text-[#0F172A]">
                      {metrics.confusion_matrix.tp}
                    </p>
                  </div>
                </div>
                <p className="mt-3 text-[11px] text-slate-500">{metrics.disclaimer}</p>
              </div>
            </div>
          </>
        ) : null}
      </section>

      {/* Cross-Validation 5 Models Comparison */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Layers className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            <h2 className="font-display text-xl font-bold text-[#0F172A]">
              Comparaison en validation croisée (5 folds · {metrics?.train_size ?? 242} observations)
            </h2>
          </div>
          <span className="rounded-full bg-[#0D9488]/10 px-3 py-1 font-mono text-xs font-semibold text-[#0D9488]">
            Critère principal : ROC-AUC
          </span>
        </div>

        <div className="grid gap-6 lg:grid-cols-12">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-7">
            <h3 className="mb-3 font-display text-base font-bold text-[#0F172A]">
              ROC-AUC, Accuracy & F1-score par algorithme (CV 5-folds)
            </h3>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={cvChartData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475569' }} />
                  <YAxis domain={[75, 95]} tick={{ fontSize: 11, fill: '#475569' }} unit="%" />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="ROC-AUC (%)" fill="#2563EB" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Accuracy (%)" fill="#0D9488" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="F1-score (%)" fill="#64748B" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-5">
            <h3 className="mb-3 font-display text-base font-bold text-[#0F172A]">
              Tableau comparatif (Validation croisée)
            </h3>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-2">Modèle</th>
                  <th className="py-2 px-2">Membre</th>
                  <th className="py-2 pl-2 text-right">ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {CROSS_VALIDATION_MODELS.map((row) => (
                  <tr key={row.model} className={row.selected ? 'bg-blue-50/60 font-semibold' : ''}>
                    <td className="py-2.5 pr-2 text-[#0F172A]">
                      <span className="inline-flex items-center gap-1.5">
                        {row.selected && (
                          <CheckCircle2 className="h-3.5 w-3.5 text-[#2563EB]" aria-hidden="true" />
                        )}
                        {row.model}
                      </span>
                    </td>
                    <td className="py-2.5 px-2 text-slate-600">{row.member}</td>
                    <td className="py-2.5 pl-2 text-right font-mono text-[#0F172A]">
                      {row.rocAuc.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Protocol, Selected Model & Limits */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="mb-3 flex items-center gap-2">
            <Database className="h-5 w-5 text-[#2563EB]" aria-hidden="true" />
            <h2 className="font-display text-lg font-bold text-[#0F172A]">
              Protocole & modèle sélectionné
            </h2>
          </div>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 text-xs">
            <div>
              <dt className="text-slate-500">Modèle retenu</dt>
              <dd className="font-semibold text-[#0F172A]">{SELECTED_MODEL_CONFIG.name}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Hyperparamètres</dt>
              <dd className="font-mono text-[#0F172A]">
                C={SELECTED_MODEL_CONFIG.c}, {SELECTED_MODEL_CONFIG.penalty}, {SELECTED_MODEL_CONFIG.solver}
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Seuil de décision</dt>
              <dd className="font-mono text-[#0F172A]">{SELECTED_MODEL_CONFIG.threshold}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Dataset</dt>
              <dd className="text-[#0F172A]">
                UCI Cleveland ({SELECTED_MODEL_CONFIG.totalObservations} obs., {SELECTED_MODEL_CONFIG.featuresCount} var.)
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Split train / test</dt>
              <dd className="font-mono text-[#0F172A]">242 / 61 (seed {SELECTED_MODEL_CONFIG.randomState})</dd>
            </div>
            <div>
              <dt className="text-slate-500">Suivi MLOps</dt>
              <dd className="text-[#0F172A]">MLflow (Databricks) & DVC local</dd>
            </div>
          </dl>
        </div>

        <div className="rounded-2xl border border-amber-200 bg-amber-50/60 p-6 shadow-xs">
          <div className="mb-3 flex items-center gap-2">
            <AlertCircle className="h-5 w-5 text-amber-700" aria-hidden="true" />
            <h2 className="font-display text-lg font-bold text-[#0F172A]">Limites méthodologiques</h2>
          </div>
          <ul className="space-y-2 text-xs leading-relaxed text-slate-700">
            {KNOWN_LIMITS.ml.map((limit) => (
              <li key={limit} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-600" />
                <span>{limit}</span>
              </li>
            ))}
          </ul>
        </div>
      </section>
    </div>
  );
}
